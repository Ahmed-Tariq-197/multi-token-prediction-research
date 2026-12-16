"""Bonus: static-KV-cache decoding with CUDA Graph capture (an inference optimisation unrelated to MTP heads).

Why this technique (ADR-007): a ~30M-parameter model decodes one token with ~100 small kernels whose launch overhead
on the CPU side dwarfs their GPU execution time (the weights are 60 MB; streaming them at T4 bandwidth takes ~0.2 ms).
Removing per-token Python/launch overhead is the lever; quantisation would not help a launch-bound model.

Standard decoding (baseline) concatenates a growing KV cache and launches every kernel from Python each step.
Here:
  1. the KV cache is preallocated to `max_len` (static shapes; new K/V written in place with index_copy_);
  2. attention runs over the full static cache with a position mask (masked slots contribute exactly zero weight);
  3. the whole greedy step -- embedding, 8 blocks, unembedding, argmax, feeding the token back, advancing the
     position -- is captured ONCE into a CUDA Graph and replayed: one graph launch per token, no host sync.
Main head only: the output is the same greedy continuation as the baseline (up to fp16 kernel-order rounding; the
agreement is measured in scripts/bench_bonus.py and exact equality is tested on CPU in tests/test_fastdecode.py).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .model import MTPModel, apply_rope, rope_cos_sin


class StaticGreedyDecoder:
    def __init__(self, model: MTPModel, max_len: int, use_graph: bool = True):
        self.m = model.eval()
        p = next(model.parameters())
        self.dev, self.dt = p.device, p.dtype
        cfg = model.cfg
        self.H, self.hd = cfg.n_heads, cfg.d_model // cfg.n_heads
        self.max_len = max_len
        shape = (cfg.n_layers, 1, self.H, max_len, self.hd)
        self.kc = torch.zeros(shape, device=self.dev, dtype=self.dt)
        self.vc = torch.zeros(shape, device=self.dev, dtype=self.dt)
        cos, sin = rope_cos_sin(torch.arange(max_len, device=self.dev), self.hd, cfg.rope_theta, self.dt)
        self.cos, self.sin = cos, sin
        self.ar = torch.arange(max_len, device=self.dev)
        self.pos = torch.zeros(1, dtype=torch.long, device=self.dev)
        self.tok = torch.zeros(1, 1, dtype=torch.long, device=self.dev)
        self.gen = torch.zeros(max_len, dtype=torch.long, device=self.dev)
        self.graph = None
        if use_graph:
            if self.dev.type != "cuda":
                raise ValueError("CUDA Graphs need a CUDA device; use use_graph=False on CPU")
            self._capture()

    @torch.no_grad()
    def _step(self) -> None:
        m, pos, H, hd = self.m, self.pos, self.H, self.hd
        x = m.embed_tokens(self.tok)                                     # [1,1,d]
        cos = self.cos.index_select(0, pos)[None, None]                  # [1,1,1,hd]
        sin = self.sin.index_select(0, pos)[None, None]
        mask = (self.ar <= pos)[None, None, None, :]                      # [1,1,1,max_len]
        for i, layer in enumerate(m.layers):
            a = layer.self_attn
            h = layer.input_layernorm(x)
            q = a.q_proj(h).view(1, 1, H, hd).transpose(1, 2)
            k = a.k_proj(h).view(1, 1, H, hd).transpose(1, 2)
            v = a.v_proj(h).view(1, 1, H, hd).transpose(1, 2)
            q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
            self.kc[i].index_copy_(2, pos, k)
            self.vc[i].index_copy_(2, pos, v)
            o = F.scaled_dot_product_attention(q, self.kc[i], self.vc[i], attn_mask=mask)
            x = x + a.o_proj(o.transpose(1, 2).reshape(1, 1, -1))
            x = x + layer.mlp(layer.post_attention_layernorm(x))
        nxt = m.unembed(m.norm(x))[0, -1].argmax(-1, keepdim=True)        # [1]
        self.gen.index_copy_(0, pos, nxt)
        self.tok.copy_(nxt.view(1, 1))
        self.pos.add_(1)

    def _reset(self) -> None:
        self.kc.zero_()
        self.vc.zero_()
        self.pos.zero_()
        self.tok.zero_()
        self.gen.zero_()

    @torch.no_grad()
    def _capture(self) -> None:
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):                       # warm-up (allocator, cuBLAS handles) outside the graph
            for _ in range(3):
                self._step()
        torch.cuda.current_stream().wait_stream(s)
        self._reset()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self._step()
        self._reset()

    @torch.no_grad()
    def generate(self, prompt: torch.Tensor, n_new: int) -> list[int]:
        """Greedy continuation of `prompt` [1, P]; n_new tokens."""
        P = prompt.shape[1]
        assert prompt.shape[0] == 1 and P + n_new <= self.max_len
        self._reset()
        logits, past = self.m(prompt, None, use_cache=True)              # prefill: same code as the baseline
        for i, (k, v) in enumerate(past):
            self.kc[i, :, :, :P].copy_(k)
            self.vc[i, :, :, :P].copy_(v)
        first = logits[0, -1].argmax(-1)
        self.tok.copy_(first.view(1, 1))
        self.pos.fill_(P)
        for _ in range(n_new - 1):
            if self.graph is not None:
                self.graph.replay()
            else:
                self._step()
        return [int(first)] + self.gen[P:P + n_new - 1].tolist()
