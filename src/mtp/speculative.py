"""Lossless self-speculative decoding with the model's own MTP heads (Phase 2 target metric, ADR-006 A1).

Drafter  = auxiliary heads 2..k (one trunk pass proposes k-1 future tokens).
Verifier = the main head (head 1), i.e. exactly the Base-NTP-comparable model.

One decoding step, with a KV cache holding tokens 0..L-1:
  f          token L, already decided exactly by the verifier at the previous step;
  d_1..d_D   drafts for tokens L+1..L+D, d_j from aux head j+1 at position L-1;
  verify     one trunk pass over [f, d_1..d_D]; main-head output at index j is the verifier distribution p of token
             L+1+j. Greedy: accept d_j while it equals argmax p. Sampling (Leviathan et al. 2023 / Chen et al. 2023):
             accept with prob. min(1, p(d)/q(d)); on rejection draw from norm(max(p - q, 0)).
  emit       f, d_1..d_m (m accepted drafts); the next f is the verifier's correction/bonus token.
Every emitted token is distributed exactly as under plain decoding with the main head (greedy: identical tokens; tested
in tests/test_speculative.py). tau = tokens emitted per verifier pass; plain decoding has tau = 1.
Batch size 1 (the latency-bound setting speculative decoding targets). The aux blocks keep their own KV cache.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import torch

from .model import MTPModel


@dataclass
class DecodeStats:
    tokens: list[int]
    forwards: int                      # verifier passes after the prompt (plain decoding: = number of new tokens)
    accepted_per_step: list[int] = field(default_factory=list)
    draft_attempts: list[int] = field(default_factory=list)    # per draft position j=1..D: times it was verified
    draft_accepts: list[int] = field(default_factory=list)
    seconds: float = 0.0

    @property
    def tau(self) -> float:
        """Acceptance length: mean tokens decided per verifier pass (1 + accepted drafts). Plain decoding: 1."""
        if not self.accepted_per_step:
            return 1.0
        return sum(self.accepted_per_step) / len(self.accepted_per_step)


def _truncate(past, n):
    return [(k[:, :, :n], v[:, :, :n]) for k, v in past]


@torch.no_grad()
def _forward_all(model: MTPModel, ids, past, aux_past, n_aux):
    offset = 0 if past is None else past[0][0].shape[2]
    z, past = model.trunk(ids, past, use_cache=True)
    main = model.unembed(model.norm(z)).float()
    aux_logits, new_aux = [], []
    if n_aux:
        cos, sin = model._rope(z.shape[1], offset, z.device, z.dtype)
        for j in range(n_aux):
            h, kv = model.aux_blocks[j](z, cos, sin, None if aux_past is None else aux_past[j])
            aux_logits.append(model.unembed(model.aux_norms[j](h)).float())
            new_aux.append(kv)
    return main, aux_logits, past, new_aux


def _probs(logits, temperature):
    """Sampling arithmetic runs on the CPU in fp64 (one 8k-row per check), so a CPU generator drives every draw."""
    return torch.softmax(logits.detach().double().cpu() / temperature, -1)


def _pick(logits, temperature, gen):
    if temperature == 0:
        return int(logits.argmax())
    return int(torch.multinomial(_probs(logits, temperature), 1, generator=gen))


def _argmax_all(main, aux) -> list[list[int]]:
    """Row 0: verifier argmax at every position of the pass; row j: drafter j's argmax at every position."""
    return torch.stack([main[0]] + [a[0] for a in aux]).argmax(-1).tolist()


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


@torch.no_grad()
def generate_plain(model: MTPModel, prompt: torch.Tensor, n_new: int, temperature: float = 0.0,
                   generator: torch.Generator | None = None, autocast=None) -> DecodeStats:
    """Standard cached autoregressive decoding with the main head (the baseline for every model)."""
    ctx = autocast or torch.autocast("cpu", enabled=False)
    _sync(prompt.device)
    t0 = time.perf_counter()
    with ctx:
        logits, past = model(prompt, None, use_cache=True)
        out = []
        tok = _pick(logits[0, -1].float(), temperature, generator)
        for _ in range(n_new):
            out.append(tok)
            if len(out) == n_new:
                break
            logits, past = model(torch.tensor([[tok]], device=prompt.device), past, use_cache=True)
            tok = _pick(logits[0, -1].float(), temperature, generator)
    _sync(prompt.device)
    return DecodeStats(tokens=out, forwards=max(len(out) - 1, 1), seconds=time.perf_counter() - t0)


@torch.no_grad()
def generate_speculative(model: MTPModel, prompt: torch.Tensor, n_new: int, temperature: float = 0.0,
                         generator: torch.Generator | None = None, n_draft: int | None = None,
                         draft_override=None, autocast=None) -> DecodeStats:
    """Self-speculative decoding. n_draft = aux heads used (default k-1). draft_override(pos, j) -> token|None is a
    test hook that replaces the draft for absolute position `pos` (used to exercise the all-accepted path)."""
    D = model.k - 1 if n_draft is None else n_draft
    assert prompt.shape[0] == 1 and 0 <= D <= model.k - 1
    ctx = autocast or torch.autocast("cpu", enabled=False)
    T = max(temperature, 1e-8)
    dev = prompt.device
    _sync(dev)
    t0 = time.perf_counter()
    st = DecodeStats(tokens=[], forwards=0, draft_attempts=[0] * D, draft_accepts=[0] * D)
    with ctx:
        main, aux, past, apast = _forward_all(model, prompt, None, None, D)
    L = prompt.shape[1]
    greedy = temperature == 0
    if greedy:   # one device->host transfer per step: argmax of the verifier and of every drafter at every position
        am = _argmax_all(main, aux)
        f, q_last = am[0][-1], [row[-1] for row in am[1:]]
    else:
        f = _pick(main[0, -1], temperature, generator)
        q_last = [a[0, -1] for a in aux]
    while len(st.tokens) < n_new:
        drafts = []
        for j in range(D):
            d = q_last[j] if greedy else _pick(q_last[j], temperature, generator)
            if draft_override is not None:
                o = draft_override(L + 1 + j, j)
                d = d if o is None else o
            drafts.append(d)
        ids = torch.tensor([[f] + drafts], device=dev)
        with ctx:
            main, aux, past, apast = _forward_all(model, ids, past, apast, D)
        st.forwards += 1
        if greedy:
            am = _argmax_all(main, aux)
        m, nxt = 0, None
        for j, d in enumerate(drafts):
            st.draft_attempts[j] += 1
            if greedy:
                ok = am[0][j] == d
            else:
                p, q = _probs(main[0, j], T), _probs(q_last[j], T)
                u = torch.rand((), generator=generator, dtype=torch.float64)
                ok = bool(u.item() < min(1.0, (p[d] / q[d].clamp_min(1e-300)).item()))
            if not ok:
                if greedy:
                    nxt = am[0][j]
                else:
                    r = (p - q).clamp_min(0)
                    r = r / r.sum() if r.sum() > 0 else p
                    nxt = int(torch.multinomial(r, 1, generator=generator))
                break
            st.draft_accepts[j] += 1
            m += 1
        if nxt is None:
            nxt = am[0][D] if greedy else _pick(main[0, D], temperature, generator)
        st.tokens.extend([f] + drafts[:m])
        st.accepted_per_step.append(1 + m)
        keep = L + 1 + m
        past, apast = _truncate(past, keep), _truncate(apast, keep)
        q_last = [row[m] for row in am[1:]] if greedy else [a[0, m] for a in aux]
        L, f = keep, nxt
    st.tokens = st.tokens[:n_new]
    _sync(dev)
    st.seconds = time.perf_counter() - t0
    return st
