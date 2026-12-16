"""Bonus benchmark: standard decoding vs static KV cache + CUDA Graphs (src/mtp/fastdecode.py), same model/GPU/prompts.

  python scripts/bench_bonus.py --run-dir runs/base_ntp_s1 --out results/bonus

Same Base NTP checkpoint, same fp16 weights, same validation prompts, greedy decoding, batch 1, for three methods:
  baseline       standard decoding: dynamic (concatenated) KV cache, eager kernels, token fed back on the GPU
  static_eager   ablation: static preallocated cache + masked attention, still launched from Python each step
  static_graph   the optimisation: the static step captured once as a CUDA Graph and replayed per token
Reported per method and generation length: latency per sequence (ms), ms/token, decode tokens/s, speed-up over the
baseline, peak GPU memory, and output agreement with the baseline (identical sequences, per-token agreement).
Timing: CUDA-synchronised wall clock, warm-up excluded, median of `--repeats` passes over all prompts.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
from eval_phase2 import document_prompts, load_run  # noqa: E402

from mtp.fastdecode import StaticGreedyDecoder  # noqa: E402


@torch.no_grad()
def baseline_generate(model, prompt, n_new):
    logits, past = model(prompt, None, use_cache=True)
    tok = logits[:, -1:].argmax(-1)
    out = [tok]
    for _ in range(n_new - 1):
        logits, past = model(tok, past, use_cache=True)
        tok = logits[:, -1:].argmax(-1)
        out.append(tok)
    return torch.cat(out, 1)[0].tolist()


def bench(fn, prompts, repeats, device):
    sync = torch.cuda.synchronize if device == "cuda" else (lambda: None)
    fn(prompts[0])
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    passes, outs = [], None
    for _ in range(repeats):
        sync()
        t0 = time.perf_counter()
        outs = [fn(p) for p in prompts]
        sync()
        passes.append(time.perf_counter() - t0)
    return outs, statistics.median(passes), (torch.cuda.max_memory_allocated() / 2**30 if device == "cuda" else None)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--val-bin", default=None)
    ap.add_argument("--n-prompts", type=int, default=20)
    ap.add_argument("--prompt-len", type=int, default=64)
    ap.add_argument("--new-tokens", type=int, nargs="+", default=[64, 256])
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    cfg, model = load_run(a.run_dir, device)
    prompts = [torch.tensor(p, device=device)[None]
               for p in document_prompts(a.val_bin or cfg.data.val_bin, a.n_prompts, a.prompt_len)]
    max_len = a.prompt_len + max(a.new_tokens)
    methods = {"baseline": None, "static_eager": StaticGreedyDecoder(model, max_len, use_graph=False)}
    if device == "cuda":
        methods["static_graph"] = StaticGreedyDecoder(model, max_len, use_graph=True)
    report = {"run": os.path.basename(os.path.normpath(a.run_dir)), "device": device,
              "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None, "torch": torch.__version__,
              "dtype": str(next(model.parameters()).dtype), "n_prompts": len(prompts), "prompt_len": a.prompt_len,
              "repeats": a.repeats, "results": {}}
    for n in a.new_tokens:
        rows, ref = {}, None
        for name, dec in methods.items():
            if dec is None:
                def fn(p, n=n):
                    return baseline_generate(model, p, n)
            else:
                def fn(p, n=n, d=dec):
                    return d.generate(p, n)
            outs, secs, mem = bench(fn, prompts, a.repeats, device)
            if ref is None:
                ref = outs
            toks = n * len(prompts)
            rows[name] = {"latency_ms_per_seq": 1000 * secs / len(prompts), "ms_per_token": 1000 * secs / toks,
                          "tokens_per_s": toks / secs, "peak_mem_gb": mem,
                          "identical_sequences": float(np.mean([o == r for o, r in zip(outs, ref, strict=True)])),
                          "token_agreement": float(np.mean([np.mean(np.array(o) == np.array(r))
                                                            for o, r in zip(outs, ref, strict=True)]))}
        for r in rows.values():
            r["speedup"] = rows["baseline"]["ms_per_token"] / r["ms_per_token"]
        report["results"][str(n)] = rows
        print(f"new_tokens={n}")
        for name, r in rows.items():
            print(f"  {name:13s} {r['ms_per_token']:.3f} ms/tok  {r['tokens_per_s']:8.0f} tok/s  x{r['speedup']:.2f}  "
                  f"mem {r['peak_mem_gb'] or 0:.3f} GB  identical {r['identical_sequences']:.2f}  "
                  f"agree {r['token_agreement']:.3f}", flush=True)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "bonus_bench.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
