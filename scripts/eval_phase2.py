"""Phase 2 inference-side evaluation of finished runs (ADR-006 Tier A1 + Tier B), identical for every model.

  python scripts/eval_phase2.py --run-dirs runs/base_ntp_s1 runs/mtp_k4_s1 runs/soft_mtp_k4_s1 --out results/phase2/eval

For each run directory (config.json + final.pt), batch-1, on the same prompts (document starts from the VALIDATION
split), with the weights cast to fp16 on CUDA (fp32 on CPU):
  plain            standard cached greedy decoding with the main head: ms/token, tokens/s, peak memory
  spec_greedy      lossless self-speculative decoding (aux heads draft, main head verifies): tau (acceptance length),
                   wall-clock speed-up over plain, agreement of the output with plain greedy (losslessness check)
  spec_sample      same at temperature 1 with rejection sampling: tau, per-draft-position acceptance rate
  draft_length     greedy tau / speed-up using only the first D aux heads, D = 1..k-1   (main runs only)
  teacher_forced   on validation windows: per aux head, agreement of its argmax with the main head's argmax at
                   the aligned position, mean TV(p_aux, q_main), and its own top-1 accuracy on the true token
  text             distinct-2 and repeated-4-gram rate of the greedy continuations (degeneration check)
Results: <out>/<run>.json, <out>/summary.json, <out>/summary.md.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from mtp.config import ModelConfig, RunConfig, _build  # noqa: E402
from mtp.evaluate import load_model_from_checkpoint  # noqa: E402
from mtp.speculative import generate_plain, generate_speculative  # noqa: E402
from mtp.targets import IGNORE_INDEX, build_head_targets  # noqa: E402


def load_run(run_dir: str, device: str, fp32: bool = False):
    rec = json.load(open(os.path.join(run_dir, "config.json"), encoding="utf-8"))
    cfg: RunConfig = _build(RunConfig, rec["config"])
    model = load_model_from_checkpoint(os.path.join(run_dir, "final.pt"), _build(ModelConfig, rec["config"]["model"]),
                                       device)
    model.eval()
    if device == "cuda" and not fp32:
        model.half()
    return cfg, model


def document_prompts(val_bin: str, n: int, prompt_len: int, eos: int = 0, seed: int = 0) -> list[np.ndarray]:
    """n prompts = the first `prompt_len` tokens of validation documents long enough to hold them (fixed choice)."""
    toks = np.memmap(val_bin, dtype=np.uint16, mode="r")
    starts = np.flatnonzero(toks == eos) + 1
    good = [s for s in starts[:-1] if s + prompt_len < len(toks) and not (toks[s:s + prompt_len] == eos).any()]
    rng = np.random.default_rng(seed)
    pick = sorted(rng.choice(len(good), size=min(n, len(good)), replace=False))
    return [np.asarray(toks[good[i]:good[i] + prompt_len], dtype=np.int64) for i in pick]


def text_stats(seqs: list[list[int]]) -> dict:
    bi, n_bi, rep4, n4 = set(), 0, 0, 0
    for s in seqs:
        bi |= {(s[i], s[i + 1]) for i in range(len(s) - 1)}
        n_bi += max(len(s) - 1, 0)
        seen = set()
        for i in range(len(s) - 3):
            g = tuple(s[i:i + 4])
            rep4 += g in seen
            seen.add(g)
            n4 += 1
    return {"distinct2": len(bi) / max(n_bi, 1), "repeat4_rate": rep4 / max(n4, 1)}


@torch.no_grad()
def teacher_forced(model, cfg: RunConfig, val_bin: str, device: str, n_windows: int, seq_len: int = 512) -> dict:
    k = model.k
    if k == 1:
        return {}
    toks = np.memmap(val_bin, dtype=np.uint16, mode="r")
    H = cfg.data.max_horizon
    agree, tv, top1, cnt = (np.zeros(k) for _ in range(4))
    stride = (len(toks) - seq_len - H - 1) // n_windows
    for w in range(n_windows):
        win = torch.from_numpy(np.asarray(toks[w * stride:w * stride + seq_len + H], dtype=np.int64))[None].to(device)
        ids = win[:, :seq_len]
        tg = build_head_targets(win, seq_len, k, cfg.model.eos_id, True)
        hs = model.heads_forward(ids)
        q = torch.softmax(model.unembed(hs[0]).float(), -1)
        qa = q.argmax(-1)
        for j in range(1, k):
            p = torch.softmax(model.unembed(hs[j]).float(), -1)
            valid = (tg[:, j, :seq_len - j] != IGNORE_INDEX)
            pj, qj = p[:, :seq_len - j], q[:, j:]
            agree[j] += ((pj.argmax(-1) == qa[:, j:]) & valid).sum().item()
            tv[j] += (0.5 * (pj - qj).abs().sum(-1) * valid).sum().item()
            top1[j] += ((pj.argmax(-1) == tg[:, j, :seq_len - j]) & valid).sum().item()
            cnt[j] += valid.sum().item()
    return {f"head{j + 1}": {"agree_with_main": agree[j] / cnt[j], "tv_to_main": tv[j] / cnt[j],
                             "top1": top1[j] / cnt[j], "n": int(cnt[j])} for j in range(1, k)}


def timed(fn, prompts, device, **kw):
    fn(prompts[0], **kw)                                       # warm-up (kernels, allocator)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    outs = [fn(p, **kw) for p in prompts]
    toks = sum(len(o.tokens) for o in outs)
    secs = sum(o.seconds for o in outs)
    return outs, {"tokens_per_s": toks / secs, "ms_per_token": 1000 * secs / toks,
                  "peak_mem_gb": torch.cuda.max_memory_allocated() / 2**30 if device == "cuda" else None}


def accept_rates(outs, k: int) -> list[float]:
    """Per draft position j: accepted / verified (conditional on all earlier drafts having been accepted)."""
    return [sum(o.draft_accepts[j] for o in outs) / max(sum(o.draft_attempts[j] for o in outs), 1)
            for j in range(k - 1)]


def eval_run(run_dir: str, a, device: str) -> dict:
    cfg, model = load_run(run_dir, device, getattr(a, "fp32", False))
    val_bin = a.val_bin or cfg.data.val_bin
    prompts = [torch.tensor(p, device=device)[None] for p in document_prompts(val_bin, a.n_prompts, a.prompt_len)]
    k = model.k
    res = {"run": os.path.basename(os.path.normpath(run_dir)), "k": k, "aux_target": cfg.loss.aux_target,
           "n_prompts": len(prompts), "prompt_len": a.prompt_len, "new_tokens": a.new_tokens, "device": device,
           "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
           "dtype": str(next(model.parameters()).dtype)}
    t0 = time.perf_counter()
    plain, res["plain"] = timed(lambda p: generate_plain(model, p, a.new_tokens), prompts, device)
    res["text_greedy"] = text_stats([o.tokens for o in plain])
    if k > 1:
        spec, m = timed(lambda p: generate_speculative(model, p, a.new_tokens), prompts, device)
        same = [o.tokens == r.tokens for o, r in zip(spec, plain, strict=True)]
        tok_agree = np.mean([np.mean(np.array(o.tokens) == np.array(r.tokens))
                             for o, r in zip(spec, plain, strict=True)])
        steps = [s for o in spec for s in o.accepted_per_step]
        m.update(tau=float(np.mean(steps)), speedup=res["plain"]["ms_per_token"] / m["ms_per_token"],
                 identical_sequences=float(np.mean(same)), token_agreement=float(tok_agree),
                 accept_rate_by_pos=accept_rates(spec, k))
        res["spec_greedy"] = m
        g = torch.Generator().manual_seed(0)
        samp = [generate_speculative(model, p, a.new_tokens, temperature=1.0, generator=g) for p in prompts]
        steps = [s for o in samp for s in o.accepted_per_step]
        res["spec_sample"] = {
            "tau": float(np.mean(steps)),
            "accept_rate_by_pos": accept_rates(samp, k)}
        if a.draft_sweep:
            res["draft_length"] = {}
            for D in range(1, k):
                outs, mm = timed(lambda p, D=D: generate_speculative(model, p, a.new_tokens, n_draft=D),
                                 prompts, device)
                res["draft_length"][D] = {"tau": float(np.mean([s for o in outs for s in o.accepted_per_step])),
                                          "speedup": res["plain"]["ms_per_token"] / mm["ms_per_token"]}
        res["teacher_forced"] = teacher_forced(model, cfg, val_bin, device, a.tf_windows)
    res["eval_seconds"] = time.perf_counter() - t0
    return res


def render(rows: list[dict]) -> str:
    out = ["| Run | k | aux target | plain tok/s | tau greedy | speed-up | identical to plain | tau T=1 | "
           "accept@pos (T=1) | distinct-2 |", "|" + "---|" * 10]
    for r in rows:
        sg, ss = r.get("spec_greedy", {}), r.get("spec_sample", {})
        acc = " / ".join(f"{x:.2f}" for x in ss.get("accept_rate_by_pos", [])) or "-"
        aux = r["aux_target"] if r["k"] > 1 else "-"
        out.append(f"| {r['run']} | {r['k']} | {aux} | {r['plain']['tokens_per_s']:.0f} | "
                   f"{sg.get('tau', 1.0):.3f} | {sg.get('speedup', 1.0):.2f}x | "
                   f"{sg.get('identical_sequences', 1.0):.2f} | {ss.get('tau', 1.0):.3f} | {acc} | "
                   f"{r['text_greedy']['distinct2']:.3f} |")
    return "\n".join(out) + "\n"


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dirs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--val-bin", default=None, help="default: the run config's data.val_bin")
    ap.add_argument("--n-prompts", type=int, default=40)
    ap.add_argument("--prompt-len", type=int, default=64)
    ap.add_argument("--new-tokens", type=int, default=128)
    ap.add_argument("--tf-windows", type=int, default=32)
    ap.add_argument("--no-draft-sweep", dest="draft_sweep", action="store_false")
    ap.add_argument("--device", default=None)
    ap.add_argument("--fp32", action="store_true",
                    help="keep fp32 weights on CUDA (checks that greedy speculative output is exactly the plain one)")
    a = ap.parse_args()
    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(a.out, exist_ok=True)
    rows = []
    for d in a.run_dirs:
        name = os.path.basename(os.path.normpath(d))
        try:
            r = eval_run(d, a, device)
        except Exception as e:  # noqa: BLE001 - one bad run must not lose the others
            print(f"[FAILED] {name}: {e!r}")
            continue
        rows.append(r)
        with open(os.path.join(a.out, f"{name}.json"), "w", encoding="utf-8") as f:
            json.dump(r, f, indent=2)
        print(f"[done] {name}: tau={r.get('spec_greedy', {}).get('tau', 1.0):.3f} "
              f"speedup={r.get('spec_greedy', {}).get('speedup', 1.0):.2f} ({r['eval_seconds']:.0f}s)", flush=True)
    with open(os.path.join(a.out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)
    md = render(rows)
    with open(os.path.join(a.out, "summary.md"), "w", encoding="utf-8") as f:
        f.write(md)
    print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
