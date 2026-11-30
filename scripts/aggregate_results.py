"""Collect finished runs into the comparison table the course asks for (and refuse unfair comparisons).

  python scripts/aggregate_results.py --runs runs --out results/phase1 [--baseline base_ntp]

Reads every `<runs>/*/results.json` (finished runs only) and, if present, `<run>/test_eval.json`
(written by `mtp-eval --split test --out <run>/test_eval.json` or `run_phase1.py --test-eval`). Per arm (= config name)
it reports mean and sample std over seeds of: main-head val loss / PPL / top-1, training time, peak GPU memory,
tokens/s, parameter counts; and, for arms sharing seeds with the baseline, the PAIRED difference
(same seed => same trunk init and same batches).

Fairness gate: all runs must share budget (tokens_seen), tokenizer hash, data protocol, model trunk size and
GPU/precision; otherwise the script exits with an error (override with --allow-mismatch, which stamps the output).
Outputs: summary.json, summary.md, results_table.tex (booktabs; \\input into the paper). With fewer than 3 seeds the
std is reported as n/a and a warning is printed: do not claim an effect from n < 3.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import statistics as st
import sys

METRICS = [
    ("val_loss", "Val loss", lambda r: r["last_eval"]["loss"], "{:.4f}"),
    ("val_ppl", "Val PPL", lambda r: r["last_eval"]["ppl"], "{:.2f}"),
    ("val_top1", "Top-1 (%)", lambda r: 100 * r["last_eval"]["top1"], "{:.2f}"),
    ("train_h", "Train time (h)", lambda r: r["train_time_s"] / 3600, "{:.2f}"),
    ("peak_gb", "Peak mem (GB)", lambda r: r["peak_mem_gb"], "{:.2f}"),
    ("tok_per_s", "Tok/s", lambda r: r["tokens_seen"] / max(r["train_time_s"], 1e-9), "{:,.0f}"),
]


def load_runs(runs_dir: str) -> list[dict]:
    out = []
    for p in sorted(glob.glob(os.path.join(runs_dir, "*", "results.json"))):
        with open(p, encoding="utf-8") as f:
            r = json.load(f)
        if not r.get("completed") or not r.get("last_eval"):
            print(f"[skip] {p}: not a completed run")
            continue
        r["_dir"] = os.path.dirname(p)
        t = os.path.join(r["_dir"], "test_eval.json")
        if os.path.exists(t):
            with open(t, encoding="utf-8") as f:
                r["test_eval"] = json.load(f)
        out.append(r)
    return out


def comparability_problems(runs: list[dict]) -> list[str]:
    """Things that must be identical across arms for a head-to-head comparison to mean anything."""
    def sig(r):
        return {
            "tokens_seen": r["tokens_seen"],
            "tokenizer": (r.get("data_provenance") or {}).get("tokenizer_sha256"),
            "gpu": (r.get("env") or {}).get("gpu"),
            "precision": r.get("effective_precision"),
            "params_main_path": r["params_main_path"],
            "train_tokens_file": (r.get("data_provenance") or {}).get("train_tokens"),
        }
    base = sig(runs[0])
    problems = []
    for r in runs[1:]:
        s = sig(r)
        for k, v in s.items():
            if v != base[k]:
                problems.append(f"{r['name']} seed {r['seed']}: {k} = {v!r} differs from "
                                f"{runs[0]['name']} ({base[k]!r})")
    return problems


def mean_std(xs: list[float]) -> tuple[float, float | None]:
    return st.fmean(xs), (st.stdev(xs) if len(xs) > 1 else None)


def summarise(runs: list[dict], baseline: str) -> dict:
    arms: dict[str, list[dict]] = {}
    for r in runs:
        arms.setdefault(r["name"], []).append(r)
    summary = {"arms": {}, "paired_vs_baseline": {}, "baseline": baseline}
    for name, rs in arms.items():
        entry = {"seeds": sorted(r["seed"] for r in rs), "k": rs[0]["k"], "params_main_path": rs[0]["params_main_path"],
                 "params_total": rs[0]["params_total"], "tokens_seen": rs[0]["tokens_seen"]}
        for key, _, fn, _ in METRICS:
            vals = [fn(r) for r in rs if fn(r) is not None]
            if vals:
                m, s = mean_std(vals)
                entry[key] = {"mean": m, "std": s, "values": vals}
        tests = [r["test_eval"] for r in rs if "test_eval" in r]
        if tests:
            for key, field, scale in (("test_loss", "loss", 1), ("test_ppl", "ppl", 1), ("test_top1", "top1", 100)):
                vals = [t[field] * scale for t in tests]
                m, s = mean_std(vals)
                entry[key] = {"mean": m, "std": s, "values": vals}
        summary["arms"][name] = entry
    if baseline in arms:
        by_seed = {r["seed"]: r for r in arms[baseline]}
        for name, rs in arms.items():
            if name == baseline:
                continue
            diffs = {key: [] for key in ("val_loss", "val_ppl", "val_top1")}
            common = []
            for r in rs:
                b = by_seed.get(r["seed"])
                if b is None:
                    continue
                common.append(r["seed"])
                for key, _, fn, _ in METRICS[:3]:
                    diffs[key].append(fn(r) - fn(b))
            if common:
                summary["paired_vs_baseline"][name] = {"seeds": sorted(common), "n": len(common)} | {
                    key: {"mean": mean_std(v)[0], "std": mean_std(v)[1], "values": v} for key, v in diffs.items()}
    return summary


def _fmt(cell: dict | None, f: str) -> str:
    if not cell:
        return "n/a"
    m, s = cell["mean"], cell["std"]
    return f.format(m) + ("" if s is None else f" ± {f.format(s)}")


def render_markdown(summary: dict, stamp: str) -> str:
    lines = [f"<!-- generated by scripts/aggregate_results.py {stamp} -->", ""]
    head = ["Model", "k", "Seeds"] + [m[1] for m in METRICS]
    lines += ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for name, e in summary["arms"].items():
        row = [name, str(e["k"]), str(len(e["seeds"]))] + [_fmt(e.get(m[0]), m[3]) for m in METRICS]
        lines.append("| " + " | ".join(row) + " |")
    if any("test_loss" in e for e in summary["arms"].values()):
        lines += ["", "Test split (evaluated once, main head):", "",
                  "| Model | Test loss | Test PPL | Test top-1 (%) |", "|---|---|---|---|"]
        for name, e in summary["arms"].items():
            if "test_loss" in e:
                lines.append(f"| {name} | {_fmt(e['test_loss'], '{:.4f}')} | {_fmt(e['test_ppl'], '{:.2f}')} | "
                             f"{_fmt(e['test_top1'], '{:.2f}')} |")
    if summary["paired_vs_baseline"]:
        lines += ["", f"Paired difference vs `{summary['baseline']}` "
                      "(same seed = same init and batches; positive loss = worse):", "",
                  "| Model | n pairs | Δ val loss | Δ val PPL | Δ top-1 (pp) |", "|---|---|---|---|---|"]
        for name, p in summary["paired_vs_baseline"].items():
            lines.append(f"| {name} | {p['n']} | {_fmt(p['val_loss'], '{:+.4f}')} | {_fmt(p['val_ppl'], '{:+.2f}')} | "
                         f"{_fmt(p['val_top1'], '{:+.2f}')} |")
    return "\n".join(lines) + "\n"


def render_latex(summary: dict) -> str:
    def esc(s: str) -> str:
        return s.replace("_", r"\_")

    cols = [m for m in METRICS if m[0] in ("val_loss", "val_ppl", "val_top1", "train_h", "peak_gb")]
    out = [r"\begin{tabular}{l c c " + "c " * len(cols) + "}", r"\toprule",
           "Model & $k$ & Seeds & " + " & ".join(m[1].replace("%", r"\%") for m in cols) + r" \\", r"\midrule"]
    for name, e in summary["arms"].items():
        cells = [_fmt(e.get(m[0]), m[3]).replace("±", r"$\pm$") for m in cols]
        out.append(f"{esc(name)} & {e['k']} & {len(e['seeds'])} & " + " & ".join(cells) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out) + "\n"


def main() -> int:
    # The summary contains non-ASCII (e.g. "Δ"); a Windows console defaults to cp1252 and would crash on print().
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="results/phase1")
    ap.add_argument("--baseline", default="base_ntp")
    ap.add_argument("--allow-mismatch", action="store_true")
    a = ap.parse_args()
    runs = load_runs(a.runs)
    if not runs:
        print(f"no completed runs under {a.runs}/*/results.json", file=sys.stderr)
        return 2
    problems = comparability_problems(runs)
    if problems and not a.allow_mismatch:
        print("REFUSING to aggregate: runs are not comparable (spec: same data, tokenizer, budget):", file=sys.stderr)
        print("\n".join("  - " + p for p in problems[:10]), file=sys.stderr)
        return 1
    summary = summarise(runs, a.baseline)
    stamp = "WITH --allow-mismatch (runs NOT comparable)" if problems else ""
    few = [n for n, e in summary["arms"].items() if len(e["seeds"]) < 3]
    if few:
        print(f"[warn] fewer than 3 seeds for: {few}. std is unreliable/undefined; do not claim effects.",
              file=sys.stderr)
    if summary["baseline"] not in summary["arms"]:
        print(f"[warn] baseline '{a.baseline}' has no completed runs; no paired differences computed", file=sys.stderr)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary | {"mismatch_override": bool(problems)}, f, indent=2)
    md = render_markdown(summary, stamp)
    with open(os.path.join(a.out, "summary.md"), "w", encoding="utf-8") as f:
        f.write(md)
    with open(os.path.join(a.out, "results_table.tex"), "w", encoding="utf-8") as f:
        f.write(render_latex(summary))
    print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
