"""Phase 2 tables and figures from the recorded raw results (no GPU, no checkpoints needed).

  python scripts/make_phase2_report.py --out results/phase2

Inputs (all committed): results/phase1/runs/*  (Base NTP, Standard MTP), results/phase2/runs/*  (Improved MTP and the
ablation runs), results/phase2/eval/*.json  (scripts/eval_phase2.py), results/phase2/bonus/bonus_bench.json.
Outputs: summary.md, summary.json, table_main.tex, table_ablation.tex, table_bonus.tex, figures/*.pdf|png.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import statistics as st
import sys

MAIN = [("Base NTP", "base_ntp"), ("Standard MTP", "mtp_k4"), ("Improved MTP", "soft_mtp_k4")]
ABL = [("hard", "mtp_k4_short", 4), ("soft", "soft_mtp_k4_short", 4), ("explicit KL", "kl_mtp_k4_short", 4),
       ("hard", "mtp_k2_short", 2), ("soft", "soft_mtp_k2_short", 2)]


def jload(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def runs(dirs):
    out = {}
    for d in dirs:
        for p in glob.glob(os.path.join(d, "*", "results.json")):
            r = jload(p)
            if not r.get("completed"):
                continue
            run_dir = os.path.dirname(p)
            t = os.path.join(run_dir, "test_eval.json")
            r["test_eval"] = jload(t) if os.path.exists(t) else None
            r["_dir"] = run_dir
            out[os.path.basename(run_dir)] = r
    return out


def evals(dirs):
    out = {}
    for d in dirs:
        for p in glob.glob(os.path.join(d, "*.json")):
            if os.path.basename(p) == "summary.json":
                continue
            e = jload(p)
            out[e["run"]] = e
    return out


def ms(xs, f="{:.4f}"):
    xs = [x for x in xs if x is not None]
    if not xs:
        return "n/a"
    if len(xs) == 1:
        return f.format(xs[0])
    return f"{f.format(st.fmean(xs))} ± {f.format(st.stdev(xs))}"


def main_rows(R, E):
    rows = []
    for label, arm in MAIN:
        r, e = R.get(f"{arm}_s1"), E.get(f"{arm}_s1", {})
        if r is None:
            rows.append({"model": label, "run": f"{arm}_s1", "missing": True})
            continue
        te = r.get("test_eval") or {}
        sg, ss = e.get("spec_greedy", {}), e.get("spec_sample", {})
        rows.append({
            "model": label, "run": f"{arm}_s1", "k": r["k"],
            "aux_target": (r["config"]["loss"].get("aux_target", "hard") if r["k"] > 1 else "-")
            if "config" in r else None,
            "params_total_M": r["params_total"] / 1e6, "tokens": r["tokens_seen"],
            "val_loss": r["last_eval"]["loss"], "val_ppl": r["last_eval"]["ppl"],
            "val_top1": 100 * r["last_eval"]["top1"],
            "test_loss": te.get("loss"), "test_ppl": te.get("ppl"), "test_top1": 100 * te["top1"] if te else None,
            "train_h": r["train_time_s"] / 3600, "peak_mem_gb": r["peak_mem_gb"],
            "train_tok_s": r["tokens_seen"] / r["train_time_s"],
            "tau_greedy": sg.get("tau", 1.0 if r["k"] == 1 else None),
            "tau_T1": ss.get("tau", 1.0 if r["k"] == 1 else None),
            "spec_speedup": sg.get("speedup", 1.0 if r["k"] == 1 else None),
            "lossless_identical": sg.get("identical_sequences"),
            "plain_tok_s": (e.get("plain") or {}).get("tokens_per_s"),
            "accept_by_pos_T1": ss.get("accept_rate_by_pos"),
            "draft_length": e.get("draft_length"),
            "teacher_forced": e.get("teacher_forced"),
            "head_losses": {kk: v for kk, v in r["last_eval"].items()
                            if kk.startswith("head") and kk.endswith("_loss")},
            "distinct2": (e.get("text_greedy") or {}).get("distinct2"),
        })
    return rows


def ablation_rows(R, E):
    rows = []
    for target, arm, k in ABL:
        rs = [R[n] for n in sorted(R) if n.startswith(arm + "_s")]
        es = [E[n] for n in sorted(E) if n.startswith(arm + "_s")]
        rows.append({
            "arm": arm, "aux_target": target, "k": k, "seeds": [r["seed"] for r in rs],
            "val_loss": [r["last_eval"]["loss"] for r in rs],
            "val_top1": [100 * r["last_eval"]["top1"] for r in rs],
            "head2_loss": [r["last_eval"].get("head2_loss") for r in rs],
            "tau_greedy": [e["spec_greedy"]["tau"] for e in es if "spec_greedy" in e],
            "tau_T1": [e["spec_sample"]["tau"] for e in es if "spec_sample" in e],
            "agree2": [e["teacher_forced"]["head2"]["agree_with_main"] for e in es if e.get("teacher_forced")],
            "train_h": [r["train_time_s"] / 3600 for r in rs],
        })
    return rows


def paired(R, E, a, b):
    """Per seed: metric(b) - metric(a) for runs present in both arms."""
    out = {"val_loss": [], "tau_greedy": [], "tau_T1": [], "seeds": []}
    for s in (1, 2, 3):
        ra, rb = R.get(f"{a}_s{s}"), R.get(f"{b}_s{s}")
        ea, eb = E.get(f"{a}_s{s}"), E.get(f"{b}_s{s}")
        if ra and rb:
            out["seeds"].append(s)
            out["val_loss"].append(rb["last_eval"]["loss"] - ra["last_eval"]["loss"])
            if ea and eb and "spec_greedy" in ea and "spec_greedy" in eb:
                out["tau_greedy"].append(eb["spec_greedy"]["tau"] - ea["spec_greedy"]["tau"])
                out["tau_T1"].append(eb["spec_sample"]["tau"] - ea["spec_sample"]["tau"])
    return out


def fmt(x, f="{:.4f}"):
    return "n/a" if x is None else f.format(x)


def render_md(main, abl, pairs, bonus):
    L = ["<!-- generated by scripts/make_phase2_report.py -->", "",
         "## Final three-model comparison (Tesla T4, fp16, identical data/budget/eval, seed 1)", "",
         "| Model | k | Val loss / PPL | Test loss / PPL | Top-1 val / test (%) | Train time (h) | Peak mem (GB) | "
         "tau greedy | tau T=1 | Spec. speed-up |", "|" + "---|" * 10]
    for r in main:
        if r.get("missing"):
            L.append(f"| {r['model']} | | (run missing) |||||||| |")
            continue
        L.append(f"| {r['model']} | {r['k']} | {r['val_loss']:.4f} / {r['val_ppl']:.2f} | "
                 f"{fmt(r['test_loss'])} / {fmt(r['test_ppl'], '{:.2f}')} | {r['val_top1']:.2f} / "
                 f"{fmt(r['test_top1'], '{:.2f}')} | {r['train_h']:.2f} | {r['peak_mem_gb']:.2f} | "
                 f"{fmt(r['tau_greedy'], '{:.3f}')} | {fmt(r['tau_T1'], '{:.3f}')} | "
                 f"{fmt(r['spec_speedup'], '{:.2f}x')} |")
    L += ["", "Target metric (pre-registered, ADR-006 A1): tau = tokens accepted per verifier pass in lossless "
              "self-speculative decoding with the model's own heads (Base NTP has no drafter: tau = 1).", ""]
    L += ["## Ablations (1/4 budget = 130M tokens, seeds as listed; mean ± sample std)", "",
          "| Aux target | k | Seeds | Val loss | Top-1 (%) | Head-2 val loss | tau greedy | tau T=1 | "
          "head-2 agreement with main |", "|" + "---|" * 9]
    for r in abl:
        L.append(f"| {r['aux_target']} | {r['k']} | {len(r['seeds'])} | {ms(r['val_loss'])} | "
                 f"{ms(r['val_top1'], '{:.2f}')} | {ms(r['head2_loss'])} | {ms(r['tau_greedy'], '{:.3f}')} | "
                 f"{ms(r['tau_T1'], '{:.3f}')} | {ms(r['agree2'], '{:.3f}')} |")
    L += ["", "Paired differences (same seed => same init and batches):", "",
          "| Comparison | n | Δ val loss | Δ tau greedy | Δ tau T=1 |", "|---|---|---|---|---|"]
    for name, p in pairs.items():
        L.append(f"| {name} | {len(p['seeds'])} | {ms(p['val_loss'], '{:+.4f}')} | {ms(p['tau_greedy'], '{:+.3f}')} | "
                 f"{ms(p['tau_T1'], '{:+.3f}')} |")
    if bonus:
        L += ["", f"## Bonus: static KV cache + CUDA Graph decoding ({bonus.get('gpu')}, {bonus.get('dtype')}, "
                  f"batch 1, greedy, {bonus['n_prompts']} prompts of {bonus['prompt_len']} tokens)", "",
              "| New tokens | Method | Latency/seq (ms) | ms/token | Tokens/s | Speed-up | Peak mem (GB) | "
              "Identical outputs |", "|" + "---|" * 8]
        for n, rows in bonus["results"].items():
            for name, r in rows.items():
                L.append(f"| {n} | {name} | {r['latency_ms_per_seq']:.1f} | {r['ms_per_token']:.3f} | "
                         f"{r['tokens_per_s']:.0f} | {r['speedup']:.2f}x | {fmt(r['peak_mem_gb'], '{:.3f}')} | "
                         f"{r['identical_sequences']:.2f} |")
    return "\n".join(L) + "\n"


def tex_main(main):
    out = [r"\begin{tabular}{l c c c c c c}", r"\toprule",
           r"Model & Val loss / PPL & Test PPL & Top-1 (\%) & Train (h) & Mem (GB) & $\tau$ (greedy / $T{=}1$) \\",
           r"\midrule"]
    for r in main:
        if r.get("missing"):
            continue
        out.append(f"{r['model']} & {r['val_loss']:.4f} / {r['val_ppl']:.2f} & {fmt(r['test_ppl'], '{:.2f}')} & "
                   f"{r['val_top1']:.2f} & {r['train_h']:.2f} & {r['peak_mem_gb']:.2f} & "
                   f"{fmt(r['tau_greedy'], '{:.3f}')} / {fmt(r['tau_T1'], '{:.3f}')} \\\\")
    return "\n".join(out + [r"\bottomrule", r"\end{tabular}"]) + "\n"


def tex_ablation(abl):
    out = [r"\begin{tabular}{l c c c c c}", r"\toprule",
           r"Aux target & $k$ & $n$ & Val loss & $\tau$ greedy & $\tau$ $T{=}1$ \\", r"\midrule"]
    for r in abl:
        if not r["seeds"]:
            continue
        cell = lambda xs, f: ms(xs, f).replace("±", r"$\pm$")  # noqa: E731
        out.append(f"{r['aux_target']} & {r['k']} & {len(r['seeds'])} & {cell(r['val_loss'], '{:.4f}')} & "
                   f"{cell(r['tau_greedy'], '{:.3f}')} & {cell(r['tau_T1'], '{:.3f}')} \\\\")
    return "\n".join(out + [r"\bottomrule", r"\end{tabular}"]) + "\n"


def tex_bonus(bonus):
    out = [r"\begin{tabular}{l c c c c}", r"\toprule",
           r"Method ($n$ new tok.) & ms/tok & tok/s & Speed-up & Identical \\", r"\midrule"]
    names = {"baseline": "Standard", "static_eager": "Static cache", "static_graph": "Static + CUDA Graph"}
    for n, rows in bonus["results"].items():
        for name, r in rows.items():
            out.append(f"{names.get(name, name)} ({n}) & {r['ms_per_token']:.2f} & {r['tokens_per_s']:.0f} & "
                       f"{r['speedup']:.2f}$\\times$ & {r['identical_sequences']:.2f} \\\\")
    return "\n".join(out + [r"\bottomrule", r"\end{tabular}"]) + "\n"


def numbers_tex(main, abl, pairs, bonus) -> str:
    """\\newcommand macros for every number quoted in the paper text (so no number is copied by hand)."""
    L = ["% generated by scripts/make_phase2_report.py -- do not edit"]

    def put(name, val, f):
        L.append(f"\\newcommand{{\\{name}}}{{{'n/a' if val is None else f.format(val)}}}")

    for prefix, r in zip(("Base", "Mtp", "Soft"), main, strict=True):
        if r.get("missing"):
            continue
        put(prefix + "ValLoss", r["val_loss"], "{:.4f}")
        put(prefix + "ValPpl", r["val_ppl"], "{:.2f}")
        put(prefix + "TestLoss", r["test_loss"], "{:.4f}")
        put(prefix + "TestPpl", r["test_ppl"], "{:.2f}")
        put(prefix + "TopOne", r["val_top1"], "{:.2f}")
        put(prefix + "TrainH", r["train_h"], "{:.2f}")
        put(prefix + "Mem", r["peak_mem_gb"], "{:.2f}")
        put(prefix + "TokS", r["train_tok_s"] / 1000, "{:.1f}k")
        put(prefix + "TauG", r["tau_greedy"], "{:.3f}")
        put(prefix + "TauS", r["tau_T1"], "{:.3f}")
        put(prefix + "Speedup", r["spec_speedup"], "{:.2f}")
        put(prefix + "PlainTokS", r["plain_tok_s"], "{:.0f}")
        put(prefix + "Identical", r["lossless_identical"], "{:.2f}")
        for i, x in enumerate(r.get("accept_by_pos_T1") or []):
            put(prefix + "Acc" + "ABC"[i], x, "{:.3f}")
        tf = r.get("teacher_forced") or {}
        for i, h in enumerate(sorted(tf)):
            put(prefix + "Agree" + "ABC"[i], tf[h]["agree_with_main"], "{:.3f}")
            put(prefix + "Tv" + "ABC"[i], tf[h]["tv_to_main"], "{:.3f}")
            put(prefix + "HeadTop" + "ABC"[i], 100 * tf[h]["top1"], "{:.1f}")
        for D, v in (r.get("draft_length") or {}).items():
            put(prefix + "DraftTau" + "ABC"[int(D) - 1], v["tau"], "{:.3f}")
            put(prefix + "DraftSpeed" + "ABC"[int(D) - 1], v["speedup"], "{:.2f}")
    names = {"mtp_k4_short": "AblHardF", "soft_mtp_k4_short": "AblSoftF", "kl_mtp_k4_short": "AblKlF",
             "mtp_k2_short": "AblHardT", "soft_mtp_k2_short": "AblSoftT"}
    for r in abl:
        n = names[r["arm"]]
        for key in ("val_loss", "tau_greedy", "tau_T1", "agree2", "head2_loss"):
            xs = [x for x in r[key] if x is not None]
            tag = {"val_loss": "Loss", "tau_greedy": "TauG", "tau_T1": "TauS", "agree2": "Agree",
                   "head2_loss": "HeadTwo"}[key]
            fmt = "{:.4f}" if key in ("val_loss", "head2_loss") else "{:.3f}"
            put(n + tag, st.fmean(xs) if xs else None, fmt)
            put(n + tag + "Sd", st.stdev(xs) if len(xs) > 1 else None, fmt)
        put(n + "N", len(r["seeds"]), "{}")
    pn = {"soft − hard (k=4)": "PairSoftHardF", "KL − soft (k=4)": "PairKlSoftF", "soft − hard (k=2)": "PairSoftHardT"}
    for key, p in pairs.items():
        for m, tag in (("val_loss", "Loss"), ("tau_greedy", "TauG"), ("tau_T1", "TauS")):
            put(pn[key] + tag, st.fmean(p[m]) if p[m] else None, "{:+.4f}" if m == "val_loss" else "{:+.3f}")
            put(pn[key] + tag + "Vals", None if not p[m] else 0, "{}")
            L[-1] = (f"\\newcommand{{\\{pn[key]}{tag}Vals}}{{"
                     + ", ".join(("{:+.4f}" if m == "val_loss" else "{:+.3f}").format(x) for x in p[m]) + "}")
    if bonus:
        for n, rows in bonus["results"].items():
            tag = "Short" if n == min(bonus["results"], key=int) else "Long"
            for name, key in (("baseline", "Base"), ("static_eager", "Static"), ("static_graph", "Graph")):
                if name in rows:
                    put(f"Bonus{key}{tag}Ms", rows[name]["ms_per_token"], "{:.2f}")
                    put(f"Bonus{key}{tag}TokS", rows[name]["tokens_per_s"], "{:.0f}")
                    put(f"Bonus{key}{tag}Speed", rows[name]["speedup"], "{:.2f}")
                    put(f"Bonus{key}{tag}Same", rows[name]["identical_sequences"], "{:.2f}")
                    put(f"Bonus{key}{tag}Agree", rows[name]["token_agreement"], "{:.3f}")
                    put(f"Bonus{key}{tag}Mem", rows[name]["peak_mem_gb"], "{:.3f}")
                    put(f"Bonus{key}{tag}Lat", rows[name]["latency_ms_per_seq"], "{:.1f}")
            put(f"Bonus{tag}N", int(n), "{}")
    return "\n".join(L) + "\n"


def figures(R, main, abl, bonus, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(out, exist_ok=True)
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    colors = {"Base NTP": "#4C72B0", "Standard MTP": "#DD8452", "Improved MTP": "#55A868"}

    fig, ax = plt.subplots(figsize=(3.4, 2.3))                  # validation loss curves (main head)
    for label, arm in MAIN:
        r = R.get(f"{arm}_s1")
        if not r:
            continue
        ev = [json.loads(line) for line in open(os.path.join(r["_dir"], "log.jsonl"), encoding="utf-8")
              if '"eval"' in line]
        ax.plot([e["tokens"] / 1e6 for e in ev], [e["loss"] for e in ev], label=label, color=colors[label], lw=1.2)
    ax.set_xlabel("training tokens (M)")
    ax.set_ylabel("main-head val loss")
    ax.set_ylim(3.1, 4.2)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "val_loss.pdf"))
    fig.savefig(os.path.join(out, "val_loss.png"), dpi=200)
    plt.close(fig)

    have = [r for r in main if not r.get("missing") and r.get("accept_by_pos_T1")]
    if have:                                                    # acceptance by draft position
        fig, axs = plt.subplots(1, 2, figsize=(3.4, 2.1))
        for r in have:
            for ax, key in ((axs[0], "accept_by_pos_T1"),):
                ax.plot(range(2, 2 + len(r[key])), r[key], "o-", label=r["model"], color=colors[r["model"]], ms=3)
            dl = r.get("draft_length") or {}
            if dl:
                xs = sorted(int(x) for x in dl)
                axs[1].plot(xs, [dl[str(x)]["tau"] if str(x) in dl else dl[x]["tau"] for x in xs], "o-",
                            color=colors[r["model"]], ms=3, label=r["model"])
        axs[0].set_xlabel("draft head")
        axs[0].set_ylabel("acceptance rate (T=1)")
        axs[1].set_xlabel("draft length D")
        axs[1].set_ylabel("tau (greedy)")
        axs[0].legend(frameon=False, fontsize=6)
        fig.tight_layout()
        fig.savefig(os.path.join(out, "acceptance.pdf"))
        fig.savefig(os.path.join(out, "acceptance.png"), dpi=200)
        plt.close(fig)

    if any(r["tau_greedy"] for r in abl):                       # ablation: tau per seed
        fig, ax = plt.subplots(figsize=(3.4, 2.1))
        labels = [f"{r['aux_target']}\nk={r['k']}" for r in abl]
        for i, r in enumerate(abl):
            ax.scatter([i] * len(r["tau_greedy"]), r["tau_greedy"], color="k", s=10, zorder=3)
            if r["tau_greedy"]:
                ax.bar(i, st.fmean(r["tau_greedy"]), color="#8da0cb", width=0.6)
        ax.set_xticks(range(len(abl)), labels)
        ax.set_ylabel("tau (greedy)")
        lo = min((min(r["tau_greedy"]) for r in abl if r["tau_greedy"]), default=1)
        ax.set_ylim(max(1.0, lo - 0.15), None)
        fig.tight_layout()
        fig.savefig(os.path.join(out, "ablation_tau.pdf"))
        fig.savefig(os.path.join(out, "ablation_tau.png"), dpi=200)
        plt.close(fig)

    if bonus:
        fig, ax = plt.subplots(figsize=(3.4, 2.0))
        ns = list(bonus["results"])
        names = list(bonus["results"][ns[0]])
        w = 0.8 / len(names)
        for j, name in enumerate(names):
            ax.bar([i + j * w for i in range(len(ns))], [bonus["results"][n][name]["tokens_per_s"] for n in ns], w,
                   label=name)
        ax.set_xticks([i + w * (len(names) - 1) / 2 for i in range(len(ns))], [f"{n} new tokens" for n in ns])
        ax.set_ylabel("decode tokens/s")
        ax.legend(frameon=False, fontsize=6)
        fig.tight_layout()
        fig.savefig(os.path.join(out, "bonus.pdf"))
        fig.savefig(os.path.join(out, "bonus.png"), dpi=200)
        plt.close(fig)


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=["results/phase1/runs", "results/phase2/runs"])
    ap.add_argument("--evals", nargs="+", default=["results/phase2/eval"])
    ap.add_argument("--bonus", default="results/phase2/bonus/bonus_bench.json")
    ap.add_argument("--out", default="results/phase2")
    a = ap.parse_args()
    R, E = runs(a.runs), evals(a.evals)
    bonus = jload(a.bonus) if os.path.exists(a.bonus) else None
    main_r, abl = main_rows(R, E), ablation_rows(R, E)
    pairs = {"soft − hard (k=4)": paired(R, E, "mtp_k4_short", "soft_mtp_k4_short"),
             "KL − soft (k=4)": paired(R, E, "soft_mtp_k4_short", "kl_mtp_k4_short"),
             "soft − hard (k=2)": paired(R, E, "mtp_k2_short", "soft_mtp_k2_short")}
    os.makedirs(a.out, exist_ok=True)
    md = render_md(main_r, abl, pairs, bonus)
    with open(os.path.join(a.out, "summary.md"), "w", encoding="utf-8") as f:
        f.write(md)
    with open(os.path.join(a.out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump({"main": main_r, "ablation": abl, "paired": pairs, "bonus": bonus}, f, indent=2,
                  default=lambda x: None if isinstance(x, float) and math.isnan(x) else x)
    for name, text in (("table_main.tex", tex_main(main_r)), ("table_ablation.tex", tex_ablation(abl)),
                       ("table_bonus.tex", tex_bonus(bonus) if bonus else "% bonus not run\n"),
                       ("numbers.tex", numbers_tex(main_r, abl, pairs, bonus))):
        with open(os.path.join(a.out, name), "w", encoding="utf-8") as f:
            f.write(text)
    figures(R, main_r, abl, bonus, os.path.join(a.out, "figures"))
    print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
