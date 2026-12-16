"""Run the Phase 1 campaign: every arm x every seed, resumable and safe to re-run.

  python scripts/run_phase1.py --arms base_ntp mtp_k2 mtp_k4 --seeds 1 2 3 --set train.total_tokens=<from budget.py>
  python scripts/run_phase1.py --arms base_ntp mtp_k4 --seeds 1 2 3 --test-eval        # at the very end, once

Order is seed-major (all arms of seed 1, then seed 2, ...), so an interrupted campaign still leaves complete paired
comparisons. Re-running skips finished runs (the trainer returns stored results) and resumes unfinished ones from
`latest.pt`. `--test-eval` evaluates each finished run on the TEST split once and writes `<run>/test_eval.json`;
it never overwrites an existing file. Use --dry-run to print the plan.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import torch  # noqa: E402

from mtp.config import load_config  # noqa: E402
from mtp.data import TokenFile, load_manifest  # noqa: E402
from mtp.evaluate import evaluate, load_model_from_checkpoint  # noqa: E402
from mtp.train import train  # noqa: E402


def plan(arms: list[str], seeds: list[int], config_dir: str, overrides: list[str], suffix: str = ""):
    for seed in seeds:
        for arm in arms:
            extra = [f"name={arm}{suffix}"] if suffix else []
            yield arm, seed, load_config(os.path.join(config_dir, f"{arm}.yaml"), [f"seed={seed}", *extra, *overrides])


def test_eval_once(cfg, force: bool = False) -> str:
    out = os.path.join(cfg.train.out_dir, "test_eval.json")
    if os.path.exists(out) and not force:
        print(f"[skip] {out} exists (test split is evaluated once)")
        return out
    device = cfg.train.device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model_from_checkpoint(os.path.join(cfg.train.out_dir, "final.pt"), cfg.model, device)
    bpt = load_manifest(cfg.data.manifest).get("bytes_per_token", {}).get("test")
    res = evaluate(model, TokenFile(cfg.data.test_bin), cfg, device, None, bytes_per_token=bpt)
    res.update(split="test", config_fingerprint=cfg.fingerprint())
    with open(out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", default=["base_ntp", "mtp_k4"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--config-dir", default=os.path.join(os.path.dirname(__file__), "..", "configs"))
    ap.add_argument("--set", nargs="*", default=[], help="overrides applied to every run, e.g. train.total_tokens=...")
    ap.add_argument("--name-suffix", default="", help="appended to every run name, e.g. _short for ablation runs")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--test-eval", action="store_true",
                    help="after training, evaluate finished runs on the test split once")
    a = ap.parse_args()
    runs = list(plan(a.arms, a.seeds, a.config_dir, a.set, a.name_suffix))
    for arm, seed, cfg in runs:
        print(f"{arm:10s} seed {seed}: k={cfg.model.num_pred_heads} tokens={cfg.train.total_tokens:,} "
              f"-> {cfg.train.out_dir}")
    if a.dry_run:
        return 0
    failed = []
    for arm, seed, cfg in runs:
        try:
            r = train(cfg)
            done = r.get("completed")
            print(f"[{'done' if done else 'partial'}] {arm} seed {seed}: val loss "
                  f"{(r.get('last_eval') or {}).get('loss', float('nan')):.4f}")
            if a.test_eval and done:
                test_eval_once(cfg)
        except Exception as e:  # noqa: BLE001 - keep the campaign going; report at the end
            failed.append((arm, seed, repr(e)))
            print(f"[FAILED] {arm} seed {seed}: {e!r}")
    if failed:
        print("failed runs:", failed)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
