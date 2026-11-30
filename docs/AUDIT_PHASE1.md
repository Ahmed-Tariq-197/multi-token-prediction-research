# Phase 1 audit checklist (tick before any push to `main`)
Legend: [x] done and verified in the authoring environment (CPU sandbox, torch 2.15) · [~] partly verified · [ ] not done.
Test counts are deliberately not hard-coded here: CI output is the source of truth.

## Engineering (code)
- [x] Model, targets, loss, data, train/eval written; MTP tests for shifted targets, valid-position/cross-document masking,
      per-head gradient flow, no future leakage, KV-cache equivalence, paired-seed init
- [x] Reference parity with `transformers.LlamaForCausalLM` (fp64), two rope_theta values, plus a negative control
- [x] Resume exactness (CPU), clean logs after crash, finished-run immutability, config-drift refusal, manifest/data checks,
      non-finite step handling, versioned self-describing checkpoints, eval-overwrite protection
- [x] Shared evaluator verified against an independent per-token brute-force implementation; exact eval-window counts
- [x] Packaging: editable install, `mtp-train` / `mtp-eval` entry points, honest dependency bounds, `ruff check .` clean
- [x] CI workflow written (Ubuntu + Windows × Py 3.10/3.12, HF parity required) — executed on GitHub (PRs #6–#8 green)
- [x] Windows execution of the test-suite (local Windows 11 + CI windows job)
- [x] GPU: full test-suite (90/90) on a Kaggle T4; fp16 + GradScaler + torch.compile used in training, 0 non-finite steps
- [x] `scripts/prepare_data.py --source hf` executed on Kaggle (2M-token sanity pass, then the full 817M-token prep)

## Submission artifacts
- [x] Campaign runner (`scripts/run_phase1.py`) and results aggregator (`scripts/aggregate_results.py`): tested against
      hand-computed statistics; fairness gate and test-once behaviour tested
- [x] Draft paper `paper/main.tex` (IEEE, compiles cleanly with latexmk on the authoring machine, bibliography clean);
      all pending items are red TODOs — **[ ] none may remain at submission**
- [~] Bibliography: entries marked `[memory]` in `paper/references.bib` still need verification
- [x] `paper compiles` CI job executed on GitHub (commands verified locally only)
- [x] Team names, dataset revision, tokenizer hash, budget, GPU model and all measured numbers filled in

## Experiments / science
- [x] Calibration sweep done and budget derived on a T4 (`results/phase1/kaggle/calib_t4.json`, `budget.json`; overrides passed on the command line, configs unchanged)
- [~] Base NTP and Standard MTP (k=4) trained, **1 seed** (deadline decision), logs/configs/results in `results/phase1/`; LR sweep and seed-variance pilot NOT done (paper states this)
- [x] One test-split evaluation per arm, at the end
- [x] Draft paper (setup, MTP implementation, Base vs MTP results, limitations, improvement proposal with ≥3 sources)

## Team / process
- [ ] Every member ran the pipeline end to end and can explain targets/loss/masking without notes
- [ ] Module owners/reviewers filled in (CONTRIBUTING.md); branch protection enabled on `main`
- [ ] A second member reproduced the README commands on a clean clone
- [ ] Old remote branches `phase1/initial-scaffold`, `revert-1-phase1/initial-scaffold` deleted after the audit branch is published
