"""Writes kaggle/03_train_phase2_gpu_{A,B,C}.ipynb (the TAG/JOBS cell selects the kernel) and 04_eval_phase2_gpu.ipynb.

  python kaggle/make_phase2_notebook.py            # then push with the Kaggle CLI (see docs/WORKFLOW.md)
"""
import json
import os
import sys

SETTINGS = '''# ---- settings (kernel A and kernel B differ ONLY in TAG and JOBS)
REPO_URL = "https://github.com/Ahmed-Tariq-197/multi-token-prediction-research.git"
BRANCH = "phase2/soft-mtp"
TAG = "{tag}"
FULL = 521666560          # Phase 1 budget (tokens), identical for the three main models
SHORT = FULL // 4         # ablation budget (1990 steps); every ablation arm shares it
COMMON = ["train.micro_batch_size=8", "train.lr=0.001", "train.compile=True", "train.ckpt_every=200"]
# one list per GPU: (config arm, seeds, name suffix, total tokens); each GPU runs its list sequentially
JOBS = {jobs}
TIME_LIMIT_H = 11.0
'''

JOBS = {
    "A": [[("soft_mtp_k4", [1], "", "FULL")],
          [("mtp_k4", [1], "_short", "SHORT"), ("soft_mtp_k4", [1], "_short", "SHORT"),
           ("kl_mtp_k4", [1], "_short", "SHORT")]],
    "B": [[("mtp_k4", [2], "_short", "SHORT"), ("soft_mtp_k4", [2], "_short", "SHORT"),
           ("kl_mtp_k4", [2], "_short", "SHORT")],
          [("mtp_k2", [1, 2], "_short", "SHORT"), ("soft_mtp_k2", [1, 2], "_short", "SHORT")]],
    # re-run of A's GPU-0 job (it never started in A: empty --name-suffix) + a third ablation seed
    "C": [[("soft_mtp_k4", [1], "", "FULL")],
          [("mtp_k4", [3], "_short", "SHORT"), ("soft_mtp_k4", [3], "_short", "SHORT")]],
}

SETUP = '''import glob, json, os, shutil, subprocess, sys, time
W = "/kaggle/working"
!nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
!rm -rf /tmp/repo && git clone -q --branch {BRANCH} {REPO_URL} /tmp/repo
!pip install -q -e "/tmp/repo[dev]"
os.chdir("/tmp/repo")
print(subprocess.check_output(["git", "log", "--oneline", "-1"], text=True))
mans = [p for p in glob.glob("/kaggle/input/**/manifest.json", recursive=True)
        if os.path.exists(os.path.join(os.path.dirname(p), "train.bin"))]
assert mans, "prepared data not found (kernel source mtp-prepare-data)"
os.makedirs("data", exist_ok=True)
if not os.path.exists("data/fineweb_edu_8k"):
    os.symlink(os.path.dirname(mans[0]), "data/fineweb_edu_8k")
os.makedirs(f"{W}/runs", exist_ok=True)
if not os.path.exists("runs"):
    os.symlink(f"{W}/runs", "runs")
import torch
env = {"torch": torch.__version__, "cuda": torch.version.cuda, "gpus": [torch.cuda.get_device_name(i)
       for i in range(torch.cuda.device_count())], "commit": subprocess.check_output(["git", "rev-parse", "HEAD"],
       text=True).strip(), "tag": TAG}
json.dump(env, open(f"{W}/env_{TAG}.json", "w"), indent=1)
print(env)
!python -m pytest -q tests/test_soft_mtp.py tests/test_loss.py
'''

TRAIN = '''def progress():
    for d in sorted(glob.glob(f"{W}/runs/*_s*")):
        res = os.path.join(d, "results.json")
        if os.path.exists(res):
            r = json.load(open(res))
            print(f"{os.path.basename(d):24s} DONE  val loss {r['last_eval']['loss']:.4f}  top1 {r['last_eval']['top1']:.4f}"
                  f"  train {r['train_time_s'] / 3600:.2f} h  mem {r['peak_mem_gb']:.2f} GB")
        elif os.path.exists(os.path.join(d, "log.jsonl")):
            tr = [json.loads(l) for l in open(os.path.join(d, "log.jsonl")) if '"train"' in l]
            if tr:
                print(f"{os.path.basename(d):24s} step {tr[-1]['step']}  loss {tr[-1]['loss']:.3f}  "
                      f"{tr[-1]['tokens_per_s']:.0f} tok/s")

os.makedirs(f"{W}/logs", exist_ok=True)
scripts = []
for gpu, jobs in enumerate(JOBS):
    lines = []
    for arm, seeds, suffix, budget in jobs:
        tokens = FULL if budget == "FULL" else SHORT
        cmd = [sys.executable, "scripts/run_phase1.py", "--arms", arm, "--seeds", *map(str, seeds),
               "--set", f"train.total_tokens={tokens}", *COMMON]
        if suffix:                       # an empty suffix must not be passed (argparse needs a value)
            cmd[cmd.index("--set"):cmd.index("--set")] = ["--name-suffix", suffix]
        if budget == "FULL":
            cmd.append("--test-eval")
        lines.append(" ".join(cmd))
    scripts.append(" ; ".join(lines))
procs = []
for gpu, sh in enumerate(scripts):
    envv = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)}
    log = open(f"{W}/logs/{TAG}_gpu{gpu}.log", "a")
    procs.append(subprocess.Popen(sh, shell=True, env=envv, stdout=log, stderr=subprocess.STDOUT))
    print("GPU", gpu, "->", sh)
deadline = time.time() + TIME_LIMIT_H * 3600
while any(p.poll() is None for p in procs) and time.time() < deadline:
    time.sleep(300)
    print(time.strftime("%H:%M"), "-" * 40)
    progress()
for p in procs:
    if p.poll() is None:
        p.terminate(); p.wait(timeout=120)
progress()
for gpu in range(len(scripts)):
    print(open(f"{W}/logs/{TAG}_gpu{gpu}.log").read()[-3000:])
'''

EVAL = '''# Inference-side evaluation with the LATEST code of the branch (written while this kernel was training).
# Non-fatal: if it fails, a separate evaluation kernel is run on this kernel's output.
for d in glob.glob(f"{W}/runs/*_s*"):
    if os.path.exists(os.path.join(d, "final.pt")) and os.path.exists(os.path.join(d, "latest.pt")):
        os.remove(os.path.join(d, "latest.pt"))       # keep only final weights in the output
subprocess.run("git pull -q origin " + BRANCH + " && git log --oneline -1", shell=True)
p1 = [os.path.dirname(p) for p in glob.glob("/kaggle/input/**/runs/*/final.pt", recursive=True)]
p1 = p1 if TAG in ("A", "B") else []      # Phase 1 models were already evaluated by kernel A
mine = [os.path.dirname(p) for p in glob.glob(f"{W}/runs/*/final.pt")]
print("phase 1 checkpoints:", p1)
if os.path.exists("scripts/eval_phase2.py"):
    r = subprocess.run([sys.executable, "scripts/eval_phase2.py", "--run-dirs", *p1, *mine,
                        "--out", f"{W}/eval_{TAG}"], capture_output=True, text=True)
    print(r.stdout[-6000:], r.stderr[-4000:])
if TAG == "A" and os.path.exists("scripts/bench_bonus.py"):
    base = [d for d in p1 if d.rstrip("/").endswith("base_ntp_s1")]
    if base:
        r = subprocess.run([sys.executable, "scripts/bench_bonus.py", "--run-dir", base[0],
                            "--out", f"{W}/bonus_{TAG}"], capture_output=True, text=True)
        print(r.stdout[-6000:], r.stderr[-4000:])
bundle = f"{W}/phase2_{TAG}_bundle"
shutil.rmtree(bundle, ignore_errors=True)
for d in glob.glob(f"{W}/runs/*_s*"):
    dst = os.path.join(bundle, "runs", os.path.basename(d))
    os.makedirs(dst, exist_ok=True)
    for f in os.listdir(d):
        if f.endswith((".json", ".jsonl")):
            shutil.copy(os.path.join(d, f), dst)
for extra in glob.glob(f"{W}/eval_*") + glob.glob(f"{W}/bonus_*") + glob.glob(f"{W}/logs") + glob.glob(f"{W}/env_*"):
    if os.path.isdir(extra):
        shutil.copytree(extra, os.path.join(bundle, os.path.basename(extra)), dirs_exist_ok=True)
    else:
        shutil.copy(extra, bundle)
shutil.make_archive(bundle, "zip", bundle)
print("bundle:", bundle + ".zip")
'''


EVAL_ONLY = '''# Fallback / re-run: inference evaluation + bonus on the checkpoints of mtp-phase1-run2, mtp-phase2-a, mtp-phase2-b
import glob, os, subprocess, sys, shutil
W = "/kaggle/working"
BRANCH = "phase2/soft-mtp"
subprocess.run(f"rm -rf /tmp/repo && git clone -q --branch {BRANCH} "
               "https://github.com/Ahmed-Tariq-197/multi-token-prediction-research.git /tmp/repo", shell=True, check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-e", "/tmp/repo"], check=True)
os.chdir("/tmp/repo")
mans = [p for p in glob.glob("/kaggle/input/**/manifest.json", recursive=True)
        if os.path.exists(os.path.join(os.path.dirname(p), "val.bin"))]
os.makedirs("data", exist_ok=True)
os.symlink(os.path.dirname(mans[0]), "data/fineweb_edu_8k")
dirs = sorted({os.path.dirname(p) for p in glob.glob("/kaggle/input/**/runs/*/final.pt", recursive=True)},
              key=os.path.basename)
print(dirs)
r = subprocess.run([sys.executable, "scripts/eval_phase2.py", "--run-dirs", *dirs, "--out", f"{W}/eval"],
                   capture_output=True, text=True)
print(r.stdout[-8000:], r.stderr[-4000:])
base = [d for d in dirs if d.endswith("base_ntp_s1")][0]
r = subprocess.run([sys.executable, "scripts/bench_bonus.py", "--run-dir", base, "--out", f"{W}/bonus"],
                   capture_output=True, text=True)
print(r.stdout[-4000:], r.stderr[-4000:])
'''


def cell(src, kind="code"):
    c = {"cell_type": kind, "metadata": {}, "source": src.splitlines(keepends=True)}
    if kind == "code":
        c.update(execution_count=None, outputs=[])
    return c


def build(tag: str) -> dict:
    jobs = repr(JOBS[tag])
    md = (f"# 03 - Phase 2 on Kaggle T4 x2 (kernel {tag})\n\nImproved MTP (Soft-MTP) at the Phase 1 budget, and the "
          "ablation runs at 1/4 budget. Inputs: mtp-prepare-data (data) and mtp-phase1-run2 (Phase 1 checkpoints, used "
          "only by the inference evaluation). Generated by kaggle/make_phase2_notebook.py.")
    return {"cells": [cell(md, "markdown"), cell(SETTINGS.format(tag=tag, jobs=jobs)), cell(SETUP), cell(TRAIN),
                      cell(EVAL)],
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                         "language_info": {"name": "python"}},
            "nbformat": 4, "nbformat_minor": 5}


if __name__ == "__main__":
    out_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(__file__)
    nb = build("A")
    nb["cells"] = [cell("# 04 - Phase 2 inference evaluation only (fallback)", "markdown"), cell(EVAL_ONLY)]
    with open(os.path.join(out_dir, "04_eval_phase2_gpu.ipynb"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(nb, f, indent=1)
    for tag in ("A", "B", "C"):
        path = os.path.join(out_dir, f"03_train_phase2_gpu_{tag}.ipynb")
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            json.dump(build(tag), f, indent=1)
        print("wrote", path)
