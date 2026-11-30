"""Campaign runner and results aggregator (the path from raw runs to the submission table)."""
import json
import os
import statistics as st
import subprocess
import sys

import pytest
import yaml
from helpers import run_cfg

from mtp.train import train

ROOT = os.path.join(os.path.dirname(__file__), "..")
ENV = {**os.environ, "PYTHONPATH": os.path.join(ROOT, "src")}


def _py(script, *args):
    return subprocess.run([sys.executable, os.path.join(ROOT, "scripts", script), *args],
                          capture_output=True, text=True, encoding="utf-8", env=ENV)


@pytest.fixture(scope="module")
def campaign(synth_dir, tmp_path_factory):
    """Two arms (k=1 'base_ntp', k=2 'mtp_k2') x three seeds, trained for real on the toy corpus."""
    runs = tmp_path_factory.mktemp("campaign") / "runs"
    for seed in (1, 2, 3):
        for name, k in (("base_ntp", 1), ("mtp_k2", 2)):
            train(run_cfg(synth_dir, runs / f"{name}_s{seed}", k, seed, name=repr(name)))
    return str(runs)


def test_aggregate_matches_hand_computed_statistics(campaign, tmp_path):
    out = tmp_path / "agg"
    r = _py("aggregate_results.py", "--runs", campaign, "--out", str(out))
    assert r.returncode == 0, r.stderr
    s = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    raw = {(n, sd): json.load(open(os.path.join(campaign, f"{n}_s{sd}", "results.json"), encoding="utf-8"))
           for n in ("base_ntp", "mtp_k2") for sd in (1, 2, 3)}
    for n in ("base_ntp", "mtp_k2"):
        losses = [raw[(n, sd)]["last_eval"]["loss"] for sd in (1, 2, 3)]
        assert s["arms"][n]["val_loss"]["mean"] == pytest.approx(st.fmean(losses))
        assert s["arms"][n]["val_loss"]["std"] == pytest.approx(st.stdev(losses))
        assert s["arms"][n]["seeds"] == [1, 2, 3]
    diffs = [raw[("mtp_k2", sd)]["last_eval"]["loss"] - raw[("base_ntp", sd)]["last_eval"]["loss"] for sd in (1, 2, 3)]
    p = s["paired_vs_baseline"]["mtp_k2"]
    assert p["n"] == 3 and p["val_loss"]["values"] == pytest.approx(diffs)
    assert p["val_loss"]["mean"] == pytest.approx(st.fmean(diffs))
    md = (out / "summary.md").read_text(encoding="utf-8")
    assert "| base_ntp | 1 | 3 |" in md and "Paired difference" in md
    tex = (out / "results_table.tex").read_text(encoding="utf-8")
    assert r"\toprule" in tex and r"base\_ntp" in tex and r"$\pm$" in tex
    # an unescaped % would comment out the rest of the header row and break the paper build
    assert r"Top-1 (\%)" in tex


def test_aggregate_refuses_unequal_budgets_unless_overridden(campaign, tmp_path):
    import shutil
    cp = tmp_path / "runs"
    shutil.copytree(campaign, cp)
    p = cp / "mtp_k2_s2" / "results.json"
    rec = json.loads(p.read_text(encoding="utf-8"))
    rec["tokens_seen"] = rec["tokens_seen"] // 2                      # an undisclosed, smaller budget
    p.write_text(json.dumps(rec), encoding="utf-8")
    bad = _py("aggregate_results.py", "--runs", str(cp), "--out", str(tmp_path / "o"))
    assert bad.returncode == 1 and "tokens_seen" in bad.stderr and not (tmp_path / "o").exists()
    ok = _py("aggregate_results.py", "--runs", str(cp), "--out", str(tmp_path / "o"), "--allow-mismatch")
    assert ok.returncode == 0 and "NOT comparable" in ok.stdout


def test_aggregate_warns_below_three_seeds_and_skips_unfinished(synth_dir, tmp_path):
    runs = tmp_path / "runs"
    train(run_cfg(synth_dir, runs / "base_ntp_s1", 1, 1, name="'base_ntp'"))
    train(run_cfg(synth_dir, runs / "unfinished", 2, 1, name="'mtp_k2'"), max_steps=3)
    r = _py("aggregate_results.py", "--runs", str(runs), "--out", str(tmp_path / "o"))
    assert r.returncode == 0 and "fewer than 3 seeds" in r.stderr
    s = json.loads((tmp_path / "o" / "summary.json").read_text(encoding="utf-8"))
    assert list(s["arms"]) == ["base_ntp"] and s["arms"]["base_ntp"]["val_loss"]["std"] is None


def test_aggregate_with_no_runs_fails_cleanly(tmp_path):
    r = _py("aggregate_results.py", "--runs", str(tmp_path), "--out", str(tmp_path / "o"))
    assert r.returncode == 2 and "no completed runs" in r.stderr


def test_runner_is_seed_major_resumable_and_evaluates_test_once(synth_dir, tmp_path):
    cfg_dir = tmp_path / "configs"
    cfg_dir.mkdir()
    for name, k in (("base_ntp", 1), ("mtp_k2", 2)):
        d = json.loads(json.dumps(run_cfg(synth_dir, tmp_path / "x", k, name=repr(name)).to_dict()))
        d["train"]["out_dir"] = str(tmp_path / "runs" / "{name}_s{seed}")
        (cfg_dir / f"{name}.yaml").write_text(yaml.safe_dump(d), encoding="utf-8")
    args = ["--config-dir", str(cfg_dir), "--arms", "base_ntp", "mtp_k2", "--seeds", "1", "2"]
    plan = _py("run_phase1.py", *args, "--dry-run")
    order = [ln.split(":")[0].split() for ln in plan.stdout.splitlines() if "seed" in ln]
    assert [(a, s) for a, _, s in order] == [("base_ntp", "1"), ("mtp_k2", "1"), ("base_ntp", "2"), ("mtp_k2", "2")]
    assert not (tmp_path / "runs").exists(), "dry run must not create anything"

    first = _py("run_phase1.py", *args, "--test-eval")
    assert first.returncode == 0, first.stdout[-500:] + first.stderr[-500:]
    for name in ("base_ntp", "mtp_k2"):
        for seed in (1, 2):
            rd = tmp_path / "runs" / f"{name}_s{seed}"
            assert (rd / "results.json").exists() and (rd / "test_eval.json").exists()
    te = tmp_path / "runs" / "base_ntp_s1" / "test_eval.json"
    before = te.read_bytes()
    again = _py("run_phase1.py", *args, "--test-eval")
    assert again.returncode == 0 and "already completed" in again.stdout
    assert "test split is evaluated once" in again.stdout
    assert te.read_bytes() == before
