"""Phase 2: Soft-MTP (gradient-routed self-distillation) and the explicit-KL ablation, on the real model.

Checks the properties the method rests on (ADR-005), in float64:
  * forward loss value is identical to Standard (hard) MTP;
  * aux-head hidden gradient equals the closed form  w_j/n_j * (p_j - q) W  at routable valid positions,
    equals the hard gradient on the unaligned tail, and is zero on masked positions;
  * main-head gradient and the gradient on the shared unembedding W (through the heads) are unchanged;
  * the explicit-KL ablation has the same head gradient but a different W gradient;
  * the trunk gradient differs from hard MTP (the method changes what the trunk learns);
  * a hard-target config keeps the Phase 1 trajectory fingerprint (finished runs stay valid).
"""
import json
import os

import pytest
import torch
import torch.nn.functional as F
from helpers import run_cfg

from mtp.config import RunConfig, _build
from mtp.loss import multi_head_loss
from mtp.model import MTPModel
from mtp.targets import IGNORE_INDEX as IGN
from mtp.targets import build_head_targets
from mtp.train import train

ROOT = os.path.join(os.path.dirname(__file__), "..")


def _batch(tiny_cfg, k=4, T=16, H=4, B=3, seed=0):
    torch.manual_seed(seed)
    model = MTPModel(tiny_cfg(k=k), init_seed=seed).double()
    window = torch.randint(1, 64, (B, T + H))
    window[0, 6] = 0                      # document boundaries -> masked positions
    window[2, 11] = 0
    tg = build_head_targets(window, T, k, eos_id=0)
    return model, window[:, :T], tg


def _leaf_grads(model, ids, tg, mode, lam=0.8):
    hs = [h.detach().requires_grad_(True) for h in model.heads_forward(ids)]
    W = model.embed_tokens.weight.detach().clone().requires_grad_(True)
    loss, _ = multi_head_loss(hs, W, tg, lam, mode)
    loss.backward()
    return loss.detach(), [h.grad for h in hs], W.grad, hs, W


def test_soft_forward_value_equals_hard(tiny_cfg):
    model, ids, tg = _batch(tiny_cfg)
    hs = model.heads_forward(ids)
    W = model.embed_tokens.weight
    hard, ph = multi_head_loss(hs, W, tg, 0.8, "hard")
    soft, ps = multi_head_loss(hs, W, tg, 0.8, "soft")
    assert hard.item() == soft.item()
    assert all(torch.equal(a, b) for a, b in zip(ph["per_head"], ps["per_head"], strict=True))


def test_soft_head_gradient_matches_closed_form(tiny_cfg):
    k, lam = 4, 0.8
    model, ids, tg = _batch(tiny_cfg, k=k)
    _, g_soft, _, hs, W = _leaf_grads(model, ids, tg, "soft", lam)
    _, g_hard, _, _, _ = _leaf_grads(model, ids, tg, "hard", lam)
    T = ids.shape[1]
    q = F.softmax(hs[0].detach() @ W.detach().T, -1)
    w = lam / (k - 1)
    assert torch.allclose(g_soft[0], g_hard[0], atol=1e-14), "main-head gradient must be unchanged"
    for j in range(1, k):
        nj = (tg[:, j] != IGN).sum()
        p = F.softmax(hs[j].detach() @ W.detach().T, -1)
        want = w / nj * (p[:, :T - j] - q[:, j:]) @ W.detach()
        valid = (tg[:, j, :T - j] != IGN).unsqueeze(-1)
        got = g_soft[j][:, :T - j]
        assert torch.allclose(got * valid, want * valid, atol=1e-13), f"head {j + 1}: closed form violated"
        assert torch.all(got[~valid.expand_as(got)] == 0), "masked positions must get no gradient"
        assert torch.allclose(g_soft[j][:, T - j:], g_hard[j][:, T - j:], atol=1e-14), "tail keeps hard target"


def test_soft_W_gradient_equals_hard_and_kl_differs(tiny_cfg):
    model, ids, tg = _batch(tiny_cfg)
    _, gs, Ws, _, _ = _leaf_grads(model, ids, tg, "soft")
    _, gh, Wh, _, _ = _leaf_grads(model, ids, tg, "hard")
    _, gk, Wk, _, _ = _leaf_grads(model, ids, tg, "kl")
    assert torch.allclose(Ws, Wh, atol=1e-14)
    assert (Ws - Wk).abs().max() > 1e-6, "explicit KL must also train W towards q"
    for a, b in zip(gs, gk, strict=True):
        assert torch.allclose(a, b, atol=1e-13), "KL and soft must give the same head/trunk gradient"


def test_soft_changes_trunk_gradient(tiny_cfg):
    grads = {}
    for mode in ("hard", "soft"):
        model, ids, tg = _batch(tiny_cfg)
        loss, _ = multi_head_loss(model.heads_forward(ids), model.embed_tokens.weight, tg, 1.0, mode)
        loss.backward()
        grads[mode] = model.layers[0].mlp.up_proj.weight.grad.clone()
    assert (grads["hard"] - grads["soft"]).abs().max() > 1e-8


def test_k1_soft_is_plain_ntp(tiny_cfg):
    model, ids, tg = _batch(tiny_cfg, k=1)
    hs = model.heads_forward(ids)
    a, _ = multi_head_loss(hs, model.embed_tokens.weight, tg, 1.0, "soft")
    b, _ = multi_head_loss(hs, model.embed_tokens.weight, tg, 1.0, "hard")
    assert a.item() == b.item()


def test_unknown_aux_target_rejected(tiny_cfg):
    model, ids, tg = _batch(tiny_cfg)
    with pytest.raises(ValueError):
        multi_head_loss(model.heads_forward(ids), model.embed_tokens.weight, tg, 1.0, "nope")


def test_hard_default_keeps_phase1_trajectory_fingerprint():
    p = os.path.join(ROOT, "results", "phase1", "runs", "mtp_k4_s1", "config.json")
    rec = json.load(open(p, encoding="utf-8"))
    cfg = _build(RunConfig, rec["config"])
    assert cfg.loss.aux_target == "hard"
    assert cfg.trajectory_fingerprint() == rec["trajectory_fingerprint"]
    cfg.loss.aux_target = "soft"
    assert cfg.trajectory_fingerprint() != rec["trajectory_fingerprint"]


@pytest.mark.parametrize("mode", ["soft", "kl"])
def test_training_runs_end_to_end(synth_dir, tmp_path, mode):
    """The variant trains through the real loop (finite, completed) and stays close to hard MTP on the toy task."""
    hard = train(run_cfg(synth_dir, tmp_path / "hard", k=3))
    r = train(run_cfg(synth_dir, tmp_path / mode, k=3, **{"loss.aux_target": repr(mode)}))
    assert r["completed"] and r["nonfinite_steps"] == 0
    assert abs(r["last_eval"]["loss"] - hard["last_eval"]["loss"]) < 0.1
    assert r["trajectory_fingerprint"] != hard["trajectory_fingerprint"]
