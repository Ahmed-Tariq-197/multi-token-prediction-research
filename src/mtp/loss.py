"""Weighted multi-head cross-entropy, with the Phase 2 auxiliary-target variants.

    L = sum_i w_i * L_i,   w_1 = 1,   w_i = lam / (k - 1)  for i = 2..k
    L_i = mean over head i's VALID positions of  -log p_i(x_{t+i} | x_{<=t})

Matches the normalisation used by Soft-MTP (L_NTP + lam * mean_j L_MTP_j) so that Phase 2 changes only the gradient
routing, not the weighting. Gloeckle et al. use an unweighted sum; that corresponds to lam = k - 1 here.
k = 1 reduces exactly to the standard next-token loss.

Auxiliary-head target (`aux_target`, Phase 2; head 1 is ALWAYS trained on the one-hot next token):
  hard  Standard MTP: aux head i is trained on the realised token x_{t+i} (one-hot).
  soft  Improved MTP (Soft-MTP, Teoh 2026): the forward value is IDENTICAL to `hard`, but a straight-through term
        re-routes the main head's gradient so that aux head i at position t is pulled towards the main head's own
        distribution q at the aligned position t+i-1 (which predicts the same token x_{t+i}) instead of the one-hot.
        Gradient on h_i(t):   w_i / n_i * (p_i(t) - q(t+i-1)) W         (closed form, tested in tests/test_soft_mtp.py)
        Gradient on W: identical to `hard`. No extra parameters, no extra matmul.
  kl    Ablation: an explicit soft-target cross-entropy CE(stopgrad(q), p_i) (= KL + const). Same h_i/trunk gradient
        as `soft`, but the shared unembedding W also receives the distillation gradient.
The last i-1 positions of aux head i have no aligned main-head position inside the window; they keep the hard target
in every mode (3 of 1024 positions per window for k=4).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .targets import IGNORE_INDEX

AUX_TARGETS = ("hard", "soft", "kl")


def _upcast(x: torch.Tensor) -> torch.Tensor:
    """fp16/bf16 -> fp32 for softmax/CE; never downcast fp64 (used by the tests)."""
    return x.float() if x.dtype in (torch.float16, torch.bfloat16) else x


def head_weights(k: int, lam: float) -> list[float]:
    return [1.0] + [lam / (k - 1)] * (k - 1) if k > 1 else [1.0]


def head_ce(h: torch.Tensor, W: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Mean CE over valid targets (fp32 logits). Returns (loss, n_valid). Zero loss if nothing is valid."""
    logits = F.linear(h, W)
    if logits.dtype in (torch.float16, torch.bfloat16):
        logits = logits.float()               # fp32 softmax/CE; never downcast fp64 (used by tests)
    n_valid = (target != IGNORE_INDEX).sum()
    if n_valid == 0:
        return logits.sum() * 0.0, n_valid
    loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), target.reshape(-1),
                           ignore_index=IGNORE_INDEX, reduction="sum") / n_valid
    return loss, n_valid


def soft_route(hiddens: list[torch.Tensor], targets: torch.Tensor, lam: float) -> torch.Tensor:
    """Main-head hidden with the Soft-MTP straight-through term added (value unchanged, gradient re-routed).

    Aux head with 0-based index j (offset j+1) at position t predicts the same token as the main head at position
    t+j. We add  c_j * m_j(t) * (h_j(t).detach() - h_j(t))  to the main hidden at t+j, with c_j = w_j * n_1 / n_j so
    that the one-hot part of the aux head's own hard-CE gradient is cancelled exactly and replaced by q.
    """
    h1 = hiddens[0]
    k, T = len(hiddens), h1.shape[1]
    w = head_weights(k, lam)
    n1 = (targets[:, 0] != IGNORE_INDEX).sum().clamp(min=1)
    delta = torch.zeros_like(h1)
    for j in range(1, k):
        if T - j <= 0:
            continue
        hj = hiddens[j][:, :T - j]
        m = (targets[:, j, :T - j] != IGNORE_INDEX).unsqueeze(-1).to(hj.dtype)
        nj = (targets[:, j] != IGNORE_INDEX).sum().clamp(min=1)
        c = w[j] * n1.to(hj.dtype) / nj.to(hj.dtype)
        delta = delta + F.pad(c * m * (hj.detach() - hj), (0, 0, j, 0))
    return h1 + delta


def _kl_head_loss(hj: torch.Tensor, W: torch.Tensor, target: torch.Tensor, q: torch.Tensor, j: int):
    """Soft-target CE against the detached main-head distribution q (aligned), hard CE on the unaligned tail."""
    T = hj.shape[1]
    lp = F.log_softmax(_upcast(F.linear(hj, W)), -1)
    valid = target != IGNORE_INDEX
    n = valid.sum()
    hard_nll = -lp.gather(-1, target.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    per_pos = hard_nll
    if T - j > 0:
        soft = -(q[:, j:] * lp[:, :T - j]).sum(-1)
        per_pos = torch.cat([soft, hard_nll[:, T - j:]], 1)
    if n == 0:
        z = lp.sum() * 0.0
        return z, z.detach()
    vf = valid.to(per_pos.dtype)
    return (per_pos * vf).sum() / n, ((hard_nll * vf).sum() / n).detach()


def multi_head_loss(hiddens: list[torch.Tensor], W: torch.Tensor, targets: torch.Tensor,
                    lam: float = 1.0, aux_target: str = "hard") -> tuple[torch.Tensor, dict]:
    """hiddens: k tensors [B,T,d] (post-norm); targets: [B,k,T]. Returns (total, detached per-head HARD CE losses)."""
    k = len(hiddens)
    assert targets.shape[1] == k, f"targets have {targets.shape[1]} heads, model has {k}"
    if aux_target not in AUX_TARGETS:
        raise ValueError(f"aux_target must be one of {AUX_TARGETS}, got {aux_target!r}")
    w = head_weights(k, lam)
    total, per_head = 0.0, []
    if k > 1 and aux_target == "soft":
        hiddens = [soft_route(hiddens, targets, lam)] + list(hiddens[1:])
    if k > 1 and aux_target == "kl":
        l1, _ = head_ce(hiddens[0], W, targets[:, 0])
        per_head.append(l1.detach())
        total = l1
        with torch.no_grad():
            q = F.softmax(_upcast(F.linear(hiddens[0], W)), -1)
        for j in range(1, k):
            lj, hard_j = _kl_head_loss(hiddens[j], W, targets[:, j], q, j)
            per_head.append(hard_j)
            total = total + w[j] * lj
        return total, {"per_head": per_head, "weights": w}
    for i, h in enumerate(hiddens):
        li, _ = head_ce(h, W, targets[:, i])
        per_head.append(li.detach())
        total = total + w[i] * li
    return total, {"per_head": per_head, "weights": w}
