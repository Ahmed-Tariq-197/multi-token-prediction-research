"""Self-speculative decoding is lossless: greedy output equals plain greedy decoding; sampling preserves the
distribution of the verifier (statistical check on a tiny vocabulary)."""
import torch

from mtp.model import MTPModel
from mtp.speculative import generate_plain, generate_speculative


def _model(tiny_cfg, k=4, seed=0, vocab=64):
    torch.manual_seed(seed)
    return MTPModel(tiny_cfg(k=k, vocab_size=vocab), init_seed=seed).double().eval()


def test_greedy_speculative_equals_plain_greedy(tiny_cfg):
    for seed in range(3):
        m = _model(tiny_cfg, seed=seed)
        prompt = torch.randint(1, 64, (1, 7), generator=torch.Generator().manual_seed(seed))
        a = generate_plain(m, prompt, 30)
        b = generate_speculative(m, prompt, 30)
        assert a.tokens == b.tokens
        assert b.tau >= 1.0


def test_all_accepted_path_with_oracle_drafts(tiny_cfg):
    """Drafts forced to the true greedy continuation: every draft is accepted, tau = k, output still identical."""
    m = _model(tiny_cfg, k=4, seed=1)
    prompt = torch.randint(1, 64, (1, 5), generator=torch.Generator().manual_seed(1))
    ref = generate_plain(m, prompt, 40).tokens
    L0 = prompt.shape[1]
    b = generate_speculative(m, prompt, 40, draft_override=lambda pos, j: ref[pos - L0] if pos - L0 < 40 else 0)
    assert b.tokens == ref
    assert all(a == 4 for a in b.accepted_per_step[:-1])
    assert b.forwards <= 11


def test_partial_acceptance_path(tiny_cfg):
    """Only the first draft is right: exercises reject-after-accept and cache truncation."""
    m = _model(tiny_cfg, k=4, seed=2)
    prompt = torch.randint(1, 64, (1, 5), generator=torch.Generator().manual_seed(2))
    ref = generate_plain(m, prompt, 40).tokens
    L0 = prompt.shape[1]
    b = generate_speculative(m, prompt, 40,
                             draft_override=lambda pos, j: (ref[pos - L0] if j == 0 and pos - L0 < 40 else 63))
    assert b.tokens == ref
    assert b.draft_accepts[0] > 0 and b.draft_accepts[1] <= b.draft_attempts[1]


def test_k1_model_degrades_to_plain(tiny_cfg):
    m = _model(tiny_cfg, k=1)
    prompt = torch.randint(1, 64, (1, 4), generator=torch.Generator().manual_seed(0))
    assert generate_speculative(m, prompt, 12).tokens == generate_plain(m, prompt, 12).tokens


def test_sampling_preserves_verifier_distribution(tiny_cfg):
    """Joint distribution of the first 2 sampled tokens (vocab 6 -> 36 cells) must match plain sampling."""
    m = _model(tiny_cfg, k=3, seed=3, vocab=6)
    with torch.no_grad():
        for blk in m.aux_blocks:             # make drafts informative but wrong-ish so both branches are taken
            blk.mlp.down_proj.weight.mul_(5)
    prompt = torch.tensor([[1, 2, 3]])
    N = 6000
    with torch.no_grad():                    # exact joint distribution of plain sampling with the main head
        p0 = torch.softmax(m(prompt)[0][0, -1], -1)
        exact = torch.zeros(36, dtype=torch.float64)
        for t0 in range(6):
            p1 = torch.softmax(m(torch.cat([prompt, torch.tensor([[t0]])], 1))[0][0, -1], -1)
            exact[t0 * 6:(t0 + 1) * 6] = p0[t0] * p1
    g = torch.Generator().manual_seed(1)
    emp = torch.zeros(36, dtype=torch.float64)
    rejections = 0
    for _ in range(N):
        st = generate_speculative(m, prompt, 2, temperature=1.0, generator=g)
        emp[st.tokens[0] * 6 + st.tokens[1]] += 1
        rejections += st.draft_attempts[0] - st.draft_accepts[0]
    emp /= N
    tv = 0.5 * (emp - exact).abs().sum().item()
    assert 0 < rejections < N, "both the accept and the reject branch must be exercised"
    assert tv < 0.05, f"total variation {tv:.3f} between speculative sampling and the exact verifier distribution"
