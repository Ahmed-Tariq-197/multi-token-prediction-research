"""Bonus optimisation: the static-cache step is the same computation as the standard dynamic-cache decoding."""
import torch

from mtp.fastdecode import StaticGreedyDecoder
from mtp.model import MTPModel
from mtp.speculative import generate_plain


def test_static_cache_greedy_equals_standard_greedy(tiny_cfg):
    for seed in range(3):
        torch.manual_seed(seed)
        m = MTPModel(tiny_cfg(k=1), init_seed=seed).double().eval()
        prompt = torch.randint(1, 64, (1, 6), generator=torch.Generator().manual_seed(seed))
        ref = generate_plain(m, prompt, 40).tokens
        dec = StaticGreedyDecoder(m, max_len=64, use_graph=False)
        assert dec.generate(prompt, 40) == ref
        assert dec.generate(prompt, 40) == ref           # reusable: state is reset between calls


def test_static_decoder_on_mtp_model_uses_main_head_only(tiny_cfg):
    m = MTPModel(tiny_cfg(k=4), init_seed=3).double().eval()
    prompt = torch.randint(1, 64, (1, 5), generator=torch.Generator().manual_seed(3))
    assert StaticGreedyDecoder(m, 64, use_graph=False).generate(prompt, 20) == generate_plain(m, prompt, 20).tokens
