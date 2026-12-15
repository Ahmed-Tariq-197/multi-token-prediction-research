"""Live demo for Discussion 2: the three models side by side on one prompt (CPU or GPU).

  python scripts/demo.py --base runs/base_ntp_s1 --mtp runs/mtp_k4_s1 --improved runs/soft_mtp_k4_s1 \
      --prompt "The water cycle describes" [--new-tokens 60] [--bonus]

For each model: the greedy continuation of the MAIN head (what each model "says"), then self-speculative decoding with
its own heads, printed with every token coloured by how it was produced:
  plain       = decided by the verifier (main head)        green = drafted by an aux head and accepted
plus tau (tokens per verifier pass), wall time, and a check that the speculative output equals plain greedy (lossless).
Finally the recorded comparison table (results/phase2/summary.md) is printed. --bonus additionally times standard
decoding against the static-cache CUDA-Graph decoder on the Base model (needs a CUDA GPU; on CPU the static path
runs without graphs).
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
from eval_phase2 import load_run  # noqa: E402

from mtp.fastdecode import StaticGreedyDecoder  # noqa: E402
from mtp.speculative import generate_plain, generate_speculative  # noqa: E402

GREEN, BOLD, DIM, END = "\033[92m", "\033[1m", "\033[2m", "\033[0m"


def coloured(tok, ids: list[int], steps: list[int]) -> str:
    out, i = [], 0
    for n in steps:
        for j in range(n):
            if i >= len(ids):
                break
            piece = tok.decode([ids[i]])
            out.append(piece if j == 0 else f"{GREEN}{piece}{END}")
            i += 1
    return "".join(out)


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if os.name == "nt":
        os.system("")                                    # enable ANSI colours in the Windows console
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--mtp", required=True)
    ap.add_argument("--improved", required=True)
    ap.add_argument("--tokenizer", default="data/fineweb_edu_8k/tokenizer.json")
    ap.add_argument("--prompt", default="The water cycle describes how water moves")
    ap.add_argument("--new-tokens", type=int, default=60)
    ap.add_argument("--summary", default="results/phase2/summary.md")
    ap.add_argument("--bonus", action="store_true")
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(a.tokenizer)
    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    ids = tok.encode(a.prompt).ids
    prompt = torch.tensor([ids], device=device)
    print(f"{BOLD}Prompt:{END} {a.prompt!r}  ({len(ids)} tokens, device={device})\n")
    models = {}
    for label, d in (("Base NTP", a.base), ("Standard MTP", a.mtp), ("Improved MTP (Soft-MTP)", a.improved)):
        cfg, model = load_run(d, device)
        models[label] = model
        plain = generate_plain(model, prompt, a.new_tokens)
        aux = cfg.loss.aux_target if model.k > 1 else "-"
        print(f"{BOLD}== {label}{END}  {DIM}(k={model.k}, aux target={aux}){END}")
        print(f"  main head : {tok.decode(plain.tokens)!r}")
        print(f"  plain     : {plain.seconds * 1000:.0f} ms for {a.new_tokens} tokens")
        if model.k > 1:
            spec = generate_speculative(model, prompt, a.new_tokens)
            print(f"  speculative ({GREEN}green{END} = accepted draft):")
            print("    " + coloured(tok, spec.tokens, spec.accepted_per_step))
            print(f"  tau = {spec.tau:.2f} tokens/pass | {spec.forwards} verifier passes instead of {a.new_tokens - 1}"
                  f" | {spec.seconds * 1000:.0f} ms | lossless: {spec.tokens == plain.tokens}")
        print()
    if a.bonus:
        base = models["Base NTP"]
        dec = StaticGreedyDecoder(base, len(ids) + a.new_tokens + 1, use_graph=(device == "cuda"))
        dec.generate(prompt, a.new_tokens)
        sync = torch.cuda.synchronize if device == "cuda" else (lambda: None)
        sync()
        t0 = time.perf_counter()
        ref = generate_plain(base, prompt, a.new_tokens).tokens
        sync()
        t1 = time.perf_counter()
        fast = dec.generate(prompt, a.new_tokens)
        sync()
        t2 = time.perf_counter()
        name = "static cache + CUDA Graph" if device == "cuda" else "static cache (no graph on CPU)"
        print(f"{BOLD}== Bonus on Base NTP:{END} standard {1000 * (t1 - t0):.1f} ms vs {name} {1000 * (t2 - t1):.1f} ms"
              f" -> x{(t1 - t0) / (t2 - t1):.2f}; identical output: {fast == ref}\n")
    if os.path.exists(a.summary):
        print(f"{BOLD}Recorded comparison (T4, {a.summary}):{END}")
        print(open(a.summary, encoding="utf-8").read())
    return 0


if __name__ == "__main__":
    sys.exit(main())
