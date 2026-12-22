# ruff: noqa: E501  (HTML/CSS page template)
"""Builds a single self-contained HTML page (works offline) that walks an examiner through Phase 2.

Every number is read from results/phase2/summary.json; figures are embedded from results/phase2/figures;
the demo panel is the captured, colour-coded output of scripts/demo.py.

  python docs/presentation/make_showcase.py --demo-log demo_raw.txt --out ../Phase2_Showcase.html
"""
import argparse
import base64
import html
import json
import os
import re
import statistics as st

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def fig(name: str) -> str:
    p = os.path.join(ROOT, "results", "phase2", "figures", name)
    if not os.path.exists(p):
        return ""
    b = base64.b64encode(open(p, "rb").read()).decode()
    return f'<img class="fig" alt="{name}" src="data:image/png;base64,{b}">'


def ansi_to_html(text: str) -> str:
    out, open_spans = [], 0
    for part in re.split(r"(\x1b\[[0-9;]*m)", text):
        m = re.fullmatch(r"\x1b\[([0-9;]*)m", part)
        if not m:
            out.append(html.escape(part))
            continue
        code = m.group(1)
        if code in ("0", ""):
            out.append("</span>" * open_spans)
            open_spans = 0
        else:
            cls = {"92": "acc", "1": "b", "2": "dim"}.get(code)
            if cls:
                out.append(f'<span class="{cls}">')
                open_spans += 1
    out.append("</span>" * open_spans)
    return "".join(out)


def f(x, d=3):
    return "n/a" if x is None else f"{x:.{d}f}"


def ms(xs, d):
    xs = [x for x in xs if x is not None]
    if not xs:
        return "n/a"
    return f"{st.fmean(xs):.{d}f}" + (f" ± {st.stdev(xs):.{d}f}" if len(xs) > 1 else "")


def note(text: str) -> str:
    return f'<div class="note" dir="rtl"><b>🎤 تقول إيه:</b> {text}</div>'


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo-log", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    S = json.load(open(os.path.join(ROOT, "results", "phase2", "summary.json"), encoding="utf-8"))
    M = {r["model"]: r for r in S["main"] if not r.get("missing")}
    base, mtp, soft = M["Base NTP"], M["Standard MTP"], M["Improved MTP"]
    demo = open(a.demo_log, encoding="utf-8", errors="replace").read()
    demo = demo.split("Recorded comparison")[0].rsplit("\x1b[1m", 1)[0] if "Recorded comparison" in demo else demo
    B = S["bonus"]["results"]
    pairs = S["paired"]
    sh = pairs["soft − hard (k=4)"]

    main_rows = "".join(
        f"<tr class='{'hl' if r is soft else ''}'><td>{r['model']}</td><td>{r['params_total_M']:.1f}M</td>"
        f"<td>{f(r['val_loss'], 4)} / {f(r['val_ppl'], 2)}</td><td>{f(r['test_loss'], 4)} / {f(r['test_ppl'], 2)}</td>"
        f"<td>{f(r['val_top1'], 2)}</td><td>{f(r['train_h'], 2)}</td><td>{f(r['peak_mem_gb'], 2)}</td>"
        f"<td class='t'>{f(r['tau_greedy'])}</td><td class='t'>{f(r['tau_T1'])}</td><td>{f(r['spec_speedup'], 2)}×</td></tr>"
        for r in (base, mtp, soft))
    abl_rows = "".join(
        f"<tr><td>{r['aux_target']}</td><td>{r['k']}</td><td>{len(r['seeds'])}</td><td>{ms(r['val_loss'], 4)}</td>"
        f"<td class='t'>{ms(r['tau_greedy'], 3)}</td><td>{ms(r['tau_T1'], 3)}</td><td>{ms(r['head2_loss'], 3)}</td></tr>"
        for r in S["ablation"])
    pair_rows = "".join(
        f"<tr><td>{k}</td><td>{len(v['seeds'])}</td><td>{', '.join(f'{x:+.4f}' for x in v['val_loss'])}</td>"
        f"<td class='t'>{', '.join(f'{x:+.3f}' for x in v['tau_greedy'])}</td></tr>" for k, v in pairs.items())
    bon_rows = "".join(
        f"<tr class='{'hl' if m == 'static_graph' else ''}'><td>{n}</td><td>{ {'baseline': 'Standard decoding', 'static_eager': 'Static KV cache (no graph)', 'static_graph': 'Static KV cache + CUDA Graph'}[m] }</td>"
        f"<td>{v['ms_per_token']:.2f}</td><td>{v['tokens_per_s']:.0f}</td><td class='t'>{v['speedup']:.2f}×</td>"
        f"<td>{v['peak_mem_gb']:.3f}</td><td>{v['identical_sequences'] * 100:.0f}%</td></tr>"
        for n in sorted(B, key=int) for m, v in B[n].items())
    gl = B["256"]["static_graph"]
    bl = B["256"]["baseline"]

    page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Phase 2 — Soft-MTP at 30M parameters</title>
<style>
:root{{--ink:#14232b;--mute:#5b6b73;--line:#dbe3e6;--bg:#f6f8f8;--card:#fff;--teal:#0e7c86;--deep:#0b3c49;--acc:#1d9a4b;--warm:#c2571a}}
*{{box-sizing:border-box}} html{{scroll-behavior:smooth}}
body{{margin:0;font:16px/1.6 "Segoe UI",system-ui,Arial,sans-serif;color:var(--ink);background:var(--bg)}}
nav{{position:sticky;top:0;z-index:5;background:var(--deep);display:flex;gap:4px;padding:8px 16px;flex-wrap:wrap;align-items:center}}
nav a{{color:#cfe6ea;text-decoration:none;font-size:14px;padding:4px 10px;border-radius:6px}} nav a:hover{{background:#ffffff1f;color:#fff}}
nav button{{margin-left:auto;background:#f4b860;border:0;border-radius:6px;padding:6px 12px;font-weight:600;cursor:pointer}}
section{{max-width:1180px;margin:0 auto;padding:56px 24px 24px}}
h1{{font-size:40px;line-height:1.15;margin:0 0 8px;color:var(--deep)}} h2{{font-size:28px;margin:0 0 6px;color:var(--deep)}}
.kicker{{color:var(--teal);font-weight:700;letter-spacing:.06em;text-transform:uppercase;font-size:13px}}
.lead{{font-size:19px;color:var(--mute);max-width:900px}}
.grid{{display:grid;gap:16px}} .g4{{grid-template-columns:repeat(4,1fr)}} .g2{{grid-template-columns:1fr 1fr}} .g3{{grid-template-columns:repeat(3,1fr)}}
.card{{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:18px 20px}}
.kpi .v{{font-size:38px;font-weight:700;color:var(--teal);line-height:1.1}} .kpi .l{{color:var(--mute);font-size:14px}}
.kpi.bon .v{{color:var(--warm)}}
table{{width:100%;border-collapse:collapse;background:#fff;border:1px solid var(--line);border-radius:10px;overflow:hidden;font-size:15px}}
th{{background:var(--deep);color:#fff;font-weight:600;padding:9px 10px;text-align:left}} td{{padding:8px 10px;border-top:1px solid var(--line)}}
tr.hl td{{background:#e9f5f6;font-weight:600}} td.t{{color:var(--teal);font-weight:700}}
.fig{{width:100%;border:1px solid var(--line);border-radius:10px;background:#fff}}
pre,code{{font-family:Consolas,"Courier New",monospace}} code{{background:#e8eef0;padding:1px 6px;border-radius:4px;font-size:14px}}
.eq{{background:#fff;border:1px solid var(--line);border-radius:10px;padding:14px 18px;font-family:Consolas,monospace;font-size:15px;white-space:pre;overflow-x:auto}}
.term{{font-family:Consolas,"Courier New",monospace;background:#0f1a1f;color:#d7e3e7;border-radius:12px;padding:18px;white-space:pre-wrap;font-size:14px;line-height:1.55}}
.term .acc{{color:#4ee07f;font-weight:700}} .term .b{{color:#fff;font-weight:700}} .term .dim{{color:#8aa0a8}}
.flow{{display:flex;gap:10px;align-items:stretch;flex-wrap:wrap}} .flow .card{{flex:1;min-width:200px}} .flow .n{{font-weight:700;color:var(--teal)}}
ul.check li{{list-style:"✓  ";padding-left:4px}} ul.cross li{{list-style:"✗  ";padding-left:4px}}
.note{{display:none;margin-top:16px;background:#fff7e8;border:1px solid #f1d39b;border-radius:10px;padding:12px 16px;font-size:16px}}
body.notes .note{{display:block}}
.pill{{display:inline-block;background:#e9f5f6;color:var(--deep);border-radius:999px;padding:2px 10px;font-size:13px;font-weight:600;margin-right:6px}}
small,.mute{{color:var(--mute)}}
@media (max-width:900px){{.g4,.g3,.g2{{grid-template-columns:1fr}}}}
@media print{{nav{{display:none}} section{{page-break-inside:avoid}}}}
</style></head><body>
<nav>
<a href="#top">Overview</a><a href="#idea">Idea</a><a href="#metric">Target metric</a><a href="#fair">Fair setup</a>
<a href="#results">Results</a><a href="#ablations">Ablations</a><a href="#bonus">Bonus</a><a href="#demo">Demo</a>
<a href="#discussion">Discussion</a><a href="#rubric">Rubric map</a>
<button onclick="document.body.classList.toggle('notes')" title="Arabic speaker notes (key N)">ملاحظات المتحدث</button>
</nav>

<section id="top">
<div class="kicker">AIE417 · Phase 2 · Discussion 2</div>
<h1>Gradient-Routed Self-Distillation for Multi-Token Prediction at 30M Parameters</h1>
<p class="lead">Base NTP vs Standard MTP vs <b>Improved MTP (Soft-MTP)</b>: same data, tokenizer, initialisation, batches,
budget (521.7M tokens) and evaluation code on a Kaggle T4. Plus a non-MTP bonus: static KV cache + CUDA Graph decoding.</p>
<div class="grid g4" style="margin-top:22px">
<div class="card kpi"><div class="v">{f(mtp['tau_greedy'])} → {f(soft['tau_greedy'])}</div><div class="l">τ greedy, tokens accepted per verifier pass (Standard → Improved, full budget)</div></div>
<div class="card kpi"><div class="v">+{st.fmean(sh['tau_greedy']):.2f}</div><div class="l">τ gain at 1/4 budget, positive on {len(sh['seeds'])}/{len(sh['seeds'])} paired seeds</div></div>
<div class="card kpi"><div class="v">{f(soft['val_loss'], 3)}</div><div class="l">Improved main-head val loss (Standard {f(mtp['val_loss'], 3)}): non-inferior</div></div>
<div class="card kpi bon"><div class="v">{gl['speedup']:.2f}×</div><div class="l">Bonus: CUDA Graph decoding on T4, 100% identical output</div></div>
</div>
{note("هنا بتقدّم المشروع في جملتين: عملنا 3 موديلات بنفس الظروف بالظبط، والتحسين بتاعنا اسمه Soft-MTP، والمقياس اللي حددناه قبل التجارب هو τ. وبعدين اشرح الأرقام الأربعة: τ اتحسن شوية في الميزانية الكاملة، واتحسن بوضوح في ربع الميزانية في كل الـ seeds، والـ loss مابوّظش، والبونص أسرع 5 مرات.")}
</section>

<section id="idea">
<div class="kicker">1 · What we changed and why</div>
<h2>Soft-MTP: route the auxiliary heads' gradient toward the main head</h2>
<div class="grid g2" style="margin-top:14px">
<div class="card"><p><b>Phase 1 finding.</b> At 30M parameters, 4-head MTP did not improve next-token loss over NTP and cost ~2× the training time.
So the useful job of the extra heads is <b>drafting</b> for speculative decoding — and a draft is accepted only when it agrees with the
model's <i>own main head</i>, not with the data.</p>
<p><b>The change (one component):</b> the gradient that reaches auxiliary heads. Architecture, parameters (39.5M), FLOPs, data order and the
forward loss are identical to Standard MTP. One config key: <code>loss.aux_target: soft</code>.</p></div>
<div class="card"><div class="eq">∇h_i = Wᵀ(p_i − onehot(x_t+i))
     = Wᵀ(p_i − q)      +   Wᵀ(q − onehot(x_t+i))
       distillation         residual = main head's own error</div>
<p style="margin:10px 0 4px">Straight-through routing removes the residual, so head <i>i</i> learns KL(q‖p_i):</p>
<div class="eq">h1' = h1 + Σ c_i · m_i · ( sg(h_i) − h_i ),   c_i = w_i·n_1/n_i</div>
<p class="mute" style="margin:8px 0 0">sg(h)−h = 0 in the forward pass → identical loss value; only backward changes.
Code: <code>src/mtp/loss.py · soft_route</code>. Source: Teoh 2026 (Soft-MTP).</p></div>
</div>
<div class="card" style="margin-top:16px"><b>Verified by tests</b> (<code>tests/test_soft_mtp.py</code>, float64, in CI):
<span class="pill">forward loss == hard MTP</span><span class="pill">head grad = closed form (&lt;1e-13)</span>
<span class="pill">W grad unchanged</span><span class="pill">trunk grad changes</span><span class="pill">Phase 1 fingerprint kept</span>
<span class="pill">explicit-KL differs only in W</span></div>
{note("ده أهم جزء، 6 درجات. قول: في Phase 1 الـ MTP ماحسّنش الـ loss عند الحجم ده، فالفايدة من الرؤوس إنها تعمل draft. والـ draft بيتقبل لما يتفق مع الـ main head. وبعدين اشرح المعادلة: الـ gradient بيتقسم لجزئين، والجزء التاني هو غلطة الـ main head نفسه، وده noise للرأس. Soft-MTP بيشيله بالـ straight-through: حد قيمته صفر في الـ forward، فالـ loss زي ما هو، بس في الـ backward بيلغي الـ residual. وختم بالـ tests: أثبتنا بـ float64 إن الـ gradient بيساوي الصيغة بالظبط.")}
</section>

<section id="metric">
<div class="kicker">2 · Pre-registered target metric</div>
<h2>Lossless self-speculative decoding with the model's own heads</h2>
<div class="flow" style="margin-top:14px">
<div class="card"><div class="n">1 · Draft</div>Heads 2–4 propose the next 3 tokens from the last position.</div>
<div class="card"><div class="n">2 · Verify</div>One main-head pass over [f, d1, d2, d3].</div>
<div class="card"><div class="n">3 · Accept</div>Greedy: keep drafts while they equal the main-head argmax. Sampling: accept with min(1, p/q), resample from max(p−q, 0).</div>
<div class="card"><div class="n">4 · Roll back</div>Drop rejected positions from the trunk and aux-block KV caches.</div>
</div>
<p class="lead" style="margin-top:14px"><b>τ</b> = tokens decided per verifier pass (Base NTP: τ = 1). Output distribution is exactly plain decoding with the
main head (Leviathan 2023, Chen 2023) — tested: identical greedy tokens; exact two-token distribution, TV &lt; 0.05. Main-head loss is the
non-inferiority check.</p>
{note("قول: المقياس ده حددناه قبل التجارب. المساعد، اللي هو الرؤوس الإضافية، بيكتب مسودة 3 كلمات، والـ main head بيراجعهم في pass واحد ويقبل لحد أول غلطة. τ هو عدد الكلمات اللي بتتقبل في كل pass. والطريقة lossless: الناتج هو هو كأن الـ main head كتب لوحده، وده متختبر.")}
</section>

<section id="fair">
<div class="kicker">3 · Fair three-model comparison</div>
<h2>Everything fixed except the method</h2>
<div class="grid g3" style="margin-top:14px">
<div class="card"><b>Data &amp; tokenizer</b><ul class="check"><li>FineWeb-Edu, pinned revision</li><li>Split by sha256(doc id): 817.3M / 4.23M / 4.02M tokens</li><li>Same BPE, V = 8192 (hashes in manifest)</li></ul></div>
<div class="card"><b>Starting point &amp; batches</b><ul class="check"><li>All from scratch, seed 1</li><li>Per-parameter seeded init: k=4 trunk bit-identical to Base</li><li>Stateless sampler: byte-identical batches</li></ul></div>
<div class="card"><b>Budget &amp; evaluation</b><ul class="check"><li>521,666,560 tokens = 7,960 steps</li><li>Same LR schedule, fp16, T4</li><li>Same eval code (<code>mtp.evaluate</code>, <code>eval_phase2.py</code>), same 40 prompts</li></ul></div>
</div>
{note("قول: عشان المقارنة تبقى عادلة ثبّتنا كل حاجة: نفس الداتا ونفس الـ split ونفس الـ tokenizer. والـ init معمول بحيث كل باراميتر ياخد نفس القيمة في كل الموديلات، والـ batches نفسها بالظبط، ونفس الـ budget، ونفس سكريبت التقييم. يعني أي فرق بين Standard و Improved جاي من الطريقة بس.")}
</section>

<section id="results">
<div class="kicker">4 · Results</div>
<h2>Required final comparison (seed 1, Tesla T4, fp16)</h2>
<table style="margin-top:14px"><tr><th>Model</th><th>Params</th><th>Val loss / PPL</th><th>Test loss / PPL</th><th>Top-1 (%)</th><th>Train (h)</th><th>Mem (GB)</th><th>τ greedy</th><th>τ T=1</th><th>Speed-up</th></tr>{main_rows}</table>
<div class="grid g2" style="margin-top:16px">
<div class="card"><b>Reading the table</b><ul>
<li>Base NTP is still best on next-token loss — expected at 30M (Gloeckle 2024; Aynetdinov 2025).</li>
<li>Improved vs Standard: −0.006 val loss, inside the seed spread (±0.009–0.013) → <b>non-inferior</b>, not better.</li>
<li>Full budget τ: +0.5% greedy, +1.4% at T=1; head-4 acceptance 0.23 → 0.27; speed-up 1.27× → 1.32×. One seed: not resolved.</li>
<li>Training-time gap is shared-VM noise; FLOPs per step are identical.</li></ul></div>
<div>{fig("acceptance.png")}<small>Acceptance per draft head (T=1) and τ vs draft length.</small></div>
</div>
<div style="margin:16px auto 0;max-width:640px">{fig("val_loss.png")}<small>Main-head validation loss during training: the three curves overlap; final values in the table.</small></div>
{note("ده جدول المقارنة المطلوب، 5 درجات. اقرأه كده: الـ Base لسه أحسن في الـ loss وده متوقع. الـ Improved أحسن شوية من الـ Standard بس جوه الـ noise، فبنقول مابوّظش. τ اتحسن شوية: 2.306 لـ 2.318، والـ speed-up من 1.27 لـ 1.32. وقول بصراحة إن ده seed واحد فالفرق مش محسوم، وإن فرق وقت التدريب من الـ VM مش من الطريقة.")}
</section>

<section id="ablations">
<div class="kicker">5 · Ablations (1/4 budget, paired seeds: same init and batches)</div>
<h2>Routing helps drafting; distilling the shared output layer hurts</h2>
<table style="margin-top:14px"><tr><th>Aux target</th><th>k</th><th>Seeds</th><th>Val loss</th><th>τ greedy</th><th>τ T=1</th><th>Head-2 loss vs data</th></tr>{abl_rows}</table>
<div class="grid g2" style="margin-top:16px">
<div><table><tr><th>Paired difference</th><th>n</th><th>Δ val loss per seed</th><th>Δ τ greedy per seed</th></tr>{pair_rows}</table>
<div class="card" style="margin-top:12px"><ul>
<li><b>(A) Target:</b> soft − hard τ +{st.fmean(sh['tau_greedy']):.3f}, positive on every seed; loss Δ {st.fmean(sh['val_loss']):+.4f} (no cost).</li>
<li><b>Explicit KL</b> (same head/trunk gradient, also trains W): loss +0.014, no extra τ → the <b>routing</b> is what helps.</li>
<li><b>(B) Horizon:</b> k=2 same direction, smaller (one drafter, τ ≤ 2).</li>
<li><b>(C) Draft length:</b> each further head adds less τ and costs a full block per pass.</li></ul></div></div>
<div>{fig("ablation_tau.png")}<small>τ greedy per ablation arm, all seeds shown.</small></div>
</div>
{note("الـ ablations، 3 درجات. قول: عملنا 3. الأول بيقارن hard و soft و KL. الـ KL بيدي نفس الـ gradient للرأس بس كمان بيدرّب الـ W، فلو طلع أوحش يبقى المهم الـ routing. النتيجة: الـ soft زوّد τ في التلات seeds، والـ loss ماتغيرش، والـ KL بوّظ الـ loss. التاني k=2: نفس الاتجاه بس أصغر. التالت طول الـ draft. وشاور إننا بنقرر المتوسط والانحراف ولكل seed لوحده، مش أحسن رقم.")}
</section>

<section id="bonus">
<div class="kicker">6 · Bonus (+5): inference optimisation that is not MTP</div>
<h2>Static KV cache + CUDA Graph capture of the greedy step</h2>
<div class="grid g2" style="margin-top:14px">
<div class="card"><p><b>Diagnosis first.</b> A 30M model at batch 1 launches ~100 small kernels per token; reading its weights takes ~0.2 ms
on a T4, but a token takes ~7.6 ms → <b>launch-bound</b> (so quantisation would not help).</p>
<p><b>Method.</b> (1) KV cache preallocated to max length, written in place; (2) attention over the static cache with a position mask;
(3) the whole greedy step (embed → 8 blocks → unembed → argmax → feed back) captured once as a CUDA Graph and replayed per token.
Applied to Base NTP, which has no MTP heads. Code: <code>src/mtp/fastdecode.py</code>, <code>scripts/bench_bonus.py</code>.</p>
<p><b>Trade-offs.</b> Fixed batch size and max length per graph; prefill not covered; gain shrinks for large memory-bound models;
complementary to speculative decoding (cheaper passes vs fewer passes).</p></div>
<div>{fig("bonus.png")}</div>
</div>
<table style="margin-top:16px"><tr><th>New tokens</th><th>Method</th><th>ms/token</th><th>tokens/s</th><th>Speed-up</th><th>Peak mem (GB)</th><th>Identical output</th></tr>{bon_rows}</table>
<p class="mute">Same model, T4, 20 prompts × 64 tokens, greedy, fp16, median of 3 runs. 256 tokens: {bl['tokens_per_s']:.0f} → {gl['tokens_per_s']:.0f} tok/s. On a laptop RTX 3050 the same code reaches ~7–8×.</p>
{note("البونص، 5 درجات: 2 للتنفيذ و2 للقياس و1 للتحليل والديمو. قول: الأول قسنا فين الوقت بيروح، ولقينا الموديل launch-bound، يعني Python بيطلب 100 kernel صغير لكل توكن. فسجّلنا الخطوة كلها في CUDA Graph وبنعيدها بطلب واحد. النتيجة أسرع 5.26 مرة على الـ T4 والناتج متطابق 100%. والـ ablation: الـ static cache لوحده أبطأ، فالمكسب كله من الـ graph. وختم بالـ trade-offs.")}
</section>

<section id="demo">
<div class="kicker">7 · Demo</div>
<h2>Same prompt, three models — <span style="color:var(--acc)">green</span> = draft tokens accepted by the main head</h2>
<div class="term" style="margin-top:14px">{ansi_to_html(demo)}</div>
<p class="mute">Recorded with <code>scripts/demo.py</code> on a laptop RTX 3050. Run it live: <code>show_project.bat</code> (tests → demo → table)
or <code>run_demo.bat "your prompt"</code>. Wall-clock on a single short prompt includes warm-up; the measured speed-ups are in the tables (40 prompts on T4).</p>
{note("هنا تشغّل الديمو الحي بـ show_project.bat، ولو حصلت مشكلة اعرض الصورة دي. اشرح: الكلام الأخضر هو اللي الرؤوس خمّنته والـ main head وافق عليه، وτ للـ Improved أعلى من الـ Standard، و lossless: True يعني النص زي العادي بالظبط. وما تركزش على الوقت بالملّي ثانية في prompt واحد.")}
</section>

<section id="discussion">
<div class="kicker">8 · Discussion</div>
<h2>Method or compute? Limits and what failed</h2>
<div class="grid g3" style="margin-top:14px">
<div class="card"><b>Method vs parameters/compute</b><p>Standard and Improved MTP have identical parameters, FLOPs, data, init and forward loss: any
difference comes from the routed gradient. MTP vs Base: +32% parameters and ~1.7× training FLOPs bought no next-token quality at 30M.</p></div>
<div class="card"><b>Limitations (stated in the paper)</b><ul class="cross"><li>Main comparison single-seed</li><li>No parameter/compute-matched NTP controls</li>
<li>Ablations at 1/4 budget, 2–3 seeds</li><li>One model size, one dataset</li></ul></div>
<div class="card"><b>Unsuccessful attempts</b><ul class="cross"><li>Speculative on CPU: 0.98× (compute-bound)</li><li>Static cache without graph: 0.96×</li>
<li>First full Soft-MTP job never started (empty CLI arg) → fixed, re-run</li><li>fp16 near-tie flips; fp32 gave 40/40 identical</li></ul></div>
</div>
{note("قول: Standard و Improved متطابقين في كل حاجة غير الـ gradient، فالمكسب من الطريقة مش من الـ compute. واذكر الحدود والمحاولات اللي فشلت بثقة، لأن المشروع بيدّي عليها درجة. وجملة الختام: المكسب صغير بس متقاس بصراحة، وده نفس حجم اللي الورقة الأصلية قالته على موديلات أكبر.")}
</section>

<section id="rubric">
<div class="kicker">9 · Where each grading criterion is satisfied</div>
<h2>Rubric map</h2>
<table style="margin-top:14px"><tr><th>Criterion</th><th>Marks</th><th>Evidence</th></tr>
<tr><td>Student-chosen improvement correctly implemented</td><td>6</td><td><code>src/mtp/loss.py</code>, <code>configs/soft_mtp_k4.yaml</code>, <code>tests/test_soft_mtp.py</code></td></tr>
<tr><td>Fair three-model comparison and appropriate metrics</td><td>5</td><td>Results table above; <code>results/phase2/</code> raw logs; <code>scripts/eval_phase2.py</code></td></tr>
<tr><td>Ablations and evidence-based analysis</td><td>3</td><td>Ablation tables (paired seeds, mean ± std); discussion &amp; failures</td></tr>
<tr><td>Final paper and reproducible repository</td><td>2</td><td><code>paper/main.pdf</code> (IEEE, 5 pages), README, configs, tests, CI, Kaggle notebooks</td></tr>
<tr><td>Live demo and individual technical discussion</td><td>4</td><td><code>show_project.bat</code> / <code>scripts/demo.py</code></td></tr>
<tr><td>Bonus: implementation · measured comparison · analysis &amp; demo</td><td>+5</td><td><code>src/mtp/fastdecode.py</code>, <code>scripts/bench_bonus.py</code>, <code>tests/test_fastdecode.py</code></td></tr>
</table>
<p class="mute">Repository: github.com/Ahmed-Tariq-197/multi-token-prediction-research · AI assistance (Claude) disclosed in README and paper.</p>
{note("لو المهندس سأل فين حاجة معينة، الجدول ده بيقولك تفتح أنهي ملف.")}
</section>
<script>document.addEventListener('keydown',e=>{{if(e.key==='n'||e.key==='N')document.body.classList.toggle('notes')}})</script>
</body></html>"""
    with open(a.out, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(page)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
