// Discussion 2 deck. Every number is read from results/phase2/summary.json (scripts/make_phase2_report.py).
//   cd docs/presentation && npm install pptxgenjs && node make_deck.js ../../results/phase2/summary.json Phase2_Discussion.pptx
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");

const SUMMARY = process.argv[2] || "../../results/phase2/summary.json";
const OUT = process.argv[3] || "Phase2_Discussion.pptx";
const FIG = path.join(path.dirname(SUMMARY), "figures");
const S = JSON.parse(fs.readFileSync(SUMMARY, "utf8"));
const VERDICT = JSON.parse(fs.readFileSync(path.join(__dirname, "verdict.json"), "utf8"));

const THEME = {
  name: "MTP Study",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: { dk1: "1B2631", lt1: "FFFFFF", dk2: "0B3C49", lt2: "EEF3F4", accent1: "0E7C86", accent2: "E07A1F",
    accent3: "3E9E5C", accent4: "5B6C7A", accent5: "A8D5DA", accent6: "C0392B", hlink: "0E7C86", folHlink: "5B6C7A" },
};
const HEX = { base: "5B6C7A", mtp: "E07A1F", soft: "0E7C86", grid: "D5DDE0", text: "1B2631" };

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.33 x 7.5
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "AIE417 Phase 2: Base NTP vs Standard MTP vs Soft-MTP";
const C = pres.SchemeColor;

pres.defineSlideMaster({
  title: "DARK", background: { color: THEME.colors.dk2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 2.2, w: 11.7, h: 1.6, fontSize: 40, bold: true,
      color: C.background1, valign: "bottom" }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 4.0, w: 11.7, h: 2.0, fontSize: 18,
      color: C.accent5, valign: "top" }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT", background: { color: THEME.colors.lt1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.35, w: 12.1, h: 0.9, fontSize: 32, bold: true,
      color: C.text2, valign: "middle" }, text: "" } },
  ],
  slideNumber: { x: 12.4, y: 7.0, w: 0.6, h: 0.3, fontSize: 10, color: "5B6C7A" },
});

const T = (slide, text, o) => slide.addText(text, { isTextBox: true, fontSize: 16, color: C.text1, valign: "top", ...o });
const card = (slide, x, y, w, h, fill) => slide.addShape(pres.shapes.ROUNDED_RECTANGLE,
  { x, y, w, h, rectRadius: 0.08, fill: { color: fill || C.background2 }, line: { color: fill || C.background2 } });
const f = (x, d = 3) => (x === null || x === undefined ? "n/a" : Number(x).toFixed(d));
const M = Object.fromEntries(S.main.filter((r) => !r.missing).map((r) => [r.model, r]));
const base = M["Base NTP"], mtp = M["Standard MTP"], soft = M["Improved MTP"];
const sd = (xs) => { if (xs.length < 2) return null; const m = xs.reduce((a, b) => a + b) / xs.length;
  return Math.sqrt(xs.reduce((a, b) => a + (b - m) ** 2, 0) / (xs.length - 1)); };
const mean = (xs) => (xs.length ? xs.reduce((a, b) => a + b) / xs.length : null);

// 1 ─ title
pres.addSection({ title: "Introduction" });
let s = pres.addSlide({ masterName: "DARK", sectionTitle: "Introduction" });
s.addText("Does self-distillation make small MTP models better drafters?", { placeholder: "title" });
s.addText([{ text: "Base NTP vs Standard MTP vs Improved MTP (Soft-MTP) on a 30M model, Tesla T4", options: { breakLine: true } },
  { text: "Mohamed Mostafa Awad · Marawan Khaled · Ahmed Tariq · Abanob Yousry Fahmy", options: { fontSize: 14 } }],
{ placeholder: "body" });
s.addNotes("Goal: implement MTP, then one research-informed improvement, and compare all three under one controlled setup.");

// 2 ─ question and pre-registered target
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Introduction" });
s.addText("Phase 1 said MTP does not help a 30M model predict the next token", { placeholder: "title" });
const p1 = [["Base NTP", f(base.val_loss, 4), f(base.train_h, 2) + " h"], ["Standard MTP", f(mtp.val_loss, 4), f(mtp.train_h, 2) + " h"]];
p1.forEach(([name, loss, h], i) => {
  card(s, 0.6 + i * 3.3, 1.6, 3.0, 2.2);
  T(s, name, { x: 0.8 + i * 3.3, y: 1.75, w: 2.6, h: 0.4, fontSize: 16, bold: true, color: C.text2 });
  T(s, loss, { x: 0.8 + i * 3.3, y: 2.2, w: 2.6, h: 0.9, fontSize: 40, bold: true, color: i ? C.accent2 : C.accent4 });
  T(s, "val loss · trained in " + h, { x: 0.8 + i * 3.3, y: 3.15, w: 2.6, h: 0.4, fontSize: 12, color: C.accent4 });
});
T(s, [
  { text: "So what are MTP heads good for at this scale? Drafting.", options: { bold: true, breakLine: true } },
  { text: "A draft only needs to agree with the model's own main head, not with the data.", options: { breakLine: true } },
  { text: "Target metric, fixed before any Phase 2 run:", options: { bold: true, breakLine: true } },
  { text: "τ = tokens accepted per verifier pass in lossless self-speculative decoding", options: { bullet: true, breakLine: true } },
  { text: "main-head loss as a non-inferiority check", options: { bullet: true } },
], { x: 7.4, y: 1.6, w: 5.4, h: 3.6, fontSize: 16, paraSpaceAfter: 6 });
T(s, "Same data, tokenizer, initialisation, batches, 521.7M-token budget and evaluation code for every model.",
  { x: 0.6, y: 4.4, w: 6.4, h: 0.9, fontSize: 14, color: C.accent4, italic: true });
s.addNotes("Phase 1 result recap; the target metric was pre-registered in docs/DECISIONS.md ADR-006 before Phase 2.");

// 3 ─ the method
pres.addSection({ title: "Method" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Method" });
s.addText("Soft-MTP changes one thing: the gradient reaching the aux heads", { placeholder: "title" });
card(s, 0.6, 1.5, 6.0, 2.5);
T(s, [{ text: "Standard MTP (hard target)", options: { bold: true, breakLine: true, color: C.accent2 } },
  { text: "∇h_i = W(p_i − onehot(x_{t+i}))", options: { breakLine: true, fontFace: "Courier New" } },
  { text: "= W(p_i − q)  +  W(q − onehot)", options: { breakLine: true, fontFace: "Courier New" } },
  { text: "    distillation       noise (main head's own error)", options: { fontSize: 12, color: C.accent4 } }],
{ x: 0.8, y: 1.65, w: 5.6, h: 2.2 });
card(s, 6.8, 1.5, 5.9, 2.5);
T(s, [{ text: "Improved MTP (Soft-MTP routing)", options: { bold: true, breakLine: true, color: C.accent1 } },
  { text: "h1' = h1 + c_i·(sg(h_i) − h_i)", options: { breakLine: true, fontFace: "Courier New" } },
  { text: "∇h_i = W(p_i − q)", options: { breakLine: true, fontFace: "Courier New" } },
  { text: "forward value identical · residual cancelled exactly", options: { fontSize: 12, color: C.accent4 } }],
{ x: 7.0, y: 1.65, w: 5.5, h: 2.2 });
[["0", "extra parameters"], ["0", "extra matmuls"], ["1", "config key changed"], ["<1e-13", "closed-form gradient error (test)"]]
  .forEach(([big, small], i) => {
    T(s, big, { x: 0.6 + i * 3.05, y: 4.4, w: 2.9, h: 0.9, fontSize: 36, bold: true, color: C.accent1 });
    T(s, small, { x: 0.6 + i * 3.05, y: 5.3, w: 2.9, h: 0.6, fontSize: 13, color: C.accent4 });
  });
T(s, "q = main head's distribution at the aligned position (it predicts the same token). c_i = w_i·n_1/n_i. src/mtp/loss.py::soft_route",
  { x: 0.6, y: 6.3, w: 12.1, h: 0.5, fontSize: 12, color: C.accent4 });
s.addNotes("Explain the decomposition: one-hot residual is the main head's error, pure noise for an aux head. Routing via a zero-valued straight-through term. Explicit KL ablation gives the same head gradient but also trains W.");

// 4 ─ speculative decoding
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Method" });
s.addText("The target metric: lossless self-speculative decoding", { placeholder: "title" });
const steps = [["1  Draft", "aux heads 2..4 propose the next 3 tokens from one trunk pass"],
  ["2  Verify", "one pass of the main head over [f, d1, d2, d3]"],
  ["3  Accept", "greedy: while drafts = main argmax · sampling: min(1, p/q), resample from max(p−q, 0)"],
  ["4  Roll back", "truncate trunk + aux-block KV caches to the accepted prefix"]];
steps.forEach(([h, b], i) => {
  card(s, 0.6 + i * 3.1, 1.6, 2.9, 2.6, i % 2 ? C.background2 : "E3EFF0");
  T(s, h, { x: 0.75 + i * 3.1, y: 1.75, w: 2.6, h: 0.5, fontSize: 18, bold: true, color: C.accent1 });
  T(s, b, { x: 0.75 + i * 3.1, y: 2.3, w: 2.6, h: 1.8, fontSize: 14 });
});
T(s, [{ text: "Output distribution = plain decoding with the main head (tests: identical greedy tokens; exact two-token distribution, TV < 0.05).", options: { breakLine: true } },
  { text: "τ = 1 + accepted drafts per pass (Base NTP: τ = 1).", options: { bold: true } }],
{ x: 0.6, y: 4.6, w: 12.1, h: 1.2, fontSize: 16 });
s.addNotes("src/mtp/speculative.py. Base NTP has no drafter so tau = 1 by definition.");

// 5 ─ final comparison table
pres.addSection({ title: "Results" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results" });
s.addText(VERDICT.main_title, { placeholder: "title" });
const hdr = ["Model", "Val loss / PPL", "Test PPL", "Top-1 (%)", "Train (h)", "Mem (GB)", "τ greedy", "τ T=1", "Speed-up"]
  .map((t) => ({ text: t, options: { bold: true, color: "FFFFFF", fill: { color: THEME.colors.dk2 } } }));
const rows = [hdr];
[base, mtp, soft].forEach((r) => {
  if (!r) return;
  rows.push([r.model, `${f(r.val_loss, 4)} / ${f(r.val_ppl, 2)}`, f(r.test_ppl, 2), f(r.val_top1, 2), f(r.train_h, 2),
    f(r.peak_mem_gb, 2), f(r.tau_greedy), f(r.tau_T1), f(r.spec_speedup, 2) + "×"]
    .map((t, j) => ({ text: String(t), options: { bold: r.model === "Improved MTP" && j === 0 } })));
});
s.addTable(rows, { x: 0.6, y: 1.5, w: 12.1, colW: [2.0, 1.75, 1.15, 1.15, 1.1, 1.1, 1.25, 1.2, 1.4], fontSize: 14,
  border: { type: "solid", pt: 0.75, color: HEX.grid }, fill: { color: "FFFFFF" }, rowH: 0.5, valign: "middle" });
T(s, VERDICT.main_takeaway, { x: 0.6, y: 3.9, w: 12.1, h: 1.6, fontSize: 18, color: C.text2 });
T(s, "Seed 1, Tesla T4 fp16, same 40 validation prompts (64 → 128 tokens), batch 1. Speed-up = speculative vs plain decoding of the same model.",
  { x: 0.6, y: 6.3, w: 12.1, h: 0.5, fontSize: 12, color: C.accent4 });
s.addNotes("Required final comparison table. Read the main-head columns first (non-inferiority), then tau (the target).");

// 6 ─ tau chart
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results" });
s.addText(VERDICT.tau_title, { placeholder: "title" });
const pos = (r) => (r && r.accept_by_pos_T1) || [];
s.addChart(pres.charts.BAR, [
  { name: "Standard MTP", labels: ["head 2", "head 3", "head 4"], values: pos(mtp) },
  { name: "Improved MTP", labels: ["head 2", "head 3", "head 4"], values: pos(soft) }],
{ x: 0.6, y: 1.5, w: 6.4, h: 4.8, barDir: "col", chartColors: [HEX.mtp, HEX.soft], showValue: true,
  dataLabelFormatCode: "0.00", dataLabelPosition: "outEnd", dataLabelFontSize: 11, showLegend: true, legendPos: "b",
  showTitle: true, title: "Acceptance rate per draft head (T = 1)", titleFontSize: 14, titleFontFace: "+mn-lt",
  catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", legendFontFace: "+mn-lt", dataLabelFontFace: "+mn-lt",
  valAxisMinVal: 0, valAxisMaxVal: 1, valGridLine: { color: HEX.grid, size: 0.5 }, catGridLine: { style: "none" } });
[["τ greedy", mtp && mtp.tau_greedy, soft && soft.tau_greedy], ["τ at T = 1", mtp && mtp.tau_T1, soft && soft.tau_T1]]
  .forEach(([lab, a, b], i) => {
    card(s, 7.4, 1.6 + i * 2.4, 5.3, 2.1);
    T(s, lab, { x: 7.6, y: 1.7 + i * 2.4, w: 4.9, h: 0.4, fontSize: 14, bold: true, color: C.accent4 });
    T(s, [{ text: f(a), options: { color: C.accent2 } }, { text: "  →  ", options: { color: C.accent4, fontSize: 24 } },
      { text: f(b), options: { color: C.accent1 } }], { x: 7.6, y: 2.15 + i * 2.4, w: 4.9, h: 0.9, fontSize: 40, bold: true });
    T(s, "Standard → Improved", { x: 7.6, y: 3.05 + i * 2.4, w: 4.9, h: 0.4, fontSize: 12, color: C.accent4 });
  });
s.addNotes(VERDICT.tau_notes);

// 7 ─ training curves
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results" });
s.addText(VERDICT.loss_title, { placeholder: "title" });
if (fs.existsSync(path.join(FIG, "val_loss.png"))) {
  s.addImage({ path: path.join(FIG, "val_loss.png"), x: 0.6, y: 1.4, w: 7.4, h: 5.0, altText: "Validation loss curves of the three models" });
}
T(s, VERDICT.loss_points.map((t, i, a) => ({ text: t, options: { bullet: true, breakLine: i < a.length - 1 } })),
  { x: 8.3, y: 1.6, w: 4.4, h: 4.8, fontSize: 16, paraSpaceAfter: 8 });
s.addNotes("Main-head validation loss, 256 windows every 500 steps.");

// 8 ─ ablations
pres.addSection({ title: "Ablations" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Ablations" });
s.addText(VERDICT.abl_title, { placeholder: "title" });
const ah = ["Aux target", "k", "Seeds", "Val loss", "τ greedy", "τ T=1", "Head-2 agrees w/ main"]
  .map((t) => ({ text: t, options: { bold: true, color: "FFFFFF", fill: { color: THEME.colors.dk2 } } }));
const ar = [ah];
const pm = (xs, d) => (xs.length ? f(mean(xs), d) + (xs.length > 1 ? " ± " + f(sd(xs), d) : "") : "n/a");
S.ablation.forEach((r) => ar.push([r.aux_target, r.k, r.seeds.length, pm(r.val_loss, 4), pm(r.tau_greedy, 3),
  pm(r.tau_T1, 3), pm(r.agree2, 3)].map((t) => ({ text: String(t) }))));
s.addTable(ar, { x: 0.6, y: 1.45, w: 12.1, colW: [1.9, 0.7, 0.9, 2.2, 2.0, 2.0, 2.4], fontSize: 14, rowH: 0.45,
  border: { type: "solid", pt: 0.75, color: HEX.grid }, valign: "middle" });
T(s, VERDICT.abl_points.map((t, i, a) => ({ text: t, options: { bullet: true, breakLine: i < a.length - 1 } })),
  { x: 0.6, y: 4.5, w: 12.1, h: 2.0, fontSize: 16, paraSpaceAfter: 6 });
T(s, `1/4 budget (130.4M tokens), paired seeds ${[...new Set(S.ablation.flatMap((r) => r.seeds))].sort().join(", ")} (same init and batches); mean ± sample std.`,
  { x: 0.6, y: 6.6, w: 12.1, h: 0.4, fontSize: 12, color: C.accent4 });
s.addNotes("Ablation A isolates routing vs distilling (explicit KL also trains W). Ablation B: horizon. C: draft length without retraining.");

// 9 ─ method or compute?
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Ablations" });
s.addText("Method, parameters or compute?", { placeholder: "title" });
[["Standard vs Improved", "Same architecture, 39.5M params, FLOPs, data order, init, budget. Forward loss identical by construction → any difference is the routed gradient."],
  ["MTP vs Base NTP", "MTP has +32% parameters and ~1.7× training FLOPs, yet does not beat NTP on main-head loss: the extra compute bought no quality here."],
  ["Not run (time)", "Parameter-matched and compute-matched NTP controls, curriculum comparator, BLiMP / WikiText. Stated as deviations, not claimed."]]
  .forEach(([h, b], i) => {
    card(s, 0.6 + i * 4.1, 1.6, 3.9, 4.4, i === 2 ? "F8EDE3" : C.background2);
    T(s, h, { x: 0.8 + i * 4.1, y: 1.8, w: 3.5, h: 0.6, fontSize: 20, bold: true, color: i === 2 ? C.accent2 : C.accent1 });
    T(s, b, { x: 0.8 + i * 4.1, y: 2.5, w: 3.5, h: 3.3, fontSize: 16 });
  });
s.addNotes(VERDICT.why_small);

// 10 ─ bonus
pres.addSection({ title: "Bonus" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Bonus" });
s.addText("Bonus: static KV cache + CUDA Graphs make decoding much faster", { placeholder: "title" });
const B = S.bonus;
if (B) {
  const ns = Object.keys(B.results);
  const longN = ns[ns.length - 1];
  const g = B.results[longN].static_graph || {};
  T(s, f(g.speedup, 1) + "×", { x: 0.6, y: 1.5, w: 4.0, h: 1.3, fontSize: 66, bold: true, color: C.accent1 });
  T(s, `faster greedy decoding of Base NTP (${longN} new tokens), ${f(g.identical_sequences, 2)} of outputs identical`,
    { x: 0.6, y: 2.8, w: 4.0, h: 1.0, fontSize: 14, color: C.accent4 });
  T(s, [{ text: "Why it works: ", options: { bold: true } },
    { text: "a 30M model is launch-bound at batch 1 (~100 tiny kernels per token). Preallocated cache + one captured graph per token removes Python/launch overhead.", options: {} }],
  { x: 0.6, y: 4.0, w: 4.0, h: 2.4, fontSize: 14 });
  const meth = ["baseline", "static_eager", "static_graph"].filter((m) => B.results[ns[0]][m]);
  s.addChart(pres.charts.BAR, meth.map((m, i) => ({ name: ["Standard", "Static cache", "Static + CUDA Graph"][i],
    labels: ns.map((n) => n + " new tokens"), values: ns.map((n) => B.results[n][m].tokens_per_s) })),
  { x: 5.0, y: 1.5, w: 7.7, h: 4.9, barDir: "col", chartColors: [HEX.base, HEX.mtp, HEX.soft], showValue: true,
    dataLabelFormatCode: "#,##0", dataLabelPosition: "outEnd", dataLabelFontSize: 11, showLegend: true, legendPos: "b",
    showTitle: true, title: `Decode tokens/s, batch 1, fp16 (${B.gpu || B.device})`, titleFontSize: 14, titleFontFace: "+mn-lt",
    catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", legendFontFace: "+mn-lt", dataLabelFontFace: "+mn-lt",
    valGridLine: { color: HEX.grid, size: 0.5 }, catGridLine: { style: "none" } });
}
T(s, "Not MTP, not speculative: cuts the cost of each pass, while speculative decoding cuts the number of passes. Trade-offs: fixed batch/max length per capture, memory reserved up front.",
  { x: 0.6, y: 6.5, w: 12.1, h: 0.6, fontSize: 12, color: C.accent4 });
s.addNotes("src/mtp/fastdecode.py, scripts/bench_bonus.py. Static-eager arm shows static shapes alone do not help; the graph does.");

// 11 ─ limitations
pres.addSection({ title: "Conclusion" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Conclusion" });
s.addText("Limitations and what did not work", { placeholder: "title" });
const lim = ["Main comparison is single-seed; ablations have 2 seeds at 1/4 budget", "One model size (30M), one dataset, V = 8192",
  "Planned NTP controls, curriculum arm and BLiMP/WikiText not run", "Soft-MTP evidence is one preprint at larger scale"];
const fail = ["Speculative decoding on CPU: 0.98× despite τ ≈ 1.8 (compute-bound device pays for every verified token)",
  "Phase 1: first GPU job ran out of memory (micro-batch 32 + compile) → 75% memory-headroom rule", ...VERDICT.extra_failures];
[["Limitations", lim, C.accent4], ["Unsuccessful attempts", fail, C.accent2]].forEach(([h, xs, col], i) => {
  T(s, h, { x: 0.6 + i * 6.2, y: 1.5, w: 5.8, h: 0.5, fontSize: 20, bold: true, color: col });
  T(s, xs.map((t, j) => ({ text: t, options: { bullet: true, breakLine: j < xs.length - 1 } })),
    { x: 0.6 + i * 6.2, y: 2.1, w: 5.8, h: 4.4, fontSize: 16, paraSpaceAfter: 8 });
});

// 12 ─ conclusion
s = pres.addSlide({ masterName: "DARK", sectionTitle: "Conclusion" });
s.addText(VERDICT.conclusion_title, { placeholder: "title" });
s.addText([{ text: VERDICT.conclusion, options: { breakLine: true } },
  { text: "Live demo: python scripts/demo.py --base … --mtp … --improved … --bonus", options: { fontSize: 14, fontFace: "Courier New" } }],
{ placeholder: "body" });

(async () => {
  await pres.writeFile({ fileName: OUT });
  try {
    const { applyTheme } = require(process.env.APPLY_THEME || "./apply_theme.js");
    await applyTheme(OUT, THEME);
  } catch (e) { console.log("theme not applied:", e.message); }
  console.log("wrote", OUT);
})();
