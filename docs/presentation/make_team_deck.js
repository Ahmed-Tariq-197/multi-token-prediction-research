// Discussion 2 deck split across the four presenters (same numbers as make_deck.js, read from results/phase2/summary.json).
//   cd docs/presentation && npm install pptxgenjs && node make_team_deck.js ../../results/phase2/summary.json Phase2_Team_Discussion.pptx
//   Optional: NAMES="name1|name2|name3|name4" puts each presenter's name on their slides.
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");

const SUMMARY = process.argv[2] || "../../results/phase2/summary.json";
const OUT = process.argv[3] || "Phase2_Team_Discussion.pptx";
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

// ── presenters ──────────────────────────────────────────────────────────────────────────────────────────
const NAMES = (process.env.NAMES || "").split("|").map((x) => x.trim());
const SP = [
  { topic: "Opening, live demo, paper and repository", rubric: "Live demo (4) · Paper & repository (2)", menu: "6, then 5 at the end", color: "0E7C86" },
  { topic: "The improvement: Soft-MTP", rubric: "Improvement correctly implemented (6)", menu: "1", color: "7A3FA0" },
  { topic: "Fair comparison and the target metric", rubric: "Fair comparison & appropriate metrics (5)", menu: "2, 3", color: "B5651D" },
  { topic: "Ablations and the bonus", rubric: "Ablations & analysis (3) · Bonus (+5)", menu: "4, 7", color: "2F6DB5" },
].map((p, i) => ({ ...p, n: i + 1, who: NAMES[i] ? `Speaker ${i + 1} · ${NAMES[i]}` : `Speaker ${i + 1}` }));

const chip = (slide, k, menu) => {
  const p = SP[k - 1];
  const label = menu ? `${p.who}  ·  menu ${menu}` : p.who;
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 0.6, y: 7.04, w: 2.9, h: 0.32, rectRadius: 0.16,
    fill: { color: p.color }, line: { color: p.color }, objectName: "presenter chip" });
  T(slide, label, { x: 0.6, y: 7.04, w: 2.9, h: 0.32, fontSize: 11, bold: true,
    color: "FFFFFF", align: "center", valign: "middle", margin: 0 });
};
const divider = (k, title, section) => {
  const p = SP[k - 1];
  pres.addSection({ title: section });
  const d = pres.addSlide({ masterName: "DARK", sectionTitle: section });
  d.addShape(pres.shapes.OVAL, { x: 0.8, y: 0.9, w: 1.2, h: 1.2, fill: { color: p.color }, line: { color: "FFFFFF", width: 2 },
    objectName: "part number" });
  T(d, String(k), { x: 0.8, y: 0.9, w: 1.2, h: 1.2, fontSize: 44, bold: true, color: "FFFFFF", align: "center", valign: "middle", margin: 0 });
  d.addText(title, { placeholder: "title" });
  d.addText([{ text: p.who, options: { bold: true, breakLine: true } },
    { text: `Rubric: ${p.rubric}`, options: { breakLine: true } },
    { text: `show_menu.bat: ${p.menu}` }], { placeholder: "body" });
  return d;
};

// 1 ─ title
pres.addSection({ title: "Part 1 · Speaker 1" });
let s = pres.addSlide({ masterName: "DARK", sectionTitle: "Part 1 · Speaker 1" });
s.addText("Does self-distillation make small MTP models better drafters?", { placeholder: "title" });
s.addText([{ text: "Base NTP vs Standard MTP vs Improved MTP (Soft-MTP) on a 30M model, Tesla T4", options: { breakLine: true } },
  { text: "Mohamed Mostafa Awad · Marawan Khaled · Ahmed Tariq · Abanob Yousry Fahmy", options: { fontSize: 14 } }],
{ placeholder: "body" });
s.addNotes("Speaker 1. One-minute opening: a small language model predicts the next word; we compare a normal model, an MTP model with 4 heads and our improved MTP model. Phase 1 showed MTP does not make a small model smarter, so we use the extra heads to write faster. Our improvement teaches those heads to imitate the main head, so their guesses get accepted more often.");

// 2 ─ who presents what
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Part 1 · Speaker 1" });
s.addText("Four parts, one per presenter", { placeholder: "title" });
SP.forEach((p, i) => {
  const x = 0.6 + i * 3.1;
  card(s, x, 1.5, 2.9, 4.1);
  s.addShape(pres.shapes.OVAL, { x: x + 0.2, y: 1.7, w: 0.7, h: 0.7, fill: { color: p.color }, line: { color: p.color }, objectName: "part number" });
  T(s, String(p.n), { x: x + 0.2, y: 1.7, w: 0.7, h: 0.7, fontSize: 24, bold: true, color: "FFFFFF", align: "center", valign: "middle", margin: 0 });
  T(s, p.who, { x: x + 1.0, y: 1.75, w: 1.8, h: 0.6, fontSize: 14, bold: true, color: C.text2, valign: "middle" });
  T(s, p.topic, { x: x + 0.2, y: 2.6, w: 2.5, h: 1.0, fontSize: 18, bold: true, color: p.color });
  T(s, p.rubric, { x: x + 0.2, y: 3.65, w: 2.5, h: 1.0, fontSize: 14, color: C.text1 });
  T(s, `Menu: ${p.menu}`, { x: x + 0.2, y: 4.8, w: 2.5, h: 0.5, fontSize: 14, bold: true, color: C.accent4 });
});
T(s, "Order: 1 opening + live demo → 2 Soft-MTP → 3 fairness, metric, results → 4 ablations, bonus → 1 paper, repository, conclusion",
  { x: 0.6, y: 5.9, w: 12.1, h: 0.6, fontSize: 15, color: C.text2, italic: true });
s.addNotes("Speaker 1. Each of us presents one part of the rubric and runs the matching number in show_menu.bat; all four of us can answer questions on every part.");

// 3 ─ question and pre-registered target
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Part 1 · Speaker 1" });
s.addText("Phase 1 said MTP does not help a 30M model predict the next token", { placeholder: "title" });
chip(s, 1);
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
s.addNotes("Speaker 1. Analogy: a manager writes a letter word by word; an assistant drafts the next 3 words; the manager checks them in one go and keeps the correct ones up to the first mistake. The manager decides, so the letter is exactly the same. Manager = main head, assistant = extra heads. tau = words per check.");

// 4 ─ live demo
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Part 1 · Speaker 1" });
s.addText("Live demo: three models, one prompt", { placeholder: "title" });
chip(s, 1, "6");
T(s, [{ text: "Prompt: ", options: { bold: true } }, { text: "“The water cycle describes how water moves” · 60 new tokens · greedy" }],
  { x: 0.6, y: 1.4, w: 12.1, h: 0.5, fontSize: 16 });
const demoRows = [["Base NTP", "1.00", "59 of 59", "no drafter: one token per pass", HEX.base],
  ["Standard MTP", "1.58", "38 of 59", "lossless: True", HEX.mtp],
  ["Improved MTP", "1.67", "36 of 59", "lossless: True", HEX.soft]];
demoRows.forEach(([m, tau, passes, note, col], i) => {
  const y = 2.05 + i * 1.3;
  card(s, 0.6, y, 7.6, 1.1);
  T(s, m, { x: 0.8, y: y + 0.1, w: 2.4, h: 0.9, fontSize: 18, bold: true, color: col, valign: "middle" });
  T(s, [{ text: tau, options: { fontSize: 30, bold: true, color: col, breakLine: true } }, { text: "τ (tokens per pass)", options: { fontSize: 11, color: C.accent4 } }],
    { x: 3.2, y: y + 0.05, w: 1.9, h: 1.0, valign: "middle" });
  T(s, [{ text: passes, options: { fontSize: 18, bold: true, breakLine: true } }, { text: note, options: { fontSize: 11, color: C.accent4 } }],
    { x: 5.2, y: y + 0.05, w: 2.9, h: 1.0, valign: "middle" });
});
card(s, 8.6, 2.05, 4.1, 3.7, "E3EFF0");
T(s, "How to read the screen", { x: 8.8, y: 2.2, w: 3.7, h: 0.5, fontSize: 16, bold: true, color: C.accent1 });
T(s, [{ text: "Green words: drafted by an extra head and accepted by the main head", options: { bullet: true, breakLine: true } },
  { text: "verifier passes: how many times the main head had to run", options: { bullet: true, breakLine: true } },
  { text: "lossless: True: same text as plain decoding", options: { bullet: true, breakLine: true } },
  { text: "Last line: the bonus decoder on Base NTP, identical output", options: { bullet: true } }],
{ x: 8.8, y: 2.7, w: 3.7, h: 3.0, fontSize: 14, paraSpaceAfter: 6 });
T(s, "Recorded run on our laptop GPU (docs/presentation/demo_output.txt). The live numbers can differ slightly; the official numbers are averages over 40 prompts on the T4.",
  { x: 0.6, y: 6.1, w: 12.1, h: 0.6, fontSize: 12, color: C.accent4 });
s.addNotes("Speaker 1. Menu 6. Point at the green words: free tokens. Standard needs 38 checks instead of 59, Improved only 36: the effect of our improvement. lossless: True = exactly the same text. Do not discuss single-sentence milliseconds (warm-up). Custom prompt: in the second terminal, .\\run_demo.bat \"your prompt\". Hand over: \"Speaker 2 will explain what we changed to get more green words.\"");

// ── Part 2 ──
divider(2, "Part 2 · The improvement: Soft-MTP", "Part 2 · Speaker 2");
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Part 2 · Speaker 2" });
s.addText("Soft-MTP changes one thing: the gradient reaching the aux heads", { placeholder: "title" });
chip(s, 2, "1");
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
s.addNotes("Speaker 2. The aux head is judged by whether the main head accepts its guess, not by the true word, so we train it to imitate the main head's distribution q. Gradient split: the one-hot residual is the main head's own error, noise for the aux head; Soft-MTP cancels it. Straight-through: sg(h_i) − h_i is exactly 0 in the forward pass (same loss value), but its backward cancels the residual. c_i rescales because each loss is a mean over its own valid positions. Idea from the Soft-MTP paper (Teoh 2026); we wrote the code.");

s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Part 2 · Speaker 2" });
s.addText("How we know it is implemented correctly", { placeholder: "title" });
chip(s, 2, "1");
const checks = [["Same loss value", "Forward loss equals Standard MTP exactly (==), float64"],
  ["Right gradient", "Aux-head gradient matches the closed form w_i/n_i·(p_i − q)W, error < 1e-13; zero on masked positions"],
  ["Nothing else moves", "Main-head and shared-W gradients unchanged"],
  ["It really changes learning", "Trunk gradient changes; training runs end to end"]];
checks.forEach(([h, b], i) => {
  const x = 0.6 + (i % 2) * 6.15, y = 1.5 + Math.floor(i / 2) * 1.75;
  card(s, x, y, 5.95, 1.55);
  T(s, "✓", { x: x + 0.15, y: y + 0.2, w: 0.6, h: 0.6, fontSize: 28, bold: true, color: C.accent3, margin: 0 });
  T(s, h, { x: x + 0.8, y: y + 0.12, w: 5.0, h: 0.45, fontSize: 18, bold: true, color: C.text2 });
  T(s, b, { x: x + 0.8, y: y + 0.6, w: 5.0, h: 0.85, fontSize: 14 });
});
card(s, 0.6, 5.1, 12.1, 1.2, "1B2631");
T(s, [{ text: "configs/mtp_k4.yaml → configs/soft_mtp_k4.yaml: the only difference", options: { color: "A8D5DA", fontSize: 13, breakLine: true } },
  { text: "+  aux_target: soft", options: { color: "4EE07F", bold: true, fontFace: "Courier New", fontSize: 18 } }],
{ x: 0.8, y: 5.2, w: 11.7, h: 1.0, valign: "middle" });
T(s, "tests/test_soft_mtp.py · menu 1 shows the config diff and runs these tests", { x: 0.6, y: 6.5, w: 12.1, h: 0.4, fontSize: 12, color: C.accent4 });
s.addNotes("Speaker 2. Menu 1: the config diff (one line) and the Soft-MTP tests, all PASSED. Likely question: difference from explicit KL? Same aux-head gradient, but KL also trains the shared W toward q; it is an ablation and it was worse (Speaker 4). Hand over: \"To know the difference comes only from this change, the comparison must be fair.\"");

// ── Part 3 ──
divider(3, "Part 3 · Fair comparison and the target metric", "Part 3 · Speaker 3");
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Part 3 · Speaker 3" });
s.addText("Fair by construction: only the training signal differs", { placeholder: "title" });
chip(s, 3, "2");
const fair = [["Same data and batches", "FineWeb-Edu, BPE 8192; stateless sampler: batch = f(seed, step)", "src/mtp/data.py:28"],
  ["Same initialisation", "Each parameter seeded by (seed, name): the k=4 trunk equals the Base trunk", "src/mtp/model.py:132"],
  ["Same budget", "521.7M tokens = 7,960 steps, same LR schedule", "configs/*.yaml"],
  ["Same evaluation", "Same code, same 40 prompts, same Tesla T4, fp16", "scripts/eval_phase2.py"]];
fair.forEach(([h, b, src], i) => {
  const x = 0.6 + i * 3.1;
  card(s, x, 1.5, 2.9, 3.0);
  T(s, h, { x: x + 0.15, y: 1.65, w: 2.6, h: 0.7, fontSize: 17, bold: true, color: SP[2].color });
  T(s, b, { x: x + 0.15, y: 2.35, w: 2.6, h: 1.6, fontSize: 14 });
  T(s, src, { x: x + 0.15, y: 3.95, w: 2.6, h: 0.4, fontSize: 11, color: C.accent4, fontFace: "Courier New" });
});
[["Standard vs Improved", "Same architecture, 39.5M params, FLOPs and forward loss → any difference is the routed gradient."],
  ["MTP vs Base NTP", "+32% parameters and ~1.7× training FLOPs, yet no better main-head loss at 30M."]]
  .forEach(([h, b], i) => {
    T(s, [{ text: h + ": ", options: { bold: true, color: C.text2 } }, { text: b }], { x: 0.6 + i * 6.15, y: 4.8, w: 5.95, h: 1.3, fontSize: 15 });
  });
s.addNotes("Speaker 3. Menu 2 opens model.py:132 and data.py:28 and prints the results table. Like comparing three cars: same driver, same road, same fuel; only the thing under test differs.");

s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Part 3 · Speaker 3" });
s.addText("The target metric: lossless self-speculative decoding", { placeholder: "title" });
chip(s, 3, "3");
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
T(s, "src/mtp/speculative.py · tests/test_speculative.py · menu 3", { x: 0.6, y: 6.3, w: 12.1, h: 0.4, fontSize: 12, color: C.accent4 });
s.addNotes("Speaker 3. Menu 3 runs the speculative-decoding tests. Sampling accept rule from Leviathan 2023 / Chen 2023 keeps the exact output distribution. Why speed-up (1.3x) is below tau (2.3): each pass also runs 3 aux blocks and verifies 4 tokens; on CPU it was 0.98x (a failed attempt, reported).");

s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Part 3 · Speaker 3" });
s.addText(VERDICT.main_title, { placeholder: "title" });
chip(s, 3, "2");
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
s.addNotes("Speaker 3. Read the loss columns first (non-inferiority), then tau (the target). Three messages: Base is still best on loss (expected at 30M); Improved does not hurt the loss and is slightly better than Standard; Improved tau 2.318 and 1.32x vs 1.27x. Shorter training time of Improved is Kaggle VM noise; compute is identical.");

s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Part 3 · Speaker 3" });
s.addText(VERDICT.tau_title, { placeholder: "title" });
chip(s, 3, "2");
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
s.addNotes("Speaker 3. " + VERDICT.tau_notes);

s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Part 3 · Speaker 3" });
s.addText(VERDICT.loss_title, { placeholder: "title" });
chip(s, 3);
if (fs.existsSync(path.join(FIG, "val_loss.png"))) {
  s.addImage({ path: path.join(FIG, "val_loss.png"), x: 0.6, y: 1.4, w: 7.4, h: 5.0, altText: "Validation loss curves of the three models" });
}
T(s, VERDICT.loss_points.map((t, i, a) => ({ text: t, options: { bullet: true, breakLine: i < a.length - 1 } })),
  { x: 8.3, y: 1.6, w: 4.4, h: 4.8, fontSize: 16, paraSpaceAfter: 8 });
s.addNotes("Speaker 3. Main-head validation loss, 256 windows every 500 steps. Hand over: \"How do we know the gain is the method and not luck? Speaker 4 shows the ablations.\"");

// ── Part 4 ──
divider(4, "Part 4 · Ablations and the bonus", "Part 4 · Speaker 4");
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Part 4 · Speaker 4" });
s.addText(VERDICT.abl_title, { placeholder: "title" });
chip(s, 4, "4");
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
s.addNotes("Speaker 4. Menu 4 opens the ablation figure and prints these tables. An ablation changes one thing only. Soft vs hard at k=4 won on all 3 seeds (+0.18, +0.13, +0.08 tau): not luck, and the loss did not move. Explicit KL also trains W: loss +0.014 and no extra tau, so routing is the useful part. k=2: same direction, smaller. Why the gain shrinks at full budget: hard-trained heads probably catch up; the full run is a single seed.");

s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Part 4 · Speaker 4" });
s.addText("Bonus: static KV cache + CUDA Graphs make decoding much faster", { placeholder: "title" });
chip(s, 4, "7");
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
  { x: 0.6, y: 6.42, w: 12.1, h: 0.55, fontSize: 12, color: C.accent4 });
s.addNotes("Speaker 4. Menu 7. Restaurant analogy: ordering 100 dishes one by one vs one order sheet; the CUDA Graph is the order sheet. 132 → 693 tokens/s on the T4, identical text. Static cache without the graph is 0.96x, so the whole gain is the graph. Why not quantization: the bottleneck is kernel launches, not arithmetic. On our laptop it is ~7.6x because its CPU launches kernels faster than Kaggle's. Hand over: \"Speaker 1 will show the paper and the repository and close.\"");

// ── Wrap-up (Speaker 1) ──
divider(1, "Wrap-up · Paper, repository, conclusion", "Wrap-up · Speaker 1");
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Wrap-up · Speaker 1" });
s.addText("Paper and repository: every number is reproducible", { placeholder: "title" });
chip(s, 1, "5");
[["5", "page IEEE paper"], ["109", "tests passing"], ["0", "hand-typed numbers"], ["1", "command per figure"]].forEach(([big, small], i) => {
  card(s, 0.6 + i * 3.1, 1.5, 2.9, 1.9);
  T(s, big, { x: 0.75 + i * 3.1, y: 1.6, w: 2.6, h: 1.0, fontSize: 48, bold: true, color: C.accent1 });
  T(s, small, { x: 0.75 + i * 3.1, y: 2.65, w: 2.6, h: 0.5, fontSize: 15, color: C.accent4 });
});
T(s, [{ text: "Paper: ", options: { bold: true } }, { text: "introduction, method, setup, results, ablations, limitations; tables and numbers generated from the raw results (scripts/make_phase2_report.py).", options: { breakLine: true } },
  { text: "Repository: ", options: { bold: true } }, { text: "public on GitHub: code, configs, raw results, figures; CI runs all tests on every push.", options: { breakLine: true } },
  { text: "Run it anywhere: ", options: { bold: true } }, { text: "demo\\setup.bat downloads the trained models from the GitHub release; demo\\show_menu.bat replays this discussion." }],
{ x: 0.6, y: 3.8, w: 12.1, h: 2.6, fontSize: 16, paraSpaceAfter: 8 });
s.addNotes("Speaker 1. Menu 5 opens paper/main.pdf and README.md and runs the full test suite (about 2 minutes): talk over it. AI assistance (Claude) is disclosed in the README and the paper.");

s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Wrap-up · Speaker 1" });
s.addText("Limitations and what did not work", { placeholder: "title" });
chip(s, 1);
const lim = ["Main comparison is single-seed; ablations have 2 seeds at 1/4 budget", "One model size (30M), one dataset, V = 8192",
  "Planned NTP controls, curriculum arm and BLiMP/WikiText not run", "Soft-MTP evidence is one preprint at larger scale"];
const fail = ["Speculative decoding on CPU: 0.98× despite τ ≈ 1.8 (compute-bound device pays for every verified token)",
  "Phase 1: first GPU job ran out of memory (micro-batch 32 + compile) → 75% memory-headroom rule", ...VERDICT.extra_failures];
[["Limitations", lim, C.accent4], ["Unsuccessful attempts", fail, C.accent2]].forEach(([h, xs, col], i) => {
  T(s, h, { x: 0.6 + i * 6.2, y: 1.5, w: 5.8, h: 0.5, fontSize: 20, bold: true, color: col });
  T(s, xs.map((t, j) => ({ text: t, options: { bullet: true, breakLine: j < xs.length - 1 } })),
    { x: 0.6 + i * 6.2, y: 2.1, w: 5.8, h: 4.4, fontSize: 16, paraSpaceAfter: 8 });
});
s.addNotes("Speaker 1. State these openly: the project brief gives full marks for a small or negative result when the work is correct and the analysis honest.");

s = pres.addSlide({ masterName: "DARK", sectionTitle: "Wrap-up · Speaker 1" });
s.addText(VERDICT.conclusion_title, { placeholder: "title" });
s.addText([{ text: VERDICT.conclusion, options: { breakLine: true } },
  { text: "Thank you · questions to any of us", options: { fontSize: 16, bold: true } }],
{ placeholder: "body" });
s.addNotes("Speaker 1. The improvement is free, does not hurt the loss, clearly improved drafting in the shorter runs on all 3 seeds; the full-budget gain is small and we say so. The bonus makes decoding 5x faster with identical text.");

(async () => {
  await pres.writeFile({ fileName: OUT });
  try {
    const { applyTheme } = require(process.env.APPLY_THEME || "./apply_theme.js");
    await applyTheme(OUT, THEME);
  } catch (e) { console.log("theme not applied:", e.message); }
  console.log("wrote", OUT);
})();
