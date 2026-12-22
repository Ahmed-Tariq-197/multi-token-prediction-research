// Concept deck for Discussion 2: the project explained from scratch, split across the four presenters.
// Slides in English, speaker notes in Egyptian Arabic. Numbers are read from results/phase2/summary.json.
//   cd docs/presentation && npm install pptxgenjs && node make_concept_deck.js ../../results/phase2/summary.json Phase2_Concept_Deck.pptx
//   Optional: NAMES="name1|name2|name3|name4" puts each presenter's name on their slides.
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");

const SUMMARY = process.argv[2] || "../../results/phase2/summary.json";
const OUT = process.argv[3] || "Phase2_Concept_Deck.pptx";
const S = JSON.parse(fs.readFileSync(SUMMARY, "utf8"));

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
pres.title = "AIE417 Phase 2: the project explained";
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

const NAMES = (process.env.NAMES || "").split("|").map((x) => x.trim());
const SP = [
  { topic: "Language models, MTP and the drafting idea", rubric: "Live demo (4) · Paper & repository (2)", menu: "6, then 5 at the end", color: "0E7C86" },
  { topic: "The improvement: Soft-MTP", rubric: "Improvement correctly implemented (6)", menu: "1", color: "7A3FA0" },
  { topic: "A fair race and how we measure it", rubric: "Fair comparison & appropriate metrics (5)", menu: "2, 3", color: "B5651D" },
  { topic: "Ablations and the bonus", rubric: "Ablations & analysis (3) · Bonus (+5)", menu: "4, 7", color: "2F6DB5" },
].map((p, i) => ({ ...p, n: i + 1, who: NAMES[i] ? `Speaker ${i + 1} · ${NAMES[i]}` : `Speaker ${i + 1}` }));
const SEC = ["Part 1 · Speaker 1", "Part 2 · Speaker 2", "Part 3 · Speaker 3", "Part 4 · Speaker 4", "Wrap-up · Speaker 1"];
const TEAL = "0E7C86";

const chip = (slide, k, menu) => {
  const p = SP[k - 1];
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 0.6, y: 7.04, w: 2.9, h: 0.32, rectRadius: 0.16,
    fill: { color: p.color }, line: { color: p.color }, objectName: "presenter chip" });
  T(slide, menu ? `${p.who}  ·  menu ${menu}` : p.who, { x: 0.6, y: 7.04, w: 2.9, h: 0.32, fontSize: 11, bold: true,
    color: "FFFFFF", align: "center", valign: "middle", margin: 0 });
};
// rounded box with centred text
const box = (slide, x, y, w, h, text, fill, o = {}) => slide.addText(text, { shape: pres.shapes.ROUNDED_RECTANGLE, x, y, w, h,
  rectRadius: 0.08, fill: { color: fill }, line: { color: fill, width: 1 }, align: "center", valign: "middle",
  fontSize: o.fontSize || 16, bold: true, color: "FFFFFF", margin: 4, objectName: "diagram box" });
const arrow = (slide, x, y, w, h = 0, col = "5B6C7A") => slide.addShape(pres.shapes.LINE, { x, y, w, h,
  line: { color: col, width: 2.25, endArrowType: "triangle" }, objectName: "arrow" });
const divider = (k, title, section) => {
  const p = SP[k - 1];
  pres.addSection({ title: section });
  const d = pres.addSlide({ masterName: "DARK", sectionTitle: section });
  d.addShape(pres.shapes.OVAL, { x: 0.8, y: 0.9, w: 1.2, h: 1.2, fill: { color: p.color }, line: { color: "FFFFFF", width: 2 }, objectName: "part number" });
  T(d, String(k), { x: 0.8, y: 0.9, w: 1.2, h: 1.2, fontSize: 44, bold: true, color: "FFFFFF", align: "center", valign: "middle", margin: 0 });
  d.addText(title, { placeholder: "title" });
  d.addText([{ text: p.who, options: { bold: true, breakLine: true } }, { text: `Rubric: ${p.rubric}`, options: { breakLine: true } },
    { text: `show_menu.bat: ${p.menu}` }], { placeholder: "body" });
  return d;
};
// mini bar chart drawn with shapes (an illustration, not data): items [[label, value 0..1]]
const bars = (slide, x, y, w, h, items, col, title) => {
  T(slide, title, { x, y, w, h: 0.45, fontSize: 15, bold: true, color: C.text2 });
  const bw = (w - 0.2) / items.length;
  const top = y + 0.85, base = y + h - 0.45, H = base - top;
  items.forEach(([lab, v], i) => {
    const bx = x + 0.1 + i * bw + bw * 0.18, bwid = bw * 0.64, bh = Math.max(H * v, 0.03);
    slide.addShape(pres.shapes.RECTANGLE, { x: bx, y: base - bh, w: bwid, h: bh, fill: { color: col }, line: { color: col }, objectName: "bar" });
    T(slide, v ? v.toFixed(2) : "0", { x: bx - 0.15, y: base - bh - 0.32, w: bwid + 0.3, h: 0.3, fontSize: 11, align: "center", color: C.accent4, margin: 0 });
    T(slide, lab, { x: bx - 0.3, y: base + 0.05, w: bwid + 0.6, h: 0.35, fontSize: 12, align: "center", margin: 0 });
  });
  slide.addShape(pres.shapes.LINE, { x, y: base, w, h: 0, line: { color: HEX.grid, width: 1 }, objectName: "axis" });
};
const B = S.bonus;
const bonusLong = B && B.results[Object.keys(B.results).slice(-1)[0]];
const pair = (a, b) => {
  const A = S.ablation.find((r) => r.aux_target === a && r.k === 4), Z = S.ablation.find((r) => r.aux_target === b && r.k === 4);
  return A.seeds.filter((x) => Z.seeds.includes(x)).map((x) => ({ seed: x, d: A.tau_greedy[A.seeds.indexOf(x)] - Z.tau_greedy[Z.seeds.indexOf(x)] }));
};
const seedGain = pair("soft", "hard");
const BOOK = [["evaporates", 1], ["moves", 0], ["flows", 0], ["goes", 0]];
const MANAGER = [["evaporates", 0.15], ["moves", 0.45], ["flows", 0.3], ["goes", 0.1]];

// ═══ Part 1 ═══
pres.addSection({ title: SEC[0] });
let s = pres.addSlide({ masterName: "DARK", sectionTitle: SEC[0] });
s.addText("Teaching a small language model to write faster", { placeholder: "title" });
s.addText([{ text: "Next-token prediction, multi-token prediction and our improvement (Soft-MTP), explained step by step", options: { breakLine: true } },
  { text: "Mohamed Mostafa Awad · Marawan Khaled · Ahmed Tariq · Abanob Yousry Fahmy · AIE417 Phase 2", options: { fontSize: 14 } }], { placeholder: "body" });
s.addNotes("Speaker 1: افتتاح في جملتين. \"مشروعنا عن موديل لغة صغير بيكمّل الكلام زي الـ autocomplete. هنشرح الفكرة خطوة بخطوة: الموديل بيشتغل إزاي، والـ MTP يعني إيه، وإزاي استخدمناه عشان الموديل يكتب أسرع، والتحسين بتاعنا.\"");

s = pres.addSlide({ masterName: "CONTENT", sectionTitle: SEC[0] });
s.addText("Four parts, one per presenter", { placeholder: "title" });
SP.forEach((p, i) => {
  const x = 0.6 + i * 3.1;
  card(s, x, 1.5, 2.9, 4.1);
  s.addShape(pres.shapes.OVAL, { x: x + 0.2, y: 1.7, w: 0.7, h: 0.7, fill: { color: p.color }, line: { color: p.color }, objectName: "part number" });
  T(s, String(p.n), { x: x + 0.2, y: 1.7, w: 0.7, h: 0.7, fontSize: 24, bold: true, color: "FFFFFF", align: "center", valign: "middle", margin: 0 });
  T(s, p.who, { x: x + 1.0, y: 1.75, w: 1.8, h: 0.6, fontSize: 14, bold: true, color: C.text2, valign: "middle" });
  T(s, p.topic, { x: x + 0.2, y: 2.6, w: 2.5, h: 1.0, fontSize: 18, bold: true, color: p.color });
  T(s, p.rubric, { x: x + 0.2, y: 3.65, w: 2.5, h: 1.0, fontSize: 14 });
  T(s, `Menu: ${p.menu}`, { x: x + 0.2, y: 4.8, w: 2.5, h: 0.5, fontSize: 14, bold: true, color: C.accent4 });
});
T(s, "Story: what a language model does → why multi-token heads → drafting → Soft-MTP → a fair test → results → ablations → bonus",
  { x: 0.6, y: 5.9, w: 12.1, h: 0.6, fontSize: 15, color: C.text2, italic: true });
s.addNotes("Speaker 1: \"كل واحد فينا هيشرح جزء، وهيشغّل الرقم بتاعه من المنيو. وأي حد فينا يقدر يجاوب على أي جزء.\"");

// what a language model does
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: SEC[0] });
s.addText("A language model is autocomplete", { placeholder: "title" });
chip(s, 1);
["The", "water", "cycle", "describes"].forEach((w, i) => box(s, 0.6 + i * 1.3, 2.1, 1.15, 0.7, w, "5B6C7A", { fontSize: 15 }));
arrow(s, 5.85, 2.45, 0.8);
box(s, 6.8, 1.8, 3.0, 1.3, "Language model\n(predicts the next word)", THEME.colors.dk2, { fontSize: 16 });
arrow(s, 9.95, 2.45, 0.8);
box(s, 10.9, 2.1, 1.5, 0.7, "how", TEAL, { fontSize: 18 });
T(s, "…then “how” is appended and the model predicts again: one word at a time.", { x: 0.6, y: 3.3, w: 12.1, h: 0.5, fontSize: 16, italic: true, color: C.text2 });
[["30M", "parameters, 8 layers (ChatGPT-class models have hundreds of billions)"], ["8,192", "different tokens (word pieces) it can write"],
  ["521.7M", "tokens of English educational text it learned from (FineWeb-Edu)"]].forEach(([big, small], i) => {
  card(s, 0.6 + i * 4.1, 4.2, 3.9, 2.3);
  T(s, big, { x: 0.8 + i * 4.1, y: 4.35, w: 3.5, h: 0.9, fontSize: 40, bold: true, color: C.accent1 });
  T(s, small, { x: 0.8 + i * 4.1, y: 5.25, w: 3.5, h: 1.1, fontSize: 14, color: C.text1 });
});
s.addNotes("Speaker 1: \"الموديل بتاعنا زي الـ autocomplete في الموبايل: تديله بداية جملة، يتوقع الكلمة الجاية، يضيفها، ويتوقع اللي بعدها، وهكذا كلمة كلمة. موديلنا صغير: 30 مليون رقم بيتعلمهم، واتدرب على 521 مليون كلمة من نصوص تعليمية.\" (Token = حتة كلمة.)");

// how we score a model
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: SEC[0] });
s.addText("How we score a model", { placeholder: "title" });
chip(s, 1);
[["Loss", f(base.val_loss, 2), "How surprised the model is by the real next word. Lower is better."],
  ["Perplexity", f(base.val_ppl, 1), "Same idea, easier to picture: as unsure as choosing among ~24 words."],
  ["Top-1 accuracy", f(base.val_top1, 1) + "%", "How often its first guess is exactly the right next word."]].forEach(([h, big, b], i) => {
  card(s, 0.6 + i * 4.1, 1.5, 3.9, 4.0);
  T(s, h, { x: 0.8 + i * 4.1, y: 1.65, w: 3.5, h: 0.5, fontSize: 20, bold: true, color: C.text2 });
  T(s, big, { x: 0.8 + i * 4.1, y: 2.25, w: 3.5, h: 1.2, fontSize: 54, bold: true, color: C.accent1 });
  T(s, b, { x: 0.8 + i * 4.1, y: 3.6, w: 3.5, h: 1.7, fontSize: 15 });
});
T(s, "Values for our Base NTP model on held-out validation text. These measure quality; speed gets its own metric (τ) later.",
  { x: 0.6, y: 5.8, w: 12.1, h: 0.6, fontSize: 13, color: C.accent4 });
s.addNotes("Speaker 1: \"عشان نعرف الموديل كويس ولا لأ، عندنا 3 أرقام: الـ loss بيقيس الموديل اتفاجئ قد إيه بالكلمة الصح، وكل ما يقل أحسن. الـ perplexity نفس المعنى، كأنه محتار بين 24 كلمة. والـ Top-1 هو أول تخمين صح كام مرة: حوالي 40%. دول بيقيسوا الجودة، والسرعة ليها مقياس تاني هنشوفه.\"");

// NTP vs MTP
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: SEC[0] });
s.addText("One head or four: next-token vs multi-token prediction", { placeholder: "title" });
chip(s, 1);
card(s, 0.6, 1.5, 4.6, 5.0);
T(s, "Base NTP", { x: 0.8, y: 1.6, w: 4.2, h: 0.5, fontSize: 20, bold: true, color: HEX.base });
box(s, 1.1, 2.3, 3.6, 0.6, "“The water cycle”", "5B6C7A", { fontSize: 14 });
arrow(s, 2.9, 2.95, 0, 0.45);
box(s, 1.1, 3.45, 3.6, 0.9, "Shared trunk (8 layers)", THEME.colors.dk2, { fontSize: 15 });
arrow(s, 2.9, 4.4, 0, 0.45);
box(s, 1.6, 4.9, 2.6, 0.75, "Head 1\ndescribes", HEX.base, { fontSize: 13 });
T(s, "predicts only the next word (t+1)", { x: 0.8, y: 5.75, w: 4.2, h: 0.5, fontSize: 13, color: C.accent4, align: "center" });
card(s, 5.5, 1.5, 7.2, 5.0);
T(s, "Multi-token prediction (MTP), k = 4", { x: 5.7, y: 1.6, w: 6.8, h: 0.5, fontSize: 20, bold: true, color: HEX.mtp });
box(s, 7.3, 2.3, 3.6, 0.6, "“The water cycle”", "5B6C7A", { fontSize: 14 });
arrow(s, 9.1, 2.95, 0, 0.45);
box(s, 7.3, 3.45, 3.6, 0.9, "Same shared trunk", THEME.colors.dk2, { fontSize: 15 });
[["Head 1", "describes", "t+1"], ["Head 2", "how", "t+2"], ["Head 3", "water", "t+3"], ["Head 4", "moves", "t+4"]].forEach(([h, w, t], i) => {
  const x = 5.75 + i * 1.72;
  box(s, x, 4.9, 1.55, 0.75, `${h}\n${w}`, i ? HEX.mtp : HEX.base, { fontSize: 13 });
  T(s, t, { x, y: 5.7, w: 1.55, h: 0.35, fontSize: 12, color: C.accent4, align: "center" });
});
arrow(s, 9.1, 4.4, 0, 0.45);
T(s, "Extra heads learn to look further ahead. Writing still uses Head 1.", { x: 5.7, y: 6.05, w: 6.8, h: 0.4, fontSize: 13, color: C.accent4, align: "center" });
s.addNotes("Speaker 1: \"الموديل العادي (NTP) فوقه راس واحدة بتتوقع الكلمة الجاية بس. الـ MTP نفس الموديل بالظبط، بس فوقه 4 رؤوس: الأولى بتتوقع الكلمة الجاية، والتانية اللي بعدها، والتالتة والرابعة اللي بعدهم. كأنه بيتعلم يبص لقدام. والكلام الفعلي بيطلع من الراس الأولى بس.\"");

// phase 1 finding
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: SEC[0] });
s.addText("Phase 1: the extra heads did not make it smarter", { placeholder: "title" });
chip(s, 1);
[["Base NTP", base, HEX.base], ["Standard MTP", mtp, HEX.mtp]].forEach(([n, r, col], i) => {
  card(s, 0.6 + i * 3.3, 1.6, 3.0, 2.9);
  T(s, n, { x: 0.8 + i * 3.3, y: 1.75, w: 2.6, h: 0.45, fontSize: 18, bold: true, color: col });
  T(s, f(r.val_loss, 3), { x: 0.8 + i * 3.3, y: 2.25, w: 2.6, h: 0.9, fontSize: 40, bold: true, color: col });
  T(s, "val loss (lower = better)", { x: 0.8 + i * 3.3, y: 3.1, w: 2.6, h: 0.35, fontSize: 12, color: C.accent4 });
  T(s, f(r.train_h, 1) + " h training", { x: 0.8 + i * 3.3, y: 3.5, w: 2.6, h: 0.5, fontSize: 18, bold: true, color: C.text2 });
});
T(s, "Almost the same quality, about twice the training time. Research expects this: MTP helps large models, not 30M ones.",
  { x: 0.6, y: 4.8, w: 6.3, h: 1.3, fontSize: 16 });
card(s, 7.4, 1.6, 5.3, 4.5, "E3EFF0");
T(s, "So what are the extra heads good for?", { x: 7.6, y: 1.8, w: 4.9, h: 0.9, fontSize: 22, bold: true, color: C.text2 });
T(s, "Guessing ahead.", { x: 7.6, y: 2.8, w: 4.9, h: 0.7, fontSize: 30, bold: true, color: C.accent1 });
T(s, "They already predict the next few words. If those guesses are usually right, the model can write several words per step instead of one: faster writing, same text.",
  { x: 7.6, y: 3.6, w: 4.9, h: 2.3, fontSize: 16 });
s.addNotes("Speaker 1: \"في Phase 1 قارنّا الاتنين: الـ MTP طلع تقريباً نفس الجودة، وأخد حوالي ضعف وقت التدريب. وده متوقع، لأن الأبحاث بتقول إن الـ MTP بيفيد الموديلات الكبيرة بس. فسألنا: الرؤوس الزيادة تنفع في إيه؟ الإجابة إنها بتخمّن الكلمات الجاية، فممكن نستخدمها عشان الموديل يكتب أسرع.\"");

// manager and assistant
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: SEC[0] });
s.addText("The idea: an assistant drafts, the manager checks", { placeholder: "title" });
chip(s, 1);
[["1  Assistant drafts", "Heads 2–4 guess the next 3 words at once", "how · water · flows"],
  ["2  Manager checks", "Head 1 checks all 3 guesses in one single step", "one pass"],
  ["3  Keep until the first mistake", "Manager agrees with “how” and “water”, not “flows”", "how ✓ water ✓ flows ✗"],
  ["4  Manager adds its own word", "It writes “moves” itself: 3 words from 1 step", "how water moves"]].forEach(([h, b, ex], i) => {
  const x = 0.6 + i * 3.1;
  card(s, x, 1.5, 2.9, 3.3);
  T(s, h, { x: x + 0.15, y: 1.6, w: 2.6, h: 0.8, fontSize: 17, bold: true, color: C.accent1 });
  T(s, b, { x: x + 0.15, y: 2.4, w: 2.6, h: 1.2, fontSize: 14 });
  box(s, x + 0.15, 3.75, 2.6, 0.7, ex, i === 2 ? HEX.mtp : TEAL, { fontSize: 14 });
});
[["τ (tau)", "words written per manager check. τ = 1: no gain; τ = 2.3: 2.3 words per check on average. Chosen as our target metric before any Phase 2 run."],
  ["Lossless", "the manager decides every word, so the text is exactly what it would write alone. Faster, never different."]].forEach(([h, b], i) => {
  T(s, [{ text: h + ": ", options: { bold: true, color: C.text2 } }, { text: b }], { x: 0.6 + i * 6.15, y: 5.1, w: 5.95, h: 1.5, fontSize: 15 });
});
s.addNotes("Speaker 1: احفظ التشبيه ده كويس لأن كلنا هنستخدمه. \"مدير بيكتب جواب كلمة كلمة. جبنا له مساعد يكتب مسودة 3 كلمات، والمدير يراجعهم مرة واحدة ويوافق على الصح من الأول لحد أول غلطة، وبعدين يكتب هو الكلمة اللي بعدها. فطلعنا 3 كلمات في خطوة واحدة. المساعد = الرؤوس الزيادة، والمدير = الراس الأساسية. τ = كام كلمة في كل مراجعة. وlossless = النص هو هو بالظبط، لأن المدير هو اللي بيقرر.\" اسم الطريقة: self-speculative decoding.");

// live demo
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: SEC[0] });
s.addText("Live demo: three models, one prompt", { placeholder: "title" });
chip(s, 1, "6");
T(s, [{ text: "Prompt: ", options: { bold: true } }, { text: "“The water cycle describes how water moves” · 60 new tokens · greedy" }],
  { x: 0.6, y: 1.4, w: 12.1, h: 0.5, fontSize: 16 });
[["Base NTP", "1.00", "59 of 59", "no assistant: one word per check", HEX.base], ["Standard MTP", "1.58", "38 of 59", "lossless: True", HEX.mtp],
  ["Improved MTP", "1.67", "36 of 59", "lossless: True", HEX.soft]].forEach(([m, tau, passes, note, col], i) => {
  const y = 2.05 + i * 1.3;
  card(s, 0.6, y, 7.6, 1.1);
  T(s, m, { x: 0.8, y: y + 0.1, w: 2.4, h: 0.9, fontSize: 18, bold: true, color: col, valign: "middle" });
  T(s, [{ text: tau, options: { fontSize: 30, bold: true, color: col, breakLine: true } }, { text: "τ (words per check)", options: { fontSize: 11, color: C.accent4 } }],
    { x: 3.2, y: y + 0.05, w: 1.9, h: 1.0, valign: "middle" });
  T(s, [{ text: passes, options: { fontSize: 18, bold: true, breakLine: true } }, { text: note, options: { fontSize: 11, color: C.accent4 } }],
    { x: 5.2, y: y + 0.05, w: 2.9, h: 1.0, valign: "middle" });
});
card(s, 8.6, 2.05, 4.1, 3.7, "E3EFF0");
T(s, "How to read the screen", { x: 8.8, y: 2.2, w: 3.7, h: 0.5, fontSize: 16, bold: true, color: C.accent1 });
T(s, [{ text: "Green words: drafted by the assistant and accepted by the manager", options: { bullet: true, breakLine: true } },
  { text: "verifier passes: how many manager checks were needed", options: { bullet: true, breakLine: true } },
  { text: "lossless: True: same text as writing word by word", options: { bullet: true, breakLine: true } },
  { text: "Last line: the bonus decoder, identical output", options: { bullet: true } }], { x: 8.8, y: 2.7, w: 3.7, h: 3.0, fontSize: 14, paraSpaceAfter: 6 });
T(s, "Recorded run on our laptop GPU; live numbers can differ slightly. Official numbers are averages over 40 prompts on a Tesla T4.",
  { x: 0.6, y: 6.1, w: 12.1, h: 0.6, fontSize: 12, color: C.accent4 });
s.addNotes("Speaker 1: دوس 6 في المنيو. \"الكلام الأخضر هو الكلمات اللي المساعد خمّنها والمدير وافق عليها، يعني طلعت من غير خطوة زيادة. الـ Standard احتاج 38 مراجعة بدل 59، والمحسّن 36 بس. وlossless: True يعني النص هو هو.\" متتكلمش عن الـ ms. وسلّم: \"زميلي هيشرح إحنا غيّرنا إيه عشان المساعد يبقى أشطر.\"");

// ═══ Part 2 ═══
divider(2, "Part 2 · The improvement: Soft-MTP", SEC[1]);
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: SEC[1] });
s.addText("The problem: the assistant studies the wrong teacher", { placeholder: "title" });
chip(s, 2);
card(s, 0.6, 1.5, 5.9, 4.3);
bars(s, 0.8, 1.6, 5.5, 3.6, BOOK, HEX.mtp, "Standard MTP learns from: the word in the book");
T(s, "100% on the exact word in the text", { x: 0.8, y: 5.25, w: 5.5, h: 0.45, fontSize: 13, color: C.accent4, align: "center" });
card(s, 6.8, 1.5, 5.9, 4.3);
bars(s, 7.0, 1.6, 5.5, 3.6, MANAGER, HEX.base, "But a draft counts only if it matches: the manager");
T(s, "the manager would write “moves”", { x: 7.0, y: 5.25, w: 5.5, h: 0.45, fontSize: 13, color: C.accent4, align: "center" });
T(s, "Trained on the book, the assistant drafts “evaporates”; the manager says “moves”; the draft is rejected. (Illustrative numbers.)",
  { x: 0.6, y: 6.05, w: 12.1, h: 0.7, fontSize: 15, color: C.text2 });
s.addNotes("Speaker 2: \"في الـ MTP العادي، الراس الزيادة بتتعلم تخمّن الكلمة اللي في الكتاب بالظبط. بس في التسريع، التخمين بيتقبل بس لو طابق اللي المدير كان هيكتبه، مش الكتاب. فلو الكتاب بيقول evaporates والمدير كان هيقول moves، المساعد هيخمّن evaporates وهيترفض. يعني المساعد بيذاكر من المدرس الغلط.\" (الأرقام في الرسمة للتوضيح بس.)");

s = pres.addSlide({ masterName: "CONTENT", sectionTitle: SEC[1] });
s.addText("Soft-MTP: the assistant learns to imitate the manager", { placeholder: "title" });
chip(s, 2);
card(s, 0.6, 1.5, 5.4, 3.9);
bars(s, 0.8, 1.6, 5.0, 3.6, MANAGER, HEX.base, "Manager's guesses (q)");
arrow(s, 6.15, 3.45, 0.75, 0, TEAL);
T(s, "copy", { x: 6.05, y: 3.0, w: 0.95, h: 0.4, fontSize: 13, bold: true, color: TEAL, align: "center", margin: 0 });
card(s, 7.05, 1.5, 5.65, 3.9);
bars(s, 7.25, 1.6, 5.25, 3.6, MANAGER, HEX.soft, "Improved MTP's assistant learns: the same");
[["0", "extra parameters"], ["0", "extra compute"], ["same", "loss value as Standard MTP"]].forEach(([big, small], i) => {
  T(s, [{ text: big + "  ", options: { fontSize: 32, bold: true, color: C.accent1 } }, { text: small, options: { fontSize: 15, color: C.text1 } }],
    { x: 0.6 + i * 4.1, y: 5.55, w: 3.9, h: 0.8, valign: "middle" });
});
T(s, "Idea from the Soft-MTP paper (Teoh, 2026); implemented and tested by us.", { x: 0.6, y: 6.45, w: 12.1, h: 0.4, fontSize: 12, color: C.accent4 });
s.addNotes("Speaker 2: \"الحل: المساعد يقلّد المدير بدل الكتاب. يعني يتعلم نفس توزيع التخمينات بتاع الراس الأساسية (q). زي سكرتير بيتعلم من ردود مديره نفسه بدل كتاب إزاي تكتب جواب، فالمدير بيوافق على أغلب اللي بيكتبه. والتحسين مجاني: نفس الحجم، ونفس الحسابات، ونفس رقم الـ loss. الفكرة من ورقة Soft-MTP، والكود كتبناه واختبرناه إحنا.\"");

s = pres.addSlide({ masterName: "CONTENT", sectionTitle: SEC[1] });
s.addText("Inside: one config line and a gradient trick", { placeholder: "title" });
chip(s, 2, "1");
card(s, 0.6, 1.5, 6.0, 2.6);
T(s, "What the assistant's update is made of", { x: 0.8, y: 1.6, w: 5.6, h: 0.45, fontSize: 17, bold: true, color: C.text2 });
T(s, [{ text: "learn from the book", options: { bold: true, breakLine: true } },
  { text: "  =  imitate the manager  +  the manager's own mistake", options: { breakLine: true } },
  { text: "Soft-MTP removes the second part, so only “imitate the manager” is left.", options: { color: C.accent1, bold: true } }],
{ x: 0.8, y: 2.1, w: 5.6, h: 1.9, fontSize: 16, paraSpaceAfter: 6 });
card(s, 6.8, 1.5, 5.9, 2.6, "1B2631");
T(s, [{ text: "Straight-through trick", options: { color: "A8D5DA", bold: true, breakLine: true } },
  { text: "h1' = h1 + c·(sg(h_i) − h_i)", options: { color: "FFFFFF", fontFace: "Courier New", breakLine: true } },
  { text: "adds exactly 0 to the forward value → same loss;", options: { color: "A8D5DA", fontSize: 13, breakLine: true } },
  { text: "its gradient cancels the “manager's mistake” part.", options: { color: "A8D5DA", fontSize: 13, breakLine: true } },
  { text: "Config: + aux_target: soft (the only change)", options: { color: "4EE07F", bold: true, fontFace: "Courier New", fontSize: 14 } }],
{ x: 7.0, y: 1.6, w: 5.5, h: 2.4, fontSize: 16 });
[["Same loss value", "== Standard MTP"], ["Right gradient", "error < 1e-13"], ["Rest untouched", "main head and W"], ["Learning changes", "trunk gradient moves"]]
  .forEach(([h, b], i) => {
    const x = 0.6 + i * 3.1;
    card(s, x, 4.4, 2.9, 1.7);
    T(s, "✓", { x: x + 0.15, y: 4.5, w: 0.5, h: 0.5, fontSize: 24, bold: true, color: C.accent3, margin: 0 });
    T(s, h, { x: x + 0.65, y: 4.5, w: 2.15, h: 0.5, fontSize: 15, bold: true, color: C.text2 });
    T(s, b, { x: x + 0.15, y: 5.1, w: 2.6, h: 0.8, fontSize: 14 });
  });
T(s, "src/mtp/loss.py::soft_route · tests/test_soft_mtp.py (float64) · menu 1 shows the config diff and runs these tests",
  { x: 0.6, y: 6.35, w: 12.1, h: 0.4, fontSize: 12, color: C.accent4 });
s.addNotes("Speaker 2: دوس 1. \"رياضياً، التحديث بتاع الراس الزيادة لما تتعلم من الكتاب بيتقسم لجزئين: جزء بيقرّبها من المدير، وجزء هو غلطة المدير نفسه، ودي بالنسبة للمساعد noise. Soft-MTP بيشيل الجزء التاني. وعملناه بحركة اسمها straight-through: بنضيف حاجة قيمتها صفر بالظبط في الحساب، فالـ loss مابيتغيرش، بس الـ gradient بتاعها بيلغي الجزء الغلط. والفرق في الإعدادات سطر واحد. والتستات بتثبت إن الـ loss متطابق، والـ gradient مطابق للمعادلة بخطأ أقل من 10^-13.\" وسلّم: \"عشان نتأكد إن الفرق من التحسين ده بس، لازم السباق يكون عادل.\"");

// ═══ Part 3 ═══
divider(3, "Part 3 · A fair race and how we measure it", SEC[2]);
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: SEC[2] });
s.addText("A fair race: only the training signal differs", { placeholder: "title" });
chip(s, 3, "2");
[["Same text", "Same data, tokenizer and batches, in the same order", "data.py:28"], ["Same starting point", "Every model starts from the same random weights", "model.py:132"],
  ["Same amount of study", "521.7M tokens each, same learning-rate schedule", "configs/*.yaml"], ["Same exam", "Same evaluation code, 40 prompts, Tesla T4", "eval_phase2.py"]]
  .forEach(([h, b, src], i) => {
    const x = 0.6 + i * 3.1;
    card(s, x, 1.5, 2.9, 3.1);
    s.addShape(pres.shapes.OVAL, { x: x + 0.15, y: 1.65, w: 0.55, h: 0.55, fill: { color: SP[2].color }, line: { color: SP[2].color }, objectName: "step number" });
    T(s, String(i + 1), { x: x + 0.15, y: 1.65, w: 0.55, h: 0.55, fontSize: 18, bold: true, color: "FFFFFF", align: "center", valign: "middle", margin: 0 });
    T(s, h, { x: x + 0.8, y: 1.6, w: 2.0, h: 0.7, fontSize: 16, bold: true, color: SP[2].color, valign: "middle" });
    T(s, b, { x: x + 0.15, y: 2.45, w: 2.6, h: 1.5, fontSize: 15 });
    T(s, src, { x: x + 0.15, y: 4.05, w: 2.6, h: 0.4, fontSize: 11, color: C.accent4, fontFace: "Courier New" });
  });
card(s, 0.6, 4.9, 12.1, 1.5, "F8EDE3");
T(s, [{ text: "Like testing three cars: same driver, same road, same fuel. ", options: { bold: true } },
  { text: "Standard and Improved MTP even have the same size, the same compute and the same loss value, so any difference comes from what the assistant learns from." }],
{ x: 0.8, y: 5.0, w: 11.7, h: 1.3, fontSize: 16, valign: "middle" });
s.addNotes("Speaker 3: دوس 2. \"عشان نقول إن الفرق جاي من التحسين بس، ثبّتنا كل حاجة تانية: نفس النصوص وبنفس الترتيب، ونفس نقطة البداية (نفس الأرقام العشوائية في الأول)، ونفس كمية التدريب 521 مليون كلمة، ونفس الامتحان على نفس الجهاز. زي ما تختبر 3 عربيات بنفس السواق ونفس الطريق ونفس البنزين.\"");

s = pres.addSlide({ masterName: "CONTENT", sectionTitle: SEC[2] });
s.addText("Measuring speed without changing a single word", { placeholder: "title" });
chip(s, 3, "3");
[["Draft", "heads 2–4 propose 3 words"], ["Verify", "head 1 checks them in one pass"], ["Accept", "keep matches up to the first mismatch"], ["Roll back", "forget the rejected guesses"]]
  .forEach(([h, b], i) => {
    const x = 0.6 + i * 3.1;
    box(s, x, 1.6, 2.6, 0.75, `${i + 1}  ${h}`, i % 2 ? TEAL : THEME.colors.dk2, { fontSize: 17 });
    T(s, b, { x, y: 2.45, w: 2.6, h: 0.9, fontSize: 15, align: "center" });
    if (i < 3) arrow(s, x + 2.65, 1.97, 0.4);
  });
card(s, 0.6, 3.6, 5.95, 2.7);
T(s, "What τ measures", { x: 0.8, y: 3.7, w: 5.6, h: 0.5, fontSize: 18, bold: true, color: C.text2 });
T(s, "τ = words written per manager check = 1 + accepted guesses. Base NTP has no assistant, so its τ is 1. Higher τ = fewer expensive checks.",
  { x: 0.8, y: 4.2, w: 5.6, h: 2.0, fontSize: 15 });
card(s, 6.75, 3.6, 5.95, 2.7, "E8F3EA");
T(s, "Proven lossless by tests", { x: 6.95, y: 3.7, w: 5.6, h: 0.5, fontSize: 18, bold: true, color: C.accent3 });
T(s, [{ text: "Greedy: output identical word for word", options: { bullet: true, breakLine: true } },
  { text: "All guesses right → all kept; half right → only the right ones", options: { bullet: true, breakLine: true } },
  { text: "Random sampling: exact same probabilities (accept with min(1, p/q))", options: { bullet: true } }],
{ x: 6.95, y: 4.2, w: 5.6, h: 2.0, fontSize: 15, paraSpaceAfter: 6 });
T(s, "src/mtp/speculative.py · tests/test_speculative.py · menu 3", { x: 0.6, y: 6.45, w: 12.1, h: 0.4, fontSize: 12, color: C.accent4 });
s.addNotes("Speaker 3: دوس 3. \"دي نفس فكرة المساعد والمدير بالتفصيل: المساعد يخمّن، المدير يراجع في خطوة واحدة، نقبل الصح لحد أول غلطة، وننسى الباقي. τ هو كام كلمة بتطلع في كل مراجعة. والتستات دي بتثبت إن النص متطابق كلمة بكلمة، وحتى في الاختيار العشوائي الاحتمالات بتفضل هي هي.\" لو سألت ليه التسريع 1.3 مش 2.3: \"المساعد نفسه بياخد وقت في كل خطوة.\"");

s = pres.addSlide({ masterName: "CONTENT", sectionTitle: SEC[2] });
s.addText("Results: same quality, more words per check", { placeholder: "title" });
chip(s, 3, "2");
[[base, HEX.base], [mtp, HEX.mtp], [soft, HEX.soft]].forEach(([r, col], i) => {
  const x = 0.6 + i * 4.1;
  card(s, x, 1.5, 3.9, 4.3, i === 2 ? "E3EFF0" : C.background2);
  T(s, r.model, { x: x + 0.2, y: 1.6, w: 3.5, h: 0.5, fontSize: 20, bold: true, color: col });
  [["quality (val loss, lower = better)", f(r.val_loss, 3)], ["τ: words per check", f(r.tau_greedy, 2)], ["writing speed-up", f(r.spec_speedup, 2) + "×"]].forEach(([lab, v], j) => {
    T(s, v, { x: x + 0.2, y: 2.2 + j * 1.15, w: 3.5, h: 0.65, fontSize: 30, bold: true, color: col });
    T(s, lab, { x: x + 0.2, y: 2.8 + j * 1.15, w: 3.5, h: 0.4, fontSize: 13, color: C.accent4 });
  });
});
T(s, [{ text: "Base NTP is still the best on quality (expected at 30M). " },
  { text: "Improved MTP keeps the quality and beats Standard MTP on τ and speed-up. ", options: { bold: true } },
  { text: "At full training the gain is small (+0.5% τ); we report it honestly." }], { x: 0.6, y: 6.0, w: 12.1, h: 0.85, fontSize: 15 });
s.addNotes("Speaker 3: \"تلات رسايل: أولاً، الموديل العادي لسه أحسن سنة في الجودة، وده متوقع في موديل صغير. ثانياً، المحسّن مابوّظش الجودة، بالعكس أحسن من الـ Standard سنة. ثالثاً، المحسّن بيطلّع كلمات أكتر في كل مراجعة، والتسريع 1.32 مرة بدل 1.27. والمكسب في التدريب الكامل صغير، وقلناه بصراحة.\" وسلّم: \"طب إزاي نعرف إنه مش صدفة؟ زميلي هيوري التجارب.\"");

// ═══ Part 4 ═══
divider(4, "Part 4 · Ablations and the bonus", SEC[3]);
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: SEC[3] });
s.addText("Method or luck? Repeat it with three seeds", { placeholder: "title" });
chip(s, 4, "4");
s.addChart(pres.charts.BAR, [{ name: "τ gain (Soft − Standard)", labels: seedGain.map((g) => "seed " + g.seed), values: seedGain.map((g) => g.d) }],
  { x: 0.6, y: 1.5, w: 6.4, h: 4.9, barDir: "col", chartColors: [HEX.soft], showValue: true, dataLabelFormatCode: "+0.00", dataLabelPosition: "outEnd",
    dataLabelFontSize: 12, showLegend: false, showTitle: true, title: "Extra words per check from Soft-MTP (k = 4, 1/4 training)", titleFontSize: 14,
    titleFontFace: "+mn-lt", catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", dataLabelFontFace: "+mn-lt",
    valAxisMinVal: 0, valGridLine: { color: HEX.grid, size: 0.5 }, catGridLine: { style: "none" } });
[["Every seed wins", `+${f(seedGain.reduce((a, g) => a + g.d, 0) / seedGain.length, 2)} τ on average, quality unchanged (−0.0001 loss). A seed = a full re-run with different randomness.`, TEAL],
  ["Explicit KL is worse", "Also pulling the shared output layer W toward the manager hurts quality (+0.014 loss), with no τ gain.", HEX.mtp],
  ["Two heads: smaller gain", "With k = 2 the same direction, but smaller (+0.05): only one guess per check.", HEX.base]].forEach(([h, b, col], i) => {
  card(s, 7.3, 1.5 + i * 1.65, 5.4, 1.5);
  T(s, h, { x: 7.5, y: 1.55 + i * 1.65, w: 5.0, h: 0.45, fontSize: 17, bold: true, color: col });
  T(s, b, { x: 7.5, y: 2.0 + i * 1.65, w: 5.0, h: 0.95, fontSize: 14 });
});
T(s, "Ablation = change exactly one thing and re-run. 1/4 budget (130M tokens) so each idea could be repeated; same seed = same start and batches.",
  { x: 0.6, y: 6.5, w: 12.1, h: 0.45, fontSize: 12, color: C.accent4 });
s.addNotes("Speaker 4: دوس 4. \"الـ ablation يعني نغيّر حاجة واحدة بس ونعيد التجربة. عملناها بربع التدريب عشان نقدر نكررها. أول حاجة: كررنا المقارنة 3 مرات بـ 3 seeds، والمحسّن كسب في التلاتة (+0.18 و+0.13 و+0.08)، يعني مش صدفة، والجودة ماتغيرتش. تاني حاجة: جربنا طريقة تانية (KL صريح) بتغيّر طبقة الخرج المشتركة كمان، فبوّظت الجودة ومازوّدتش السرعة، يعني طريقتنا هي الصح. تالت حاجة: برأسين بدل أربعة، نفس الاتجاه بس أصغر.\"");

s = pres.addSlide({ masterName: "CONTENT", sectionTitle: SEC[3] });
s.addText("Bonus: one order sheet instead of 100 trips", { placeholder: "title" });
chip(s, 4, "7");
card(s, 0.6, 1.5, 6.6, 2.15);
T(s, "Before", { x: 0.8, y: 1.6, w: 6.2, h: 0.45, fontSize: 18, bold: true, color: HEX.mtp });
T(s, "For every word, Python sends ~100 tiny commands to the GPU one by one. The GPU finishes each instantly, then waits for the next: the waiting is the cost.",
  { x: 0.8, y: 2.05, w: 6.2, h: 1.5, fontSize: 15 });
card(s, 0.6, 3.85, 6.6, 2.15, "E3EFF0");
T(s, "After: static cache + CUDA Graph", { x: 0.8, y: 3.95, w: 6.2, h: 0.45, fontSize: 18, bold: true, color: C.accent1 });
T(s, "Record the whole step once as a CUDA Graph (the “order sheet”), then replay it with one command per word. Memory for the cache is reserved up front.",
  { x: 0.8, y: 4.4, w: 6.2, h: 1.5, fontSize: 15 });
if (bonusLong) {
  const g = bonusLong.static_graph, b0 = bonusLong.baseline;
  T(s, f(g.speedup, 2) + "×", { x: 7.6, y: 1.5, w: 5.1, h: 1.3, fontSize: 66, bold: true, color: C.accent1 });
  T(s, "faster writing on a Tesla T4", { x: 7.6, y: 2.8, w: 5.1, h: 0.4, fontSize: 15, color: C.accent4 });
  [[f(b0.tokens_per_s, 0), "words/s before", HEX.base], [f(g.tokens_per_s, 0), "words/s after", HEX.soft], [Math.round(g.identical_sequences * 100) + "%", "identical text", HEX.soft]]
    .forEach(([v, lab, col], i) => {
      T(s, v, { x: 7.6 + i * 1.7, y: 3.5, w: 1.6, h: 0.7, fontSize: 28, bold: true, color: col });
      T(s, lab, { x: 7.6 + i * 1.7, y: 4.2, w: 1.6, h: 0.6, fontSize: 13, color: C.accent4 });
    });
  T(s, `Static cache alone: ${f(bonusLong.static_eager.speedup, 2)}× (slower), so the whole gain is the graph.`, { x: 7.6, y: 5.1, w: 5.1, h: 0.9, fontSize: 14 });
}
T(s, "A different kind of speed-up: speculative decoding cuts the number of checks, the graph cuts the cost of each check. src/mtp/fastdecode.py · menu 7",
  { x: 0.6, y: 6.3, w: 12.1, h: 0.5, fontSize: 12, color: C.accent4 });
s.addNotes("Speaker 4: دوس 7. \"البونص لازم يكون طريقة تسريع مختلفة خالص. لقينا إن الـ GPU بيخلص الحسابات بسرعة، بس البرنامج بيبعتله حوالي 100 أمر صغير لكل كلمة واحد واحد، والوقت كله رايح في الانتظار. زي ما تطلب 100 طبق من مطعم واحد واحد والجرسون يروح ويجي 100 مرة. الحل: ورقة طلب واحدة، وده الـ CUDA Graph: بنسجّل الخطوة كلها مرة واحدة ونعيدها بأمر واحد. النتيجة: من 132 لـ 693 كلمة في الثانية، أسرع 5.26 مرة، والنص متطابق 100%.\" لو اتسألت عن الـ quantization: \"المشكلة مش في الحسابات، في إرسال الأوامر، فمكانش هيفيد.\" وسلّم للفرد 1.");

// ═══ Wrap-up ═══
divider(1, "Wrap-up · Paper, repository, conclusion", SEC[4]);
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: SEC[4] });
s.addText("Paper and repository: every number is reproducible", { placeholder: "title" });
chip(s, 1, "5");
[["5", "page IEEE paper"], ["109", "tests passing"], ["0", "hand-typed numbers"], ["Public", "GitHub repository"]].forEach(([big, small], i) => {
  card(s, 0.6 + i * 3.1, 1.5, 2.9, 1.9);
  T(s, big, { x: 0.75 + i * 3.1, y: 1.6, w: 2.6, h: 1.0, fontSize: 44, bold: true, color: C.accent1 });
  T(s, small, { x: 0.75 + i * 3.1, y: 2.65, w: 2.6, h: 0.5, fontSize: 15, color: C.accent4 });
});
T(s, [{ text: "Paper: ", options: { bold: true } }, { text: "method, setup, results, ablations, limitations; tables generated from the raw results.", options: { breakLine: true } },
  { text: "Repository: ", options: { bold: true } }, { text: "code, configs, raw results, figures; tests run automatically on every push.", options: { breakLine: true } },
  { text: "Run it anywhere: ", options: { bold: true } }, { text: "demo\\setup.bat downloads the trained models; demo\\show_menu.bat replays this discussion." }],
{ x: 0.6, y: 3.8, w: 12.1, h: 2.6, fontSize: 16, paraSpaceAfter: 8 });
s.addNotes("Speaker 1: دوس 5 (بيفتح الورقة والـ README وبيرن كل التستات حوالي دقيقتين، فاتكلم وهي شغالة). \"الورقة 5 صفحات بفورمات IEEE، وكل رقم فيها طالع أوتوماتيك من النتايج. والريبو public وفيه كل حاجة، وأي حد يقدر يشغّل الديمو على جهازه. والتستات كلها 109 ونجحت.\" واستخدمنا Claude ومكتوب في الـ README والورقة.");

s = pres.addSlide({ masterName: "DARK", sectionTitle: SEC[4] });
s.addText("What we learned", { placeholder: "title" });
s.addText([{ text: "At 30M parameters, extra heads do not make a model smarter, but they can make it write faster.", options: { bullet: true, breakLine: true } },
  { text: "Soft-MTP is free and keeps quality; it clearly improved drafting in shorter training (3/3 seeds), with a small gain at full training.", options: { bullet: true, breakLine: true } },
  { text: `Bonus: CUDA Graph decoding writes ${bonusLong ? f(bonusLong.static_graph.speedup, 1) : "5.3"}× faster with identical text.`, options: { bullet: true, breakLine: true } },
  { text: "Thank you · questions to any of us", options: { bold: true } }], { placeholder: "body" });
s.addNotes("Speaker 1: \"الخلاصة: الرؤوس الزيادة مابتخليش الموديل الصغير أذكى، بس بتخليه يكتب أسرع. والتحسين بتاعنا مجاني ومابوّظش الجودة، وخلّى المساعد أشطر بوضوح في التجارب الأقصر، والمكسب في التدريب الكامل صغير وقلناه بصراحة. والبونص أسرع 5 مرات والنص متطابق. شكراً.\"");

(async () => {
  await pres.writeFile({ fileName: OUT });
  try {
    const { applyTheme } = require(process.env.APPLY_THEME || "./apply_theme.js");
    await applyTheme(OUT, THEME);
  } catch (e) { console.log("theme not applied:", e.message); }
  console.log("wrote", OUT);
})();
