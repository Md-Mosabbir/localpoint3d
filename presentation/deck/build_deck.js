// Builds the final demo deck: presentation/LocalPoint3D_final_demo.pptx
//
//   python3 presentation/deck/make_assets.py      (crops the figures into presentation/deck/assets/)
//   npm install pptxgenjs                          (once, anywhere on NODE_PATH)
//   node presentation/deck/build_deck.js
//
// Every number on the slides comes from the repo: presentation/results_09_10.md,
// reports/2026-12-12_open_set_gate_saliency/report.md, reports/2026-11-28_finetune_head/report.md (section 12),
// reports/2026-11-07_far_ood/report.md. Fonts: Cambria (titles) + Calibri (text), both ship with Office on Windows.

const path = require("path");
const pptxgen = require("pptxgenjs");

const ASSETS = path.join(__dirname, "assets");
const OUT = path.join(__dirname, "..", "LocalPoint3D_final_demo.pptx");
const img = (name) => path.join(ASSETS, name);

// Palette: warm white page, white cards, one blue for "our system", orange for "goes wrong", grey for "old".
const BG = "FBF9F4";
const CARD = "FFFFFF";
const INK = "2B2A28";
const MUTED = "6B6862";
const LINE = "E4E0D8";
const BLUE = "2A7AD6";
const BLUE_SOFT = "E3EEFB";
const ORANGE = "E0622F";
const ORANGE_SOFT = "FCE9E0";
const GREY = "BAB9B4";
const YELLOW_SOFT = "FFF4D2";
const HEAD = "Cambria";
const BODY = "Calibri";

const pres = new pptxgen();
pres.layout = "LAYOUT_16x9"; // 10 x 5.625 in
pres.title = "LocalPoint3D: final demo";
pres.author = "Shahedul Islam Shikder, Fahim Muntasir, Md Mosabbir";
pres.theme = { headFontFace: HEAD, bodyFontFace: BODY };

pres.defineSlideMaster({
  title: "TITLE",
  background: { color: BG },
  objects: [],
});
pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: BG },
  objects: [
    {
      placeholder: {
        options: {
          name: "title", type: "title", x: 0.5, y: 0.28, w: 9.0, h: 0.72,
          fontFace: HEAD, fontSize: 28, bold: true, color: INK, align: "left", valign: "middle", margin: 0,
        },
        text: "",
      },
    },
  ],
  slideNumber: { x: 9.1, y: 5.22, w: 0.5, h: 0.25, fontFace: BODY, fontSize: 10, color: MUTED, align: "right" },
});

// ---------- small helpers ----------

// Only the placeholder slide draws a box; everything else sits straight on the page.
function card(slide, x, y, w, h, opts = {}) {
  if (!opts.dashed) return;
  slide.addShape(pres.shapes.RECTANGLE, {
    x, y, w, h, fill: { color: BG }, line: { color: MUTED, width: 1.25, dashType: "dash" },
    objectName: opts.name || "placeholder box",
  });
}

function text(slide, str, x, y, w, h, opts = {}) {
  slide.addText(str, {
    x, y, w, h, isTextBox: true, margin: 0,
    fontFace: opts.head ? HEAD : BODY, fontSize: opts.size || 16, color: opts.color || INK,
    bold: !!opts.bold, italic: !!opts.italic, align: opts.align || "left", valign: opts.valign || "top",
    paraSpaceAfter: opts.paraSpaceAfter || 0, objectName: opts.name,
  });
}

function bullets(slide, items, x, y, w, h, size = 16) {
  slide.addText(
    items.map((t, i) => ({
      text: t,
      options: { bullet: { indent: 14 }, breakLine: i < items.length - 1 },
    })),
    { x, y, w, h, isTextBox: true, margin: 0, fontFace: BODY, fontSize: size, color: INK, valign: "top", paraSpaceAfter: 8 }
  );
}

function picture(slide, file, x, y, w, h, alt) {
  slide.addImage({ path: img(file), x, y, w, h, altText: alt });
}

// Fit a picture of known pixel size inside a box, centred.
function pictureFit(slide, file, px, py, x, y, w, h, alt) {
  const scale = Math.min(w / px, h / py);
  const pw = px * scale, ph = py * scale;
  picture(slide, file, x + (w - pw) / 2, y + (h - ph) / 2, pw, ph, alt);
}

function contentSlide(title, section) {
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: section });
  s.addText(title, { placeholder: "title" });
  return s;
}

// ---------- 1. Title ----------
pres.addSection({ title: "Problem statement" });
{
  const s = pres.addSlide({ masterName: "TITLE", sectionTitle: "Problem statement" });
  text(s, "LocalPoint3D", 0.6, 0.55, 8.8, 0.8, { head: true, size: 44, bold: true });
  text(s, "Can 3D AI recognise objects from Bangladesh?", 0.6, 1.38, 8.8, 0.5, { size: 22, color: MUTED });
  text(s, "Shahedul Islam Shikder  ·  Fahim Muntasir  ·  Md Mosabbir", 0.6, 2.0, 8.8, 0.35, { size: 16 });
  text(s, "CSE299 final demo  ·  13 December 2026", 0.6, 2.36, 8.8, 0.3, { size: 14, color: MUTED });

  // Gallery of our own scans.
  card(s, 0.6, 3.0, 8.8, 2.2, { name: "scan gallery" });
  const scans = [
    ["scan_tubewell.png", 108, 233, "tubewell"],
    ["scan_rickshaw.png", 221, 212, "rickshaw"],
    ["scan_muura.png", 184, 233, "muura"],
    ["scan_bodna.png", 226, 218, "bodna"],
    ["scan_hurricane_lamp.png", 133, 233, "hurricane lamp"],
  ];
  const slotW = 8.8 / scans.length;
  scans.forEach(([f, pw, ph, name], i) => {
    const x = 0.6 + i * slotW;
    pictureFit(s, f, pw, ph, x + 0.2, 3.12, slotW - 0.4, 1.5, `Point cloud of our iPhone scan of a ${name}`);
    text(s, name, x, 4.7, slotW, 0.3, { size: 14, align: "center", color: MUTED });
  });
  s.addNotes(
    "Target time: 0:15 (running total 0:15)\n\n" +
      "Hi, we are Shahedul, Fahim and Mosabbir. Our project is LocalPoint3D. " +
      "The question is simple: can today's 3D AI models recognise objects you see every day in Bangladesh? " +
      "Everything you see in this deck is from our own iPhone scans."
  );
}

// ---------- 2. Problem ----------
{
  const s = contentSlide("PointLLM knows a chair, not a tubewell", "Problem statement");
  text(
    s,
    "3D AI learns from Western datasets (ModelNet40, ShapeNet, Objaverse). We asked PointLLM 7B to name our scans, picking from four options.",
    0.5, 1.12, 9.0, 0.6, { size: 16, color: MUTED }
  );
  // Two stat cards
  card(s, 0.5, 2.0, 2.8, 2.9, { name: "everyday stat" });
  text(s, "18/20", 0.5, 2.25, 2.8, 1.0, { head: true, size: 54, bold: true, color: BLUE, align: "center" });
  text(s, "everyday objects named right (chairs, cups, keyboards)", 0.75, 3.35, 2.3, 1.1, { size: 16, align: "center" });

  card(s, 3.5, 2.0, 2.8, 2.9, { name: "local stat" });
  text(s, "0/22", 3.5, 2.25, 2.8, 1.0, { head: true, size: 54, bold: true, color: ORANGE, align: "center" });
  text(s, "Bangladeshi objects named right (pots, stools, rickshaw, tubewell)", 3.75, 3.35, 2.3, 1.1, { size: 16, align: "center" });

  // Tubewell example
  card(s, 6.5, 2.0, 3.0, 2.9, { name: "tubewell example" });
  pictureFit(s, "scan_tubewell.png", 108, 233, 6.6, 2.1, 1.1, 2.0, "Point cloud of our tubewell scan");
  text(s, "Our tubewell scan.", 7.75, 2.25, 1.6, 0.6, { size: 14, color: MUTED });
  text(s, "PointLLM: “This is a 3D model of a toy gun.”", 7.75, 2.85, 1.6, 1.4, { size: 16, italic: true });
  text(s, "A 2D CLIP model on pictures of our scans did no better: it never matched a local name.", 0.5, 5.0, 8.4, 0.35, { size: 14, color: MUTED });
  s.addNotes(
    "Target time: 0:45 (running total 1:00)\n\n" +
      "3D AI models are trained mostly on Western datasets like ModelNet40, ShapeNet and Objaverse. " +
      "We took PointLLM, a 7-billion-parameter model that reads point clouds and answers in words, and gave it a fair multiple-choice test on our own scans. " +
      "It named 18 of 20 everyday objects, but 0 of 22 Bangladeshi objects. " +
      "Our tubewell became 'a toy gun'. It takes what it doesn't know and maps it onto something familiar. " +
      "We also tried a 2D CLIP model on pictures rendered from the scans. It could match a good English description, like floor stool for a piri, but never a local name like bodna or rehal. " +
      "So our problem: make a 3D model recognise local objects, without breaking what it already knows.\n\n" +
      "Source: reports/2026-11-07_far_ood/report.md (everyday 18/20, near 0/14, far 0/8); toy gun answer in results/demo_answers/demo_answers.csv; CLIP in journal/04_clip_zero_shot.md."
  );
}

// ---------- 3. Approach ----------
pres.addSection({ title: "Approach" });
{
  const s = contentSlide("Keep PointLLM, add a small head and a gate", "Approach");
  // Flow diagram, left to right, then a yes/no split.
  const boxY = 1.75, boxH = 1.0;
  const steps = [
    { x: 0.5, w: 1.55, label: "iPhone scan\n8,192 points", fill: CARD },
    { x: 2.35, w: 1.85, label: "PointLLM's 3D encoder\n(frozen)", fill: CARD },
    { x: 4.5, w: 1.55, label: "fingerprint\n384 numbers", fill: CARD },
    { x: 6.35, w: 1.4, label: "gate:\nis it ours?", fill: YELLOW_SOFT, bold: true },
  ];
  steps.forEach((b) => {
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, {
      x: b.x, y: boxY, w: b.w, h: boxH, rectRadius: 0.08, fill: { color: b.fill },
      line: { color: "8A867E", width: 1 }, objectName: "step box",
    });
    s.addText(b.label, {
      x: b.x, y: boxY, w: b.w, h: boxH, isTextBox: true, margin: 0.04, fontFace: BODY, fontSize: 15,
      color: INK, bold: !!b.bold, align: "center", valign: "middle",
    });
  });
  for (let i = 0; i < steps.length - 1; i++) {
    const a = steps[i], b = steps[i + 1];
    s.addShape(pres.shapes.LINE, {
      x: a.x + a.w + 0.03, y: boxY + boxH / 2, w: b.x - (a.x + a.w) - 0.06, h: 0,
      line: { color: "8A867E", width: 1.5, endArrowType: "triangle" }, objectName: "arrow",
    });
  }
  // yes / no outcomes
  const gx = 6.35 + 1.4;
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, {
    x: 8.05, y: 1.1, w: 1.45, h: 0.95, rectRadius: 0.08, fill: { color: BLUE_SOFT }, line: { color: BLUE, width: 1.25 },
    objectName: "head box",
  });
  s.addText("our head names\n1 of 14 local objects", {
    x: 8.05, y: 1.1, w: 1.45, h: 0.95, isTextBox: true, margin: 0.04, fontFace: BODY, fontSize: 13, color: INK,
    align: "center", valign: "middle",
  });
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, {
    x: 8.05, y: 2.5, w: 1.45, h: 0.95, rectRadius: 0.08, fill: { color: ORANGE_SOFT }, line: { color: ORANGE, width: 1.25 },
    objectName: "pointllm box",
  });
  s.addText("PointLLM answers in words", {
    x: 8.05, y: 2.5, w: 1.45, h: 0.95, isTextBox: true, margin: 0.04, fontFace: BODY, fontSize: 13, color: INK,
    align: "center", valign: "middle",
  });
  s.addShape(pres.shapes.LINE, { x: gx + 0.03, y: 1.58, w: 0.27, h: 0.5, flipV: true, line: { color: BLUE, width: 1.5, endArrowType: "triangle" }, objectName: "yes arrow" });
  s.addShape(pres.shapes.LINE, { x: gx + 0.03, y: 2.42, w: 0.27, h: 0.5, line: { color: ORANGE, width: 1.5, endArrowType: "triangle" }, objectName: "no arrow" });
  text(s, "yes", 7.55, 1.32, 0.45, 0.25, { size: 12, bold: true, color: BLUE });
  text(s, "no", 7.6, 2.98, 0.45, 0.25, { size: 12, bold: true, color: ORANGE });

  // Two short points under the diagram
  card(s, 0.5, 3.75, 4.35, 1.35, { name: "why a head" });
  text(s, "Why only a small head", 0.7, 3.88, 4.0, 0.3, { size: 16, bold: true });
  text(s, "Training all 7 billion weights needs 85+ GB of GPU memory; Kaggle's free T4 has 16 GB. The head has about 100k weights.", 0.7, 4.22, 4.0, 0.85, { size: 14, color: MUTED });
  card(s, 5.15, 3.75, 4.35, 1.35, { name: "why a gate" });
  text(s, "Why a gate", 5.35, 3.88, 4.0, 0.3, { size: 16, bold: true });
  text(s, "The head only knows our 14 names. Anything else must go back to PointLLM, so nothing it already knew is lost.", 5.35, 4.22, 4.0, 0.85, { size: 14, color: MUTED });
  s.addNotes(
    "Target time: 0:45 (running total 1:45)\n\n" +
      "Our method: we keep PointLLM exactly as it is. Its 3D encoder, Point-BERT, turns a scan into a fingerprint of 384 numbers. " +
      "On top of that fingerprint we train a small classifier head, one per group, that knows our 14 local objects. " +
      "We don't retrain the whole model: that would need more than 85 GB of GPU memory, and we have a free 16 GB T4 on Kaggle. " +
      "Because the head can only say one of 14 names, we put a gate in front: is this one of our objects? If yes, the head names it. If not, PointLLM answers in its own words, so nothing it already knew is lost.\n\n" +
      "Source: reports/2026-11-28_finetune_head/report.md sections 2 and 4.2; reports/2026-12-12_open_set_gate_saliency figure 1."
  );
}

// ---------- 4. Data, tools and setup ----------
pres.addSection({ title: "Data, tools and setup" });
{
  const s = contentSlide("Trained on web photos, tested on our own scans", "Data, tools and setup");
  card(s, 0.5, 1.15, 4.2, 3.95, { name: "synthetic vs real picture" });
  pictureFit(s, "synthetic_vs_real.png", 1200, 775, 0.6, 1.25, 4.0, 3.45, "Synthetic training clouds made from web photos next to our real scans of a tubewell and a thela gari");
  text(s, "Left: made from web photos. Right: our scan.", 0.65, 4.72, 3.9, 0.3, { size: 12, color: MUTED });

  const rx = 4.95, rw = 4.55;
  text(s, "Training", rx, 1.15, rw, 0.3, { size: 16, bold: true, color: BLUE });
  text(s, "Web photos → TripoSR (one photo to a 3D model) → cleaned in Blender. 433 training + 109 validation models, 14 classes. No real scan is ever used for training.", rx, 1.47, rw, 0.95, { size: 14 });
  text(s, "Testing: real iPhone scans", rx, 2.5, rw, 0.3, { size: 16, bold: true, color: BLUE });
  text(s, "Each scan is a different object. 30 of our classes · 17 everyday (chair, cup, keyboard, table) · 28 unseen (clay plate and cup, wooden bench, clay jug)", rx, 2.82, rw, 0.8, { size: 14 });
  text(s, "Tools", rx, 3.7, rw, 0.3, { size: 16, bold: true, color: BLUE });
  text(s, "Scaniverse on iPhone · Blender · TripoSR · PointLLM 7B v1.2 · PyTorch · Kaggle (2× T4 GPU) · Next.js demo app", rx, 4.02, rw, 0.8, { size: 14 });
  s.addNotes(
    "Target time: 0:45 (running total 2:30)\n\n" +
      "Training data: we downloaded web photos of each object, turned each photo into a 3D model with TripoSR, and cleaned the models by hand in Blender. " +
      "We first tried RGB2Point, but its released model only knows chairs, airplanes and cars, so every object came out chair-shaped. " +
      "TripoSR gave us 433 training and 109 validation models across 14 classes: 7 'near' household objects like bodna, kula and muura, and 7 'far' objects like rickshaw, van and tubewell. " +
      "Our own scans are only ever used for testing. Every scan is a different physical object. " +
      "Three test sets: 30 scans of our classes, 17 everyday objects, and 28 unseen objects the model was never taught. " +
      "Scanning was Scaniverse on an iPhone, GPU work ran on Kaggle, and the demo app is in Next.js.\n\n" +
      "Source: reports/2026-11-28_finetune_head/report.md section 3 (train/val counts summed from the table); reports/2026-12-12_open_set_gate_saliency section 3; RGB2Point in journal/06_rgb2point_web_images.md."
  );
}

// ---------- 5. Experiment 1: the head ----------
pres.addSection({ title: "Experiments and results" });
{
  const s = contentSlide("Teaching it our objects: 27 of 30 real scans", "Experiments and results");
  text(s, "Evaluation: top-1 answer on real scans never used in training, with near or far given.", 0.5, 1.1, 9.0, 0.35, { size: 14, color: MUTED });

  card(s, 0.5, 1.6, 3.0, 3.5, { name: "headline stat" });
  text(s, "27/30", 0.5, 1.85, 3.0, 1.0, { head: true, size: 54, bold: true, color: BLUE, align: "center" });
  text(s, "real scans named right\n(95\u00A0% range 74–97\u00A0%)", 0.7, 2.95, 2.6, 0.75, { size: 16, align: "center" });
  text(s, "far objects 16/17\nnear objects 11/13", 0.7, 3.85, 2.6, 0.75, { size: 14, align: "center", color: MUTED });

  // Bar comparison drawn with shapes so each bar can carry its own count.
  card(s, 3.75, 1.6, 5.75, 3.5, { name: "baseline bars" });
  text(s, "Same 30 scans, other methods", 3.95, 1.72, 5.3, 0.3, { size: 16, bold: true });
  const rows = [
    ["Our head on the fingerprint", 27, BLUE],
    ["kNN on the same fingerprint", 26, "7FAEE6"],
    ["6 shape numbers + head", 16, GREY],
    ["Most common class", 3, GREY],
  ];
  const labelW = 2.4, barX = 3.95 + labelW + 0.1, barMax = 2.6;
  rows.forEach(([label, k, color], i) => {
    const y = 2.15 + i * 0.62;
    text(s, label, 3.95, y, labelW, 0.45, { size: 14, valign: "middle" });
    s.addShape(pres.shapes.RECTANGLE, { x: barX, y: y + 0.07, w: Math.max(barMax * (k / 30), 0.05), h: 0.32, fill: { color }, line: { color, width: 0 }, objectName: "bar" });
    text(s, `${k}/30`, barX + barMax * (k / 30) + 0.08, y, 0.7, 0.45, { size: 14, bold: true, valign: "middle" });
  });
  text(s, "The encoder's fingerprint already separates our objects.", 3.95, 4.7, 5.3, 0.3, { size: 14, color: MUTED });
  s.addNotes(
    "Target time: 0:40 (running total 3:10)\n\n" +
      "Experiment 1: does the head recognise our real scans? We score the top answer on 30 real scans the model never trained on. " +
      "Here we tell it whether the object is near or far. It names 27 of 30, with a 95 percent range of 74 to 97 percent. Far objects 16 of 17, near objects 11 of 13. " +
      "Before, PointLLM got 0 of 22. " +
      "Key observation: a simple nearest-neighbour search on the same fingerprints already gets 26, while six simple shape numbers get only 16. So the knowledge was already inside PointLLM's encoder; we just had to read it out. " +
      "This was the easy part.\n\n" +
      "Source: reports/2026-11-28_finetune_head/report.md section 12 and results/finetune_head/head_test_predictions_lr1e-4_43scans_2026-11-28.csv without the 13 hari scans (27/30, kNN 26/30, shape numbers 16/30; most common training class 1/17 + 2/13 = 3/30)."
  );
}

// ---------- 6. Experiment 2: no answer for "not ours" ----------
{
  const s = contentSlide("The hard part: knowing when it is not ours", "Experiments and results");
  // Left: chair example
  card(s, 0.5, 1.15, 3.6, 3.95, { name: "chair example" });
  pictureFit(s, "scan_chair.png", 210, 233, 0.7, 1.4, 1.5, 1.95, "Point cloud of an everyday office chair scan");
  text(s, "Our head alone, shown a chair:", 2.3, 1.55, 1.7, 0.6, { size: 14, color: MUTED });
  text(s, "“rickshaw,\n71\u00A0% sure”", 2.3, 2.2, 1.7, 0.7, { size: 18, bold: true, color: ORANGE });
  text(s, "A keyboard becomes a rehal (78\u00A0%). The head always picks one of its own names, so it gets 0/17 everyday objects.", 0.7, 3.65, 3.2, 1.3, { size: 14 });

  // Right: old gate result
  card(s, 4.35, 1.15, 5.15, 3.95, { name: "old gate" });
  text(s, "First gate: line drawn on the synthetic models", 4.55, 1.3, 4.8, 0.35, { size: 16, bold: true });
  text(s, "17/17", 4.55, 1.95, 2.3, 0.75, { head: true, size: 40, bold: true, color: BLUE, align: "center" });
  text(s, "everyday objects sent back to PointLLM: it still names 10/17", 4.6, 2.75, 2.2, 0.9, { size: 14, align: "center" });
  text(s, "11/30", 7.05, 1.95, 2.3, 0.75, { head: true, size: 40, bold: true, color: ORANGE, align: "center" });
  text(s, "of our own scans answered right; the head alone gets 24/30", 7.1, 2.75, 2.2, 0.9, { size: 14, align: "center" });
  text(s, "Safe but far too strict: it turned away 19 of our 30 scans. Real scans sit farther from the synthetic models than the synthetic models sit from each other.", 4.55, 3.95, 4.8, 1.0, { size: 14, color: MUTED });
  s.addNotes(
    "Target time: 0:45 (running total 3:55)\n\n" +
      "But a real user will also point the phone at a chair. Our head has no answer for 'none of these': it called a chair a rickshaw with 71 percent confidence, and a keyboard a rehal. So high confidence does not mean 'one of ours'. " +
      "Our first gate measured how far a scan's fingerprint is from the synthetic training models, with the line drawn on synthetic data. " +
      "It is safe: all 17 everyday objects go back to PointLLM, which still names 10 of them. PointLLM was never changed, so nothing was forgotten. " +
      "But it is far too strict: it also turned away 19 of our 30 scans, so the system only gets 11 of 30. " +
      "(If asked why the head gets 24 and not 27 here: in this test the system also has to choose near or far by itself, and 5 of the 6 misses picked the wrong group.)\n\n" +
      "Source: reports/2026-12-12_open_set_gate_saliency section 4; results/known_objects/known_objects_2026-12-11_1806/local_per_scan.csv (hari left out: 30 scans, head 24, system 11)."
  );
}

// ---------- 7. Fix: real scans as references ----------
{
  const s = contentSlide("Real scans as references fix our side", "Experiments and results");
  card(s, 0.5, 1.15, 6.55, 3.95, { name: "gate trade-off chart" });
  // Grouped bars drawn with shapes (same numbers as presentation/figures/slide_gate_tradeoff.png).
  const legend = [["old gate (line drawn on synthetic models)", GREY], ["new gate (real scans as references)", BLUE]];
  legend.forEach(([label, color], i) => {
    const lx = 0.75 + i * 3.25;
    s.addShape(pres.shapes.RECTANGLE, { x: lx, y: 1.36, w: 0.22, h: 0.16, fill: { color }, line: { color, width: 0 }, objectName: "legend key" });
    text(s, label, lx + 0.3, 1.28, 2.9, 0.3, { size: 12, color: MUTED, valign: "middle" });
  });
  const base = 4.25, full = 2.25; // baseline y and height of 100\u00A0%
  const groups = [
    { label: "our 30 scans\nanswered right", old: [11, 30], neu: [22, 30], best: 24 / 30, bestLabel: "best possible 24" },
    { label: "17 everyday objects\nanswered right", old: [10, 17], neu: [10, 17] },
    { label: "28 unseen objects\nflagged 'not ours'", old: [19, 28], neu: [14, 28] },
  ];
  s.addShape(pres.shapes.LINE, { x: 0.75, y: base, w: 6.05, h: 0, line: { color: "8A867E", width: 1 }, objectName: "baseline" });
  groups.forEach((g, i) => {
    const gx = 0.8 + i * 2.02, bw = 0.72;
    [[g.old, GREY, gx + 0.25], [g.neu, BLUE, gx + 0.25 + bw + 0.06]].forEach(([[k, n], color, bx]) => {
      const h = full * (k / n);
      s.addShape(pres.shapes.RECTANGLE, { x: bx, y: base - h, w: bw, h, fill: { color }, line: { color, width: 0 }, objectName: "bar" });
      text(s, `${k}/${n}`, bx - 0.1, base - h + 0.06, bw + 0.2, 0.3, { size: 14, bold: true, align: "center", color: color === BLUE ? "FFFFFF" : INK });
    });
    if (g.best) {
      const by = base - full * g.best;
      s.addShape(pres.shapes.LINE, { x: gx + 0.15, y: by, w: 2 * bw + 0.26, h: 0, line: { color: INK, width: 1, dashType: "sysDot" }, objectName: "best possible line" });
      text(s, g.bestLabel, gx + 0.05, by - 0.28, 1.9, 0.25, { size: 11, color: MUTED, align: "center" });
    }
    text(s, g.label, gx, base + 0.08, 2.0, 0.55, { size: 13, align: "center", color: INK });
  });

  const cx = 7.3, cw = 2.2;
  text(s, "11 → 22", cx, 1.2, cw, 0.6, { head: true, size: 32, bold: true, color: BLUE });
  text(s, "of our 30 scans answered right (best possible 24)", cx, 1.8, cw, 0.65, { size: 14 });
  text(s, "0.82 → 0.96", cx, 2.55, cw, 0.6, { head: true, size: 32, bold: true, color: BLUE });
  text(s, "AUROC, ours vs everyday", cx, 3.15, cw, 0.35, { size: 14 });
  text(s, "Everyday stays at 10/17, the best possible. Checked with 5-fold cross-validation, repeated 20 times.", cx, 3.65, cw, 1.2, { size: 14, color: MUTED });
  s.addNotes(
    "Target time: 0:50 (running total 4:45)\n\n" +
      "The fix, done on a laptop CPU with no new GPU run: we add our real local scans to the gate's references. " +
      "A new scan of a class we know lands near our other real scans of that class, even when it is far from the synthetic models. " +
      "To keep it honest we used 5-fold cross-validation repeated 20 times, so a scan is never judged by a gate built with it. " +
      "Result: the system now answers 22 of our 30 scans right, where the best possible is 24, and everyday objects stay at 10 of 17. The AUROC goes from 0.82 to 0.96. " +
      "Just redrawing the line on the old score did not work: it only trades our scans for everyday ones. " +
      "But look at the right-hand bars: the new gate flags fewer unseen objects. That's the next slide.\n\n" +
      "Source: results/gate_recalibration/summary.csv; reports/2026-12-12_open_set_gate_saliency section 5."
  );
}

// ---------- 8. Unseen look-alikes ----------
{
  const s = contentSlide("Look-alikes still get through", "Experiments and results");
  text(s, "28 real scans of objects nobody taught the system, never used to draw the gate's line.", 0.5, 1.1, 9.0, 0.35, { size: 14, color: MUTED });
  const hdr = (t) => ({ text: t, options: { bold: true, fill: { color: "F1EEE7" }, color: INK } });
  const cell = (t, o = {}) => ({ text: t, options: o });
  const hot = { color: ORANGE, bold: true };
  const rows = [
    [hdr("Object"), hdr("PointLLM alone says"), hdr("Our head is forced to say"), hdr("Old gate rejects"), hdr("New gate rejects")],
    [cell("hari (clay plate), 13"), cell("“a flat, circular disc”"), cell("kula or patil"), cell("5/13"), cell("4/13")],
    [cell("matir cup (clay cup), 11"), cell("“a cup shaped like a mug”"), cell("rehal or patil"), cell("11/11"), cell("10/11")],
    [cell("wooden bench, 3", hot), cell("“a gray, rectangular bench”"), cell("thela gari, 3/3", hot), cell("3/3"), cell("0/3", hot)],
    [cell("matir jug (clay jug), 1"), cell("“a cartoon-style ornament”"), cell("bodna (96\u00A0%)"), cell("0/1"), cell("0/1")],
    [cell("Total", { bold: true }), cell(""), cell(""), cell("19/28", { bold: true }), cell("14/28", { bold: true })],
  ];
  s.addTable(rows, {
    x: 0.5, y: 1.55, w: 9.0, colW: [2.15, 2.45, 2.0, 1.2, 1.2],
    fontFace: BODY, fontSize: 14, color: INK, valign: "middle", margin: [0.04, 0.08, 0.04, 0.08],
    border: { type: "solid", color: LINE, pt: 0.75 }, fill: { color: CARD }, rowH: 0.42,
  });
  text(s, "The old gate's 19/28 only looks better because it rejects almost everything, including 19 of our 30 scans. The bench looks more like our thela gari scans than our own scans look like their class.", 0.5, 4.3, 9.0, 0.8, { size: 14, color: MUTED });
  s.addNotes(
    "Target time: 0:40 (running total 5:25)\n\n" +
      "Then we tested 28 scans of objects nobody taught the system: clay plates, clay cups, a wooden bench and a clay jug. These were never used to draw the gate's line, so this is the clean test. " +
      "The new gate catches 14 of 28. The old one caught 19, but only because it rejects almost everything, including most of our own scans. " +
      "The clay cup is easy: rejected 10 of 11. The wooden bench is the failure: it gets in 3 out of 3 times and our head calls it a thela gari. A bench is a flat platform on legs, so is a thela gari. " +
      "Notice PointLLM on its own is often sensible: it calls the cup a cup and the bench a bench. That's why sending unknown objects back to PointLLM matters. " +
      "Lesson: a gate is only as good as its 'not ours' examples, and look-alikes are the hard ones.\n\n" +
      "Source: presentation/figures/slide_unseen_table.png and presentation/results_09_10.md; reports/2026-12-12_open_set_gate_saliency section 6."
  );
}

// ---------- 9. Saliency ----------
{
  const s = contentSlide("On a rickshaw, the head looks at the hood", "Experiments and results");
  card(s, 0.5, 1.1, 9.0, 3.55, { name: "saliency figure" });
  pictureFit(s, "saliency_rickshaw.png", 1999, 848, 0.65, 1.15, 8.7, 3.45, "Occlusion saliency on our rickshaw scan: the hood and canopy region lowers the head's confidence most when removed");
  text(s, "We cut out 1 of 16 regions at a time and watch the head's confidence (96\u00A0%). The hood matters most, but the biggest single drop is only 7 points: the evidence is spread over the whole shape. One scan, so a hint, not proof.", 0.5, 4.72, 9.0, 0.6, { size: 14, color: MUTED });
  s.addNotes(
    "Target time: 0:30 (running total 5:55). Cut this slide first if you are over time.\n\n" +
      "We also asked where the head looks. We cut the rickshaw scan into 16 regions, remove one at a time, and watch the confidence. Red means removing it hurts. " +
      "The hood and canopy matter most, so it uses real parts of the rickshaw, not scan noise. But the biggest drop is only 7 points, so it spreads its evidence over the whole shape. " +
      "Removing the important regions first hurts a bit more than random order, which matches the published method, but it is one scan, so it is a hint, not proof.\n\n" +
      "Do not show the thela gari saliency map: the head got that scan wrong. There is no CNG saliency because we have no real CNG scan.\n\n" +
      "Source: reports/2026-12-12_open_set_gate_saliency section 7."
  );
}

// ---------- 10. Placeholder: embedding map ----------
{
  const s = contentSlide("Embedding map: where each scan lands", "Experiments and results");
  card(s, 0.5, 1.15, 9.0, 3.95, { name: "placeholder", dashed: true, fill: "FFFDF9", noShadow: true });
  text(s, "PLACEHOLDER: fill on Saturday night or delete this slide", 0.8, 1.45, 8.4, 0.45, { size: 20, bold: true, color: ORANGE });
  text(
    s,
    "Planned figure: every fingerprint on a 2D map, coloured by group: synthetic training models, our real scans, everyday objects and unseen objects. Point out that our real scans form their own clusters next to the synthetic ones, and that the wooden bench lands next to our thela gari scans.",
    0.8, 2.05, 8.4, 1.5, { size: 16 }
  );
  text(s, "After src/embedding_map.py has run, insert results/embedding_map/figures/slide_embedding_map.png here.", 0.8, 4.4, 8.4, 0.35, { size: 14, color: MUTED });
  s.addNotes(
    "Target time: 0:25 if filled (running total 6:20). DELETE THIS SLIDE if the figure is not ready; the total then drops to 7:15.\n\n" +
      "If filled: this map shows where each scan's fingerprint sits. Our real scans cluster next to each other, a bit away from the synthetic models, which is why a gate drawn on synthetic data was too strict. And the bench sits right next to our thela gari scans, which is why it slips through."
  );
}

// ---------- 11. Limitations ----------
pres.addSection({ title: "Limitations" });
{
  const s = contentSlide("Where our system fails", "Limitations");
  const items = [
    ["Look-alikes", "A bench passes as a thela gari 3/3; plates pass as kula or patil. The gate learned 'not ours' from only 4 everyday classes."],
    ["Small test sets", "30 local, 17 everyday, 28 unseen scans. The 22/30 is cross-validated on the same 47 scans it was tuned on; the 14/28 is the clean test."],
    ["Missing scans", "No real CNG or leguna scan yet. Hurricane lamp and sheel pata have one real scan each, so the new gate still rejects them."],
    ["Closed list of names", "The head knows 14 names only. The demo app replays answers computed beforehand on a GPU and still uses the old gate."],
  ];
  const pos = [[0.5, 1.15], [5.1, 1.15], [0.5, 3.15], [5.1, 3.15]];
  items.forEach(([h, b], i) => {
    const [x, y] = pos[i];
    card(s, x, y, 4.4, 1.85, { name: `limitation ${i + 1}` });
    text(s, h, x + 0.2, y + 0.15, 4.0, 0.35, { size: 18, bold: true, color: ORANGE });
    text(s, b, x + 0.2, y + 0.55, 4.0, 1.2, { size: 14 });
  });
  s.addNotes(
    "Target time: 0:40 (running total 7:00)\n\n" +
      "Where it fails. First, look-alikes: the bench passes as a thela gari, and plates pass as kula or patil, because the gate only saw four everyday classes as examples of 'not ours'. " +
      "Second, our test sets are small: 30, 17 and 28 scans. The 22 of 30 is cross-validated on the same scans the gate was tuned on, so it may be a little optimistic; the 14 of 28 on unseen objects is the clean number. " +
      "Third, missing scans: no real CNG or leguna, and two classes with only one real scan, which the new gate still rejects. " +
      "Fourth, the head only knows 14 names, and the web app replays results computed beforehand and still uses the old gate.\n\n" +
      "Source: reports/2026-12-12_open_set_gate_saliency sections 5 and 9; presentation/README.md (how the demo app works)."
  );
}

// ---------- 12. Conclusion and future work ----------
pres.addSection({ title: "Conclusion and future work" });
{
  const s = contentSlide("What we learned, and what comes next", "Conclusion and future work");
  card(s, 0.5, 1.15, 4.4, 3.65, { name: "conclusion" });
  text(s, "Conclusion", 0.7, 1.3, 4.0, 0.35, { size: 18, bold: true, color: BLUE });
  bullets(s, [
    "PointLLM misses local objects (0/22), but its encoder already tells them apart: a small head names 27/30.",
    "Knowing when an object is not ours is the hard part.",
    "A gate drawn on synthetic data fails on real scans; real scans as references fix it (11 → 22 of 30).",
  ], 0.7, 1.75, 4.0, 2.95, 15);

  card(s, 5.1, 1.15, 4.4, 3.65, { name: "future work" });
  text(s, "Future work", 5.3, 1.3, 4.0, 0.35, { size: 18, bold: true, color: BLUE });
  bullets(s, [
    "Scan more kinds of 'not ours', especially look-alikes such as flat or platform-shaped objects.",
    "Real CNG and leguna scans.",
    "Put the new gate into the web app.",
    "Teach PointLLM the names itself: train its point projector, or LoRA.",
  ], 5.3, 1.75, 4.0, 2.95, 15);
  text(s, "Demo app: localpoint3d.vercel.app", 0.5, 4.95, 9.0, 0.3, { size: 14, color: MUTED });
  s.addNotes(
    "Target time: 0:35 (running total 7:35 with the placeholder slide, 7:10 without it)\n\n" +
      "To conclude: PointLLM fails on local objects, but the knowledge is already in its encoder, and a small head trained only on web photos names 27 of 30 real scans. " +
      "The hard part is knowing when an object is not ours. A gate tuned on synthetic data turned away most of our real scans; using real scans as references brings the system from 11 to 22 of 30. " +
      "Next: scan more kinds of 'not ours', especially look-alikes; get real CNG and leguna scans; put the new gate into the web app; and teach PointLLM the names itself by training its point projector or with LoRA. " +
      "Thank you. The demo app is at localpoint3d.vercel.app.\n\n" +
      "Source: journal/08_known_unseen_and_next_steps.md (options after the demo); reports/2026-12-12_open_set_gate_saliency section 8."
  );
}

pres.writeFile({ fileName: OUT }).then((f) => console.log("wrote", f));
