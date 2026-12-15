// Builds the 8-minute Zoom deck: LocalPoint3D_zoom_presentation.pptx
//
//   python3 presentation/zoom_deck/make_assets.py
//   NODE_PATH=<folder with pptxgenjs, react-icons, react, react-dom, sharp> node presentation/zoom_deck/build_deck.js
//   (writes presentation/LocalPoint3D_zoom_presentation.pptx; pass another path to write elsewhere)
//
// Numbers come from: reports/2026-11-07_far_ood (18/20, 0/22), reports/2026-11-28_finetune_head (27/30, 74-97 %,
// baselines, 433 + 109 models, ~100 k weights, 85+ GB), presentation/results_09_10.md + results/gate_recalibration
// (11 -> 22 of 30, 10/17, AUROC 0.82 -> 0.96, unseen 14/28), results/embedding_map (0.59 / 0.78, 0.51 / 0.54 / 0.65).
// Speaker notes come from script_data.js.
//
// Look: bright warm white, one colour per character (head = coral, gate = green, PointLLM = indigo,
// scans = marigold), round icon badges for those characters, Arial throughout. No cards with shadows.

const path = require("path");
const React = require("react");
const ReactDOMServer = require("react-dom/server");
const sharp = require("sharp");
const pptxgen = require("pptxgenjs");
const gi = require("react-icons/gi");
const tb = require("react-icons/tb");
const SCRIPT = require("./script_data.js");

const OUT = process.argv[2] || path.join(__dirname, "..", "LocalPoint3D_zoom_presentation.pptx");
const A = (n) => path.join(__dirname, "assets", n);

const BG = "FFFCF7";
const INK = "1E1B18";
const MUTED = "6A625A";
const LINE = "E9E2D6";
const HEAD = "E0532B", HEAD_T = "FCE5DC";
const GATE = "0E8A5F", GATE_T = "DDF1E7";
const LLM = "3949A0", LLM_T = "E4E7F5";
const SCAN = "E3990F", SCAN_T = "FFF0CC";
const GREY = "A8A29A", GREY_T = "EFEBE4";
const FONT = "Arial";

async function iconPng(Icon, color = "FFFFFF", size = 256) {
  const svg = ReactDOMServer.renderToStaticMarkup(React.createElement(Icon, { color: "#" + color, size: String(size) }));
  const buf = await sharp(Buffer.from(svg)).png().toBuffer();
  return "image/png;base64," + buf.toString("base64");
}

(async () => {
  const ICON = {
    head: await iconPng(gi.GiBrain),
    gate: await iconPng(gi.GiGate),
    llm: await iconPng(tb.TbMessageChatbot),
    scan: await iconPng(tb.TbScan),
    finger: await iconPng(tb.TbFingerprint),
    photo: await iconPng(tb.TbPhotoScan),
    cube: await iconPng(tb.TbCube3dSphere),
    warn: await iconPng(tb.TbAlertTriangle),
    ruler: await iconPng(tb.TbRuler),
    box: await iconPng(tb.TbBox),
    target: await iconPng(tb.TbTarget),
    pin: await iconPng(tb.TbMapPin),
    db: await iconPng(tb.TbDatabase),
    cpu: await iconPng(tb.TbCpu),
  };

  const pres = new pptxgen();
  pres.layout = "LAYOUT_16x9"; // 10 x 5.625 in
  pres.title = "LocalPoint3D: final presentation";
  pres.author = "Md Mosabbir Hossain Khan, Shahedul Islam Shikder, Fahim Muntasir";
  pres.theme = { headFontFace: FONT, bodyFontFace: FONT };

  pres.defineSlideMaster({ title: "TITLE", background: { color: BG }, objects: [] });
  pres.defineSlideMaster({
    title: "CONTENT",
    background: { color: BG },
    objects: [
      {
        placeholder: {
          options: {
            name: "title", type: "title", x: 0.5, y: 0.32, w: 9.0, h: 0.7,
            fontFace: FONT, fontSize: 28, bold: true, color: INK, align: "left", valign: "middle", margin: 0,
          },
          text: "",
        },
      },
    ],
    slideNumber: { x: 9.0, y: 5.2, w: 0.5, h: 0.25, fontFace: FONT, fontSize: 10, color: MUTED, align: "right" },
  });

  // ---------- helpers ----------
  const T = (slide, text, o) => slide.addText(text, { fontFace: FONT, color: INK, margin: 0, isTextBox: true, valign: "top", ...o });
  const badge = (slide, kind, x, y, d, color) => {
    slide.addShape(pres.shapes.OVAL, { x, y, w: d, h: d, fill: { color }, line: { color, width: 0 } });
    const p = d * 0.22;
    slide.addImage({ data: ICON[kind], x: x + p, y: y + p, w: d - 2 * p, h: d - 2 * p });
  };
  const block = (slide, x, y, w, h, color, name) =>
    slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.12, fill: { color }, line: { color, width: 0 }, objectName: name });
  const arrow = (slide, x1, y1, x2, y2, color = GREY) =>
    slide.addShape(pres.shapes.LINE, {
      x: Math.min(x1, x2), y: Math.min(y1, y2), w: Math.abs(x2 - x1) || 0.001, h: Math.abs(y2 - y1) || 0.001,
      flipV: y2 < y1, line: { color, width: 2, endArrowType: "triangle" },
    });
  const notes = (slide, n) => {
    const s = SCRIPT.find((e) => e.slide === n);
    let start = 0;
    for (const e of SCRIPT) { if (e.slide === n) break; start += e.secs; }
    const mmss = (t) => `${Math.floor(t / 60)}:${String(t % 60).padStart(2, "0")}`;
    slide.addNotes(`${s.speaker}  ·  ${mmss(start)} to ${mmss(start + s.secs)} (${s.secs} s)\n\n${s.text}`);
  };
  const content = (title, n) => {
    const s = pres.addSlide({ masterName: "CONTENT" });
    s.addText(title, { placeholder: "title" });
    notes(s, n);
    return s;
  };

  // ---------- 1. Title ----------
  {
    const s = pres.addSlide({ masterName: "TITLE" });
    notes(s, 1);
    T(s, "LocalPoint3D", { x: 0.6, y: 1.05, w: 4.8, h: 0.9, fontSize: 44, bold: true });
    T(s, "Can 3D AI recognise objects from Bangladesh?", { x: 0.6, y: 1.95, w: 4.4, h: 0.9, fontSize: 20, color: MUTED });
    const names = [["Md Mosabbir Hossain Khan", HEAD], ["Shahedul Islam Shikder", GATE], ["Fahim Muntasir", LLM]];
    names.forEach(([n, c], i) => {
      s.addShape(pres.shapes.OVAL, { x: 0.6, y: 3.13 + i * 0.4, w: 0.16, h: 0.16, fill: { color: c }, line: { color: c, width: 0 } });
      T(s, n, { x: 0.88, y: 3.05 + i * 0.4, w: 4, h: 0.32, fontSize: 15, valign: "middle" });
    });
    T(s, "CSE299 final presentation  ·  December 2026", { x: 0.6, y: 4.65, w: 4.6, h: 0.3, fontSize: 12, color: MUTED });

    block(s, 5.45, 0.45, 4.1, 4.75, SCAN_T, "scan wall");
    const scans = [
      ["scan_tubewell.png", "tubewell", 104, 216],
      ["scan_rickshaw.png", "rickshaw", 219, 195],
      ["scan_thela_gari.png", "thela gari", 191, 212],
      ["scan_bodna.png", "bodna", 222, 201],
    ];
    scans.forEach(([f, label, pw, ph], i) => {
      const cx = 5.45 + 1.03 + (i % 2) * 2.05, cy = 0.75 + Math.floor(i / 2) * 2.2;
      const boxH = 1.55, boxW = 1.75;
      const k = Math.min(boxW / pw, boxH / ph);
      const w = pw * k, h = ph * k;
      s.addImage({ path: A(f), x: cx - w / 2, y: cy + (boxH - h) / 2, w, h, altText: `Our scan of a ${label}` });
      T(s, label, { x: cx - 0.9, y: cy + 1.62, w: 1.8, h: 0.3, fontSize: 13, bold: true, align: "center" });
    });
  }

  // ---------- 2. Problem ----------
  {
    const s = content("PointLLM knows a chair, not a tubewell", 2);
    T(s, "3D AI learns from Western datasets (ModelNet40, ShapeNet, Objaverse). We gave PointLLM 7B a multiple-choice test on our own scans: 4 options each, so guessing gets about 25\u00A0%.",
      { x: 0.5, y: 1.15, w: 5.2, h: 0.85, fontSize: 14, color: MUTED });
    T(s, "18/20", { x: 0.5, y: 2.1, w: 2.5, h: 1.0, fontSize: 60, bold: true, color: LLM });
    T(s, "everyday objects named right (chairs, cups, benches, keyboards)", { x: 0.5, y: 3.1, w: 2.3, h: 0.7, fontSize: 14 });
    T(s, "0/22", { x: 3.2, y: 2.1, w: 2.5, h: 1.0, fontSize: 60, bold: true, color: HEAD });
    T(s, "Bangladeshi objects named right (pots, stools, rickshaw, tubewell)", { x: 3.2, y: 3.1, w: 2.4, h: 0.7, fontSize: 14 });
    T(s, "A 2D CLIP model on pictures of the same scans never matched a local name either.",
      { x: 0.5, y: 4.2, w: 5.2, h: 0.6, fontSize: 14, color: MUTED });

    block(s, 6.2, 1.15, 3.3, 3.75, LLM_T, "tubewell panel");
    s.addImage({ path: A("scan_tubewell.png"), x: 6.55, y: 1.4, w: 104 * 0.0105, h: 216 * 0.0105, altText: "Our tubewell scan" });
    T(s, "our tubewell scan", { x: 6.4, y: 3.75, w: 1.6, h: 0.3, fontSize: 11, color: MUTED });
    badge(s, "llm", 7.9, 1.45, 0.55, LLM);
    T(s, "PointLLM:", { x: 7.9, y: 2.12, w: 1.5, h: 0.3, fontSize: 13, bold: true, color: LLM });
    T(s, "“This is a 3D model of a toy gun.”", { x: 7.9, y: 2.42, w: 1.5, h: 1.3, fontSize: 17, italic: true });
    T(s, "It maps what it doesn't know onto something familiar.", { x: 6.4, y: 4.1, w: 2.95, h: 0.6, fontSize: 12, color: MUTED });
  }

  // ---------- 3. Journey ----------
  {
    const s = content("How we got here", 3);
    const steps = [
      ["scan", SCAN, "Scan", "Scaniverse on iPhone. LiDAR and photo scans give the same overall shape."],
      ["llm", LLM, "Ask PointLLM", "0 of 22 local objects named. CLIP on 2D pictures: no better."],
      ["photo", GREY, "RGB2Point", "Web photo → points. It only knows chairs, planes and cars: everything came out chair-shaped."],
      ["cube", GATE, "TripoSR", "Web photo → a 3D model that looks like the object. This became our training data."],
    ];
    const x0 = 0.5, gap = 2.3, y = 1.35;
    s.addShape(pres.shapes.LINE, { x: x0 + 0.35, y: y + 0.35, w: gap * 3, h: 0, line: { color: LINE, width: 3 } });
    steps.forEach(([ic, c, head, body], i) => {
      const x = x0 + i * gap;
      badge(s, ic, x, y, 0.7, c);
      T(s, head, { x, y: y + 0.88, w: 2.05, h: 0.4, fontSize: 17, bold: true, color: c === GREY ? INK : c });
      T(s, body, { x, y: y + 1.3, w: 2.05, h: 1.25, fontSize: 13 });
    });
    block(s, 0.5, 4.05, 9.0, 0.85, GATE_T, "rule");
    T(s, [
      { text: "Our rule from then on: ", options: { bold: true, color: GATE } },
      { text: "train only on 3D models made from web photos, test only on real scans." },
    ], { x: 0.75, y: 4.05, w: 8.5, h: 0.85, fontSize: 16, valign: "middle" });
  }

  // ---------- 4. Data, tools, setup ----------
  {
    const s = content("Data, tools and setup", 4);
    // training
    T(s, "Training: 3D models from web photos", { x: 0.5, y: 1.15, w: 4.5, h: 0.35, fontSize: 16, bold: true, color: GATE });
    s.addImage({ path: A("synthetic_vs_real.png"), x: 0.5, y: 1.55, w: 3.6, h: 3.6 * 460 / 1200, altText: "Two TripoSR tubewell models next to our real tubewell scan" });
    T(s, "Web photo → TripoSR → cleaned in Blender\n433 training + 109 validation models, 14 classes\n7 near: bodna, kula, muura, patil, piri, rehal, hurricane lamp\n7 far: rickshaw, van, thela gari, tubewell, sheel pata, CNG, leguna",
      { x: 0.5, y: 3.0, w: 4.65, h: 1.45, fontSize: 12, paraSpaceAfter: 2 });
    // testing
    T(s, "Testing: real iPhone scans only", { x: 5.35, y: 1.15, w: 4.2, h: 0.35, fontSize: 16, bold: true, color: SCAN });
    const rows = [
      ["30", "of our local objects (12 classes)", HEAD],
      ["17", "everyday objects: chair, cup, keyboard, table", LLM],
      ["28", "objects nobody taught it: clay plate, clay cup, wooden bench, clay jug", GREY],
    ];
    rows.forEach(([n, t, c], i) => {
      const y = 1.6 + i * 0.78;
      T(s, n, { x: 5.35, y, w: 0.9, h: 0.65, fontSize: 34, bold: true, color: c === GREY ? MUTED : c, valign: "middle" });
      T(s, t, { x: 6.3, y, w: 3.2, h: 0.65, fontSize: 13, valign: "middle" });
    });
    T(s, "Every scan is a different physical object.", { x: 5.35, y: 3.98, w: 4.2, h: 0.3, fontSize: 12.5, italic: true, color: MUTED });
    // tools
    block(s, 0.5, 4.55, 9.0, 0.55, GREY_T, "tools");
    badge(s, "cpu", 0.6, 4.6, 0.45, MUTED);
    T(s, "Scaniverse · Blender · TripoSR · PointLLM 7B v1.2 · PyTorch · Kaggle (2× T4, free) · 8,192 points per cloud · Next.js demo app",
      { x: 1.2, y: 4.55, w: 8.2, h: 0.55, fontSize: 11.5, valign: "middle" });
  }

  // ---------- 5. Method ----------
  {
    const s = content("Our method: a head and a gate", 5);
    const y = 1.95;
    // scan
    badge(s, "scan", 0.55, y, 0.7, SCAN);
    T(s, "iPhone scan\n8,192 points", { x: 0.3, y: y + 0.78, w: 1.2, h: 0.55, fontSize: 12, align: "center" });
    arrow(s, 1.35, y + 0.35, 1.9, y + 0.35);
    // encoder
    badge(s, "finger", 2.0, y, 0.7, MUTED);
    T(s, "Point-BERT encoder (frozen)\n→ 384-number fingerprint", { x: 1.55, y: y + 0.78, w: 1.6, h: 0.7, fontSize: 12, align: "center" });
    arrow(s, 2.8, y + 0.35, 3.55, y + 0.35);
    // gate
    badge(s, "gate", 3.65, y - 0.15, 1.0, GATE);
    T(s, "THE GATE", { x: 3.35, y: y + 0.92, w: 1.6, h: 0.3, fontSize: 14, bold: true, color: GATE, align: "center" });
    T(s, "Is it one of ours?", { x: 3.35, y: y + 1.2, w: 1.6, h: 0.3, fontSize: 12, align: "center" });
    // yes -> head
    arrow(s, 4.75, y + 0.2, 6.0, y - 0.25, GATE);
    T(s, "yes", { x: 5.05, y: y - 0.35, w: 0.6, h: 0.25, fontSize: 12, bold: true, color: GATE });
    badge(s, "head", 6.1, y - 0.6, 0.7, HEAD);
    T(s, [{ text: "THE HEAD", options: { bold: true, color: HEAD, fontSize: 14, breakLine: true } }, { text: "names 1 of 14 local objects", options: { fontSize: 12 } }],
      { x: 6.95, y: y - 0.6, w: 2.55, h: 0.7, valign: "middle" });
    // no -> PointLLM
    arrow(s, 4.75, y + 0.55, 6.0, y + 1.0, GREY);
    T(s, "no", { x: 5.1, y: y + 0.85, w: 0.6, h: 0.25, fontSize: 12, bold: true, color: MUTED });
    badge(s, "llm", 6.1, y + 0.75, 0.7, LLM);
    T(s, [{ text: "POINTLLM", options: { bold: true, color: LLM, fontSize: 14, breakLine: true } }, { text: "answers in its own words", options: { fontSize: 12 } }],
      { x: 6.95, y: y + 0.75, w: 2.55, h: 0.7, valign: "middle" });

    block(s, 0.5, 3.85, 4.35, 1.2, HEAD_T, "why head");
    T(s, [
      { text: "Why a small head", options: { bold: true, color: HEAD, breakLine: true } },
      { text: "Retraining all 7 billion weights needs 85+ GB of GPU memory; a free T4 has 16 GB. The head has about 100 k weights." },
    ], { x: 0.7, y: 3.95, w: 3.95, h: 1.0, fontSize: 13, paraSpaceAfter: 4 });
    block(s, 5.15, 3.85, 4.35, 1.2, GATE_T, "why gate");
    T(s, [
      { text: "Why a gate", options: { bold: true, color: GATE, breakLine: true } },
      { text: "The head only knows 14 names. Everything else goes back to PointLLM, so nothing it already knew is lost." },
    ], { x: 5.35, y: 3.95, w: 3.95, h: 1.0, fontSize: 13, paraSpaceAfter: 4 });
  }

  // ---------- 6. Head results ----------
  {
    const s = content("The head: 27 of 30 real scans named right", 6);
    badge(s, "head", 0.5, 1.15, 0.5, HEAD);
    T(s, "Evaluation: top-1 answer on real scans never used in training, with a 95\u00A0% Wilson range.",
      { x: 1.15, y: 1.15, w: 8.3, h: 0.5, fontSize: 13, color: MUTED, valign: "middle" });

    T(s, "27/30", { x: 0.5, y: 1.85, w: 2.6, h: 0.95, fontSize: 54, bold: true, color: HEAD });
    T(s, "told near or far\n(range 74–97\u00A0%)", { x: 0.5, y: 2.8, w: 2.6, h: 0.55, fontSize: 13 });
    T(s, "24/30", { x: 0.5, y: 3.5, w: 2.6, h: 0.6, fontSize: 30, bold: true, color: HEAD });
    T(s, "when the system picks near or far itself", { x: 0.5, y: 4.1, w: 2.4, h: 0.55, fontSize: 13 });

    T(s, "Same 30 scans, other methods", { x: 3.3, y: 1.85, w: 3.2, h: 0.3, fontSize: 13, bold: true });
    const bars = [["head on the fingerprint", 27, HEAD], ["kNN on the fingerprint", 26, LLM], ["6 simple shape numbers", 16, GREY], ["most common class", 3, GREY]];
    const bx = 3.3, bw = 2.6;
    bars.forEach(([label, v, c], i) => {
      const y = 2.25 + i * 0.6;
      T(s, label, { x: bx, y, w: 2.9, h: 0.25, fontSize: 11.5, color: MUTED });
      s.addShape(pres.shapes.RECTANGLE, { x: bx, y: y + 0.27, w: bw, h: 0.2, fill: { color: GREY_T }, line: { color: GREY_T, width: 0 } });
      s.addShape(pres.shapes.RECTANGLE, { x: bx, y: y + 0.27, w: bw * v / 30, h: 0.2, fill: { color: c }, line: { color: c, width: 0 } });
      T(s, String(v), { x: bx + bw + 0.08, y: y + 0.2, w: 0.45, h: 0.32, fontSize: 13, bold: true, valign: "middle" });
    });
    T(s, "The encoder already tells our objects apart; the head reads it out.", { x: 3.3, y: 4.7, w: 3.2, h: 0.5, fontSize: 12, italic: true });

    block(s, 6.7, 1.85, 2.8, 3.15, HEAD_T, "saliency");
    s.addImage({ path: A("saliency_side.png"), x: 7.39, y: 2.0, w: 1.7 * 469 / 578, h: 1.7, altText: "Side view of a rickshaw scan, red where cutting the region out lowers the head's confidence" });
    T(s, "Where the head looks on a rickshaw: the hood matters most (red), but no single part decides.",
      { x: 6.9, y: 3.8, w: 2.45, h: 1.15, fontSize: 12 });
  }

  // ---------- 7. The gate ----------
  {
    const s = content("The gate: knowing when it's not ours", 7);
    block(s, 0.5, 1.15, 3.0, 3.85, HEAD_T, "chair panel");
    s.addImage({ path: A("scan_chair.png"), x: 0.75, y: 1.35, w: 1.2, h: 1.2 * 233 / 210, altText: "Our chair scan" });
    badge(s, "head", 2.25, 1.4, 0.5, HEAD);
    T(s, "Head alone:", { x: 2.1, y: 1.98, w: 1.3, h: 0.3, fontSize: 12, bold: true, color: HEAD });
    T(s, "“rickshaw, 71\u00A0% sure”", { x: 2.1, y: 2.25, w: 1.35, h: 0.7, fontSize: 15, italic: true });
    T(s, "A keyboard becomes a rehal (78\u00A0%). The head has no word for “none of these”: alone it gets 0 of 17 everyday objects.",
      { x: 0.7, y: 3.05, w: 2.65, h: 1.8, fontSize: 13 });

    // comparison
    const cx = 3.9;
    T(s, "old gate", { x: cx + 3.0, y: 1.15, w: 1.1, h: 0.3, fontSize: 12, bold: true, color: MUTED, align: "center" });
    T(s, "new gate", { x: cx + 4.3, y: 1.15, w: 1.3, h: 0.3, fontSize: 12, bold: true, color: GATE, align: "center" });
    const rows = [
      ["Our 30 scans answered right", "11", "22", "best possible: 24"],
      ["17 everyday objects answered right", "10", "10", "best possible: 10"],
      ["Telling ours from everyday (AUROC)", "0.82", "0.96", "1.0 = perfect"],
    ];
    rows.forEach(([label, a, b, sub], i) => {
      const y = 1.55 + i * 0.95;
      if (i > 0) s.addShape(pres.shapes.LINE, { x: cx, y: y - 0.1, w: 5.6, h: 0, line: { color: LINE, width: 1 } });
      T(s, [{ text: label, options: { breakLine: true } }, { text: sub, options: { fontSize: 11, color: MUTED } }],
        { x: cx, y, w: 2.9, h: 0.75, fontSize: 13, valign: "middle" });
      T(s, a, { x: cx + 3.0, y, w: 1.1, h: 0.75, fontSize: 26, bold: true, color: GREY, align: "center", valign: "middle" });
      block(s, cx + 4.35, y + 0.02, 1.2, 0.71, GATE_T, "new value");
      T(s, b, { x: cx + 4.35, y, w: 1.2, h: 0.75, fontSize: 26, bold: true, color: GATE, align: "center", valign: "middle" });
    });
    badge(s, "gate", cx, 4.45, 0.5, GATE);
    T(s, "Old: line drawn on the synthetic models. New: our real scans added as references. 5-fold cross-validation, repeated 20 times.",
      { x: cx + 0.65, y: 4.38, w: 4.95, h: 0.65, fontSize: 12, color: MUTED, valign: "middle" });
  }

  // ---------- 8. Unseen objects ----------
  {
    const s = content("Unseen objects: look-alikes slip past the gate", 8);
    T(s, "28 real scans of objects nobody taught the system, never used to set the gate: the clean test.",
      { x: 0.5, y: 1.1, w: 6.3, h: 0.5, fontSize: 13, color: MUTED });
    const hdr = (t) => ({ text: t, options: { bold: true, color: INK, fill: { color: GREY_T }, fontSize: 12 } });
    const cell = (t, o = {}) => ({ text: t, options: { fontSize: 12, color: INK, ...o } });
    const rows = [
      [hdr("Object"), hdr("PointLLM alone says"), hdr("The head is forced to say"), hdr("New gate catches")],
      [cell("clay plate (hari), 13"), cell("“a flat, circular disc”", { italic: true }), cell("kula or patil"), cell("4/13", { bold: true })],
      [cell("clay cup (matir cup), 11"), cell("“a cup shaped like a mug”", { italic: true }), cell("rehal or patil"), cell("10/11", { bold: true, color: GATE })],
      [cell("wooden bench, 3"), cell("“a gray, rectangular bench”", { italic: true }), cell("thela gari, 3 of 3"), cell("0/3", { bold: true, color: HEAD })],
      [cell("clay jug (matir jug), 1"), cell("“a cartoon-style ornament”", { italic: true }), cell("bodna (96\u00A0%)"), cell("0/1", { bold: true, color: HEAD })],
    ];
    s.addTable(rows, {
      x: 0.5, y: 1.7, w: 6.4, colW: [1.75, 1.95, 1.6, 1.1], rowH: 0.48, fontFace: FONT, valign: "middle",
      border: { type: "solid", pt: 0.75, color: LINE }, margin: [0.04, 0.08, 0.04, 0.08],
    });
    T(s, "The bench looks more like our thela gari scans than our own scans look like their class.",
      { x: 0.5, y: 4.35, w: 6.4, h: 0.55, fontSize: 12.5, italic: true });

    block(s, 7.2, 1.1, 2.3, 3.9, GATE_T, "unseen stat");
    badge(s, "gate", 7.45, 1.3, 0.55, GATE);
    T(s, "14/28", { x: 7.4, y: 1.95, w: 2.0, h: 0.85, fontSize: 40, bold: true, color: GATE });
    T(s, "unseen scans the new gate turns away", { x: 7.4, y: 2.8, w: 1.95, h: 0.65, fontSize: 13 });
    T(s, "The old gate caught 19/28, but only because it also turned away 19 of our 30 scans.",
      { x: 7.4, y: 3.55, w: 1.95, h: 1.3, fontSize: 11.5, color: MUTED });
  }

  // ---------- 9. Embedding map ----------
  {
    const s = content("Why: look-alikes sit right next to our scans", 9);
    s.addImage({ path: A("embedding_map.png"), x: 0.3, y: 1.1, w: 6.3, h: 6.3 * 950 / 1999, altText: "UMAP map of all fingerprints: synthetic models, real scans, everyday and unseen objects" });
    T(s, "Each dot = one fingerprint, squeezed to 2D. Distances below are in the full 384 numbers.",
      { x: 0.5, y: 4.2, w: 5.9, h: 0.5, fontSize: 11, color: MUTED });

    T(s, "Distance to the nearest training model (median)", { x: 6.8, y: 1.15, w: 2.7, h: 0.5, fontSize: 13, bold: true });
    const d = [["our real scans", 0.51, HEAD], ["unseen objects", 0.54, SCAN], ["everyday objects", 0.65, LLM]];
    d.forEach(([label, v, c], i) => {
      const y = 1.75 + i * 0.62;
      T(s, label, { x: 6.8, y, w: 2.0, h: 0.25, fontSize: 12, color: MUTED });
      s.addShape(pres.shapes.RECTANGLE, { x: 6.8, y: y + 0.28, w: 2.0 * v / 0.65, h: 0.2, fill: { color: c }, line: { color: c, width: 0 } });
      T(s, v.toFixed(2), { x: 6.8 + 2.0 * v / 0.65 + 0.06, y: y + 0.2, w: 0.5, h: 0.32, fontSize: 13, bold: true, valign: "middle" });
    });
    block(s, 6.8, 3.7, 2.7, 1.3, GATE_T, "takeaway");
    T(s, "A distance gate can spot a chair, not a look-alike. Real scans also sit 1.3× farther from their synthetic class (0.78 vs 0.59).",
      { x: 6.95, y: 3.78, w: 2.45, h: 1.15, fontSize: 12, valign: "middle" });
  }

  // ---------- 10. Limitations ----------
  {
    const s = content("Where our system fails", 10);
    const items = [
      ["warn", HEAD, "Look-alikes", "A bench passes as a thela gari 3 of 3 times; clay plates pass as kula or patil. The gate learned “not ours” from only 4 everyday classes."],
      ["ruler", SCAN, "Small test sets", "30 local, 17 everyday, 28 unseen scans. The 22/30 is cross-validated on the same scans the gate was tuned on; 14/28 is the clean number."],
      ["box", LLM, "Missing scans", "No real CNG or leguna scan. Hurricane lamp and sheel pata have one real scan each, so the new gate still turns them away."],
      ["head", MUTED, "A closed list of names", "The head knows 14 names. The demo app replays answers computed beforehand on a GPU and still uses the old gate."],
    ];
    items.forEach(([ic, c, head, body], i) => {
      const x = 0.5 + (i % 2) * 4.6, y = 1.2 + Math.floor(i / 2) * 1.9;
      badge(s, ic, x, y, 0.6, c);
      T(s, head, { x: x + 0.8, y, w: 3.5, h: 0.4, fontSize: 17, bold: true, color: c === MUTED ? INK : c });
      T(s, body, { x: x + 0.8, y: y + 0.42, w: 3.5, h: 1.3, fontSize: 13 });
    });
  }

  // ---------- 11. Conclusion and future work ----------
  {
    const s = content("Conclusion and future work", 11);
    T(s, "What we learned", { x: 0.5, y: 1.15, w: 4.3, h: 0.35, fontSize: 16, bold: true });
    const learned = [
      ["1", "PointLLM misses local objects (0/22), but its encoder already tells them apart: a small head trained on web photos names 27/30 real scans."],
      ["2", "The head is the easy part. Knowing when an object is not ours is the hard part."],
      ["3", "Real scans as the gate's references double what the system gets right: 11 → 22 of 30."],
    ];
    learned.forEach(([n, t], i) => {
      const y = 1.6 + i * 0.95;
      s.addShape(pres.shapes.OVAL, { x: 0.5, y, w: 0.42, h: 0.42, fill: { color: HEAD }, line: { color: HEAD, width: 0 } });
      T(s, n, { x: 0.5, y, w: 0.42, h: 0.42, fontSize: 14, bold: true, color: "FFFFFF", align: "center", valign: "middle" });
      T(s, t, { x: 1.1, y: y - 0.04, w: 3.75, h: 0.9, fontSize: 13 });
    });

    block(s, 5.2, 1.15, 4.3, 3.35, GATE_T, "future");
    T(s, "Next", { x: 5.45, y: 1.3, w: 3.9, h: 0.35, fontSize: 16, bold: true, color: GATE });
    T(s, [
      { text: "A bigger local scan dataset", options: { bullet: true, breakLine: true } },
      { text: "More look-alikes to teach the gate what “not ours” means", options: { bullet: true, breakLine: true } },
      { text: "Real CNG and leguna scans", options: { bullet: true, breakLine: true } },
      { text: "Open-vocabulary 3D models that line shapes up with text, so a new object needs a name, not a new head", options: { bullet: true, breakLine: true } },
      { text: "The new gate in the demo app", options: { bullet: true } },
    ], { x: 5.45, y: 1.72, w: 3.85, h: 2.7, fontSize: 13, paraSpaceAfter: 5 });

    badge(s, "pin", 5.2, 4.62, 0.42, SCAN);
    T(s, [{ text: "Try it: ", options: { bold: true } }, { text: "localpoint3d.vercel.app", options: { hyperlink: { url: "https://localpoint3d.vercel.app" }, color: LLM } }],
      { x: 5.75, y: 4.62, w: 3.7, h: 0.42, fontSize: 14, valign: "middle" });
    T(s, "Thank you", { x: 0.5, y: 4.55, w: 4.3, h: 0.5, fontSize: 22, bold: true, color: HEAD });
  }

  await pres.writeFile({ fileName: OUT });
  console.log("wrote", OUT);
})();
