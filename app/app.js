// LocalPoint3D demo app.
// Reads demo_cache.json (made by notebooks/08_demo_cache.ipynb on a Kaggle GPU) and replays those real results:
// our recognition (class, confidence, top-3) and PointLLM's answers before and after we give it our recognition.

const state = { data: null, cards: {}, selected: null, analysed: false, filter: "all" };
const $ = (id) => document.getElementById(id);

// ---------------------------------------------------------------- load
fetch("demo_cache.json")
  .then((r) => r.json())
  .then((data) => {
    state.data = data;
    data.cards.forEach((c) => (state.cards[c.cls] = c));
    buildGallery();
  })
  .catch(() => {
    $("gallery").innerHTML = '<p class="muted">demo_cache.json not found. Run notebook 08 and put its output next to index.html.</p>';
  });

// ---------------------------------------------------------------- 1. gallery
function buildGallery() {
  const gallery = $("gallery");
  gallery.innerHTML = "";
  state.data.scans.forEach((scan, i) => {
    if (state.filter !== "all" && scan.group !== state.filter) return;
    const btn = document.createElement("button");
    btn.className = "thumb";
    btn.draggable = true;
    btn.dataset.index = i;
    const canvas = document.createElement("canvas");
    canvas.width = canvas.height = 160;
    drawThumbnail(canvas, scan.points);
    const label = document.createElement("span");
    label.textContent = `Scan ${String(i + 1).padStart(2, "0")}`;   // no name: the user doesn't know what it is yet
    btn.append(canvas, label);
    btn.addEventListener("click", () => selectScan(i));
    btn.addEventListener("dragstart", (e) => e.dataTransfer.setData("text/plain", String(i)));
    gallery.append(btn);
  });
}

document.querySelectorAll(".chip").forEach((chip) =>
  chip.addEventListener("click", () => {
    document.querySelectorAll(".chip").forEach((c) => c.classList.remove("active"));
    chip.classList.add("active");
    state.filter = chip.dataset.filter;
    buildGallery();
    markSelected();
  })
);

function drawThumbnail(canvas, points) {
  // front view: x across, y up (the clouds are already turned so y is up)
  const ctx = canvas.getContext("2d");
  ctx.fillStyle = "#3a3f47";
  const s = canvas.width * 0.42, c = canvas.width / 2;
  for (const p of points) ctx.fillRect(c + p[0] * s, c - p[1] * s, 1.4, 1.4);
}

function markSelected() {
  document.querySelectorAll(".thumb").forEach((t) =>
    t.classList.toggle("selected", Number(t.dataset.index) === state.selected)
  );
}

// ---------------------------------------------------------------- 2. 3D viewer (three.js)
const viewerEl = $("viewer");
const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
renderer.setPixelRatio(window.devicePixelRatio);
viewerEl.append(renderer.domElement);
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(40, 1, 0.01, 100);
camera.position.set(1.6, 1.0, 2.6);
const controls = new THREE.OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.autoRotate = true;
controls.autoRotateSpeed = 1.2;
let cloud = null;

function resize() {
  const w = viewerEl.clientWidth, h = viewerEl.clientHeight;
  renderer.setSize(w, h);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
}
window.addEventListener("resize", resize);
resize();
(function animate() {
  requestAnimationFrame(animate);
  controls.update();
  renderer.render(scene, camera);
})();

function showCloud(points) {
  if (cloud) scene.remove(cloud);
  const positions = new Float32Array(points.length * 3);
  const colours = new Float32Array(points.length * 3);
  const low = new THREE.Color("#3fb7c9"), high = new THREE.Color("#f2b84b"), tmp = new THREE.Color();
  points.forEach((p, i) => {
    positions.set([p[0], p[1], p[2]], i * 3);
    tmp.copy(low).lerp(high, (p[1] + 1) / 2);        // colour by height, so the shape reads well
    colours.set([tmp.r, tmp.g, tmp.b], i * 3);
  });
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.BufferAttribute(positions, 3));
  geometry.setAttribute("color", new THREE.BufferAttribute(colours, 3));
  cloud = new THREE.Points(geometry, new THREE.PointsMaterial({ size: 0.018, vertexColors: true }));
  scene.add(cloud);
  controls.reset();
}

viewerEl.addEventListener("dragover", (e) => { e.preventDefault(); viewerEl.classList.add("dragover"); });
viewerEl.addEventListener("dragleave", () => viewerEl.classList.remove("dragover"));
viewerEl.addEventListener("drop", (e) => {
  e.preventDefault();
  viewerEl.classList.remove("dragover");
  const i = Number(e.dataTransfer.getData("text/plain"));
  if (!Number.isNaN(i) && state.data.scans[i]) selectScan(i);
});

function selectScan(i) {
  state.selected = i;
  state.analysed = false;
  const scan = state.data.scans[i];
  showCloud(scan.points);
  $("viewer-empty").classList.add("hidden");
  $("scan-label").textContent = `Scan ${String(i + 1).padStart(2, "0")} · ${scan.points.length.toLocaleString()} points shown`;
  $("analyse").disabled = false;
  $("steps").innerHTML = "";
  $("result").classList.add("hidden");
  $("result-empty").classList.remove("hidden");
  $("chat").innerHTML = '<div class="muted">Recognise the object first.</div>';
  $("suggestions").innerHTML = "";
  $("before-text").textContent = "–";
  $("after-text").textContent = "–";
  markSelected();
}

// ---------------------------------------------------------------- recognise (replays the precomputed pipeline)
const STEPS = [
  "Sampling 8,192 points on the scan's surface",
  "PointLLM's 3D encoder turns them into a fingerprint",
  "Our trained classifier compares it with 14 local objects",
  "PointLLM prepares a description",
];
const wait = (ms) => new Promise((r) => setTimeout(r, ms));

$("analyse").addEventListener("click", async () => {
  if (state.selected === null) return;
  $("analyse").disabled = true;
  const list = $("steps");
  list.innerHTML = STEPS.map((s) => `<li>${s}</li>`).join("");
  const items = [...list.children];
  for (const li of items) {
    li.classList.add("running");
    await wait(550);
    li.classList.remove("running");
    li.classList.add("done");
  }
  showResult(state.data.scans[state.selected]);
  $("analyse").disabled = false;
});

function prettyName(cls) {
  return state.cards[cls] ? state.cards[cls].name : cls.replace(/_/g, " ");
}

function showResult(scan) {
  state.analysed = true;
  const card = state.cards[scan.predicted];
  const unsure = scan.confidence < state.data.unsure_below;
  $("result-empty").classList.add("hidden");
  $("result").classList.remove("hidden");
  $("answer-sure").textContent = unsure ? `Not sure: maybe a ${prettyName(scan.top3[1].cls)}` : "Recognised";
  $("answer-sure").classList.toggle("unsure", unsure);
  $("answer-name").textContent = card.name;
  $("answer-bangla").textContent = card.bangla;
  $("confidence-bar").style.width = "0";
  requestAnimationFrame(() => ($("confidence-bar").style.width = `${Math.round(scan.confidence * 100)}%`));
  $("confidence-text").textContent = `${Math.round(scan.confidence * 100)} % confident`;
  $("card-what").textContent = card.what_it_is;
  $("card-use").textContent = card.used_for;
  $("card-made").textContent = card.made_of;
  $("top3").innerHTML = scan.top3
    .map((t) => `<div class="top3-row"><span>${prettyName(t.cls)}</span>
      <div class="top3-bar"><div style="width:${Math.round(t.p * 100)}%"></div></div><span>${Math.round(t.p * 100)}%</span></div>`)
    .join("");
  const truth = $("truth");
  truth.className = "truth " + (scan.correct ? "right" : "wrong");
  truth.textContent = `For the demo: this scan is really a ${prettyName(scan.true)} ${scan.correct ? "✓" : "✗"}`;

  $("before-text").textContent = `“${scan.answers.before}”`;
  $("after-text").textContent = `${card.name} (${Math.round(scan.confidence * 100)} %): “${scan.answers.describe}”`;
  startChat(scan);
}

// ---------------------------------------------------------------- 4. chat
const SUGGESTED = [
  { key: "describe", label: "Describe it" },
  { key: "use", label: "What is it used for?" },
  { key: "before", label: "What does PointLLM say on its own?" },
];

function startChat(scan) {
  const chat = $("chat");
  chat.innerHTML = "";
  addBubble("bot", `This looks like a ${state.cards[scan.predicted].name}. Ask me about it.`, "LocalPoint3D");
  const box = $("suggestions");
  box.innerHTML = "";
  SUGGESTED.forEach((s) => {
    const b = document.createElement("button");
    b.textContent = s.label;
    b.addEventListener("click", async () => {
      b.disabled = true;
      addBubble("user", s.key === "before" ? state.data.questions.before : state.data.questions[s.key]);
      const typing = addBubble("bot typing", "PointLLM is thinking…");
      await wait(700);
      typing.remove();
      const who = s.key === "before" ? "PointLLM on its own (no LocalPoint3D)" : "PointLLM + LocalPoint3D";
      addBubble("bot", scan.answers[s.key], who);
    });
    box.append(b);
  });
}

function addBubble(kind, text, who) {
  const div = document.createElement("div");
  div.className = `bubble ${kind}`;
  if (who) {
    const tag = document.createElement("span");
    tag.className = "who";
    tag.textContent = who;
    div.append(tag);
  }
  div.append(document.createTextNode(text));
  $("chat").append(div);
  $("chat").scrollTop = $("chat").scrollHeight;
  return div;
}
