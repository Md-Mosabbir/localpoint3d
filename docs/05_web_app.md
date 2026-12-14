# 05 · The web demo app

Live at https://localpoint3d.vercel.app. Code in `web/`.

## The one idea to understand first

**The web app does not run any AI.** PointLLM needs a large GPU (`presentation/README.md`: "Running PointLLM live
needs a GPU with ~30 GB RAM"), and a website can't have one. So the AI work was done **once, beforehand**, on a Kaggle
GPU by notebook 08, and saved into one JSON file. The app only **replays** those saved results, with an animation.

```
notebook 08 (Kaggle GPU)                      web/scripts/shrink_cache.py
  head prediction + PointLLM answers   ─────►  round points to 3 decimals   ─────►  upload to Vercel Blob
  + 3,000-point cloud per scan                 (file ~3x smaller)                    (file storage)
        │                                                                                │
        ▼                                                                                ▼
  demo_cache.json                                         web/scripts/fetch-cache.mjs (before each build)
                                                          downloads it into web/public/demo_cache.json
                                                                                         │
                                                                                         ▼
                                                    the browser loads /demo_cache.json, shows a scan,
                                                    plays a 4-step animation, then shows the saved answers
```

Be honest about this in a presentation: the results are real (made by the real pipeline), but the app is a replay,
not a live system. The `Pipeline` animation says "PointLLM's 3D encoder turns them into a fingerprint", but in the
browser nothing is computed; each step just waits 900 ms.

## Folder structure

```
web/
├── app/                    Next.js "app router": the page itself
│   ├── layout.js           the HTML shell (fonts, <html>, <body>)
│   ├── page.js             the whole demo page: holds the state, passes it to the panels
│   └── globals.css         all styling
├── components/             one file per panel
│   ├── Header.js           title bar
│   ├── Library.js          the 30 scans as thumbnails, with filters
│   ├── Thumbnail.js        a tiny 2D drawing of a cloud on a <canvas>
│   ├── PointCloudViewer.js the 3D view (three.js)
│   ├── Pipeline.js         the "Recognise this object" button and the 4-step animation
│   ├── Inspector.js        right panel with two tabs
│   ├── WhatIsIt.js         tab 1: our answer, confidence, fact card, top 3, true label
│   ├── Chat.js             tab 2: "AI chat" with the 3 saved PointLLM answers
│   ├── Compare.js          "Why this app exists": PointLLM alone vs with our recognition
│   └── Icon.js             small SVG icons
├── lib/
│   ├── useDemoData.js      loads demo_cache.json once
│   ├── useCountUp.js       makes the confidence number count up
│   └── format.js           small helpers (scan labels, percentages, names)
├── scripts/
│   ├── fetch-cache.mjs     runs before every build: downloads demo_cache.json from Vercel Blob
│   └── shrink_cache.py     rounds the cloud coordinates so the file is smaller
├── public/                 files served as they are (icons; demo_cache.json, which is NOT in git)
├── next.config.mjs         output: "export" → a static site, no server
├── package.json            next 14.2.35, react 18.3.1, three 0.160.1; "prebuild" runs fetch-cache.mjs
└── vercel.json             only rebuild when something in web/ changed
```

> `web/README.md`'s "Layout" section lists components called "Steps" and "Result". Those names are out of date: the
> real files are `Pipeline.js`, `Inspector.js` and `WhatIsIt.js`.

There is also a top-level `app/` folder (`index.html`, `app.js`, `style.css`): the **plain-HTML version** of the same
demo, kept as an offline backup (`CLAUDE.md`). It reads the same `demo_cache.json` with plain `fetch` and DOM code.

## Where the data comes from

### 1 · Notebook 08 writes `demo_cache.json`

See [03_notebooks_walkthrough.md](03_notebooks_walkthrough.md#08--precompute-the-demo-apps-results). The file's shape:

```json
{
  "made": "<date and time of the notebook run>",
  "unsure_below": 0.5,
  "questions": {"before": "What is this?", "describe": "Describe this 3D object in detail.", "use": "..."},
  "cards": [{"cls": "bodna", "name": "...", "bangla": "...", "what_it_is": "...", "used_for": "...", "made_of": "..."}, ...],
  "scans": [
    {"id": "...", "file": "Bodna_1_cleaned.ply", "group": "near", "true": "bodna", "predicted": "bodna",
     "confidence": 0.61, "top3": [{"cls": "bodna", "p": 0.61}, ...], "correct": true,
     "answers": {"before": "...", "describe": "...", "use": "...", "context": "..."},
     "points": [[x, y, z], ... 3,000 of them]}
  ]
}
```

(The bodna numbers are scan 01 in `results/demo_answers/demo_answers.csv`. The
card fields come from what `WhatIsIt.js` reads: `name`, `bangla`, `what_it_is`, `used_for`, `made_of`.)

`points` has shape **(3000, 3)** per scan: `VIEWER_POINTS = 3000` random points of the cloud the model saw, so the page
stays fast. The model itself used 8,192.

### 2 · `shrink_cache.py` makes it smaller

```python
for scan in data["scans"]:
    scan["points"] = [[round(v, 3) for v in point] for point in scan["points"]]
json.dump(data, f, ensure_ascii=False, separators=(",", ":"))   # no spaces: smaller file
```

**Why 3 decimals?** The cloud is in a unit sphere (radius 1), so 0.001 is about 1 mm on a 1 m object: invisible. The
docstring says the file "shrinks to roughly a third".

### 3 · Vercel Blob and `fetch-cache.mjs`

`demo_cache.json` is **not in git** (it is derived from our scans, and big). But Vercel builds the site from GitHub. So
the file is uploaded to **Vercel Blob** (file storage) once, and `package.json` runs `scripts/fetch-cache.mjs` before
every build (`"prebuild"`):

```js
const url = process.env.DEMO_CACHE_URL;
if (!url) throw new Error(`${target} is missing and DEMO_CACHE_URL is not set`);
const response = await fetch(url);
...
JSON.parse(text); // stop the build if the download is not valid JSON
writeFileSync(target, text);
```

If the file already exists (local development), it does nothing. Updating the results means: run notebook 08 again,
shrink, upload over the old Blob file, then push any change in `web/` (steps in `web/README.md`).

### 4 · Automatic deploys

GitHub is connected to Vercel with Root Directory `web`. Every push to `main` that changes `web/` rebuilds the site.
`vercel.json` skips other pushes:

```json
{ "ignoreCommand": "git diff --quiet HEAD^ HEAD -- ." }
```

`git diff --quiet` exits with 0 when nothing in `.` (the `web/` folder) changed; Vercel reads exit 0 as "skip this
build".

`next.config.mjs` has `output: "export"`: `next build` writes plain HTML/CSS/JS files. There is no server code.

## How a page loads and shows a result

Follow `web/app/page.js` from top to bottom.

**1. Load the data once.** `useDemoData()` (`lib/useDemoData.js`) fetches `/demo_cache.json` when the page first
appears, and turns the list of cards into an object keyed by class, so `cards["tubewell"]` gives that card:

```js
const cards = Object.fromEntries(raw.cards.map((c) => [c.cls, c]));
setData({ ...raw, cards });
```

Until it arrives, the page shows "Loading scans…". If it fails: "demo_cache.json not found. Run notebook 08 and copy
it to web/public/."

**2. The state.** `page.js` keeps all the state and passes it down to the panels as props (React's usual pattern):

```js
const [filter, setFilter] = useState("all");
const [selected, setSelected] = useState(null); // index into data.scans
const [step, setStep] = useState(-1);           // running step; STEPS.length = done; -1 = not started
const [tab, setTab] = useState("what");
```

> 🧠 **React state in one sentence.** `useState` gives a value and a function to change it; when you call the function,
> React redraws the parts of the page that use the value.

**3. Pick a scan.** Clicking (or dragging) a thumbnail in `Library.js` calls `selectScan(i)`: it sets `selected` and
resets `step` to −1. The viewer gets `scan.points` and draws the cloud. No result is shown yet, on purpose: "results
appear only after 'recognising'".

**4. Press "Recognise this object".** `recognise()` walks through the 4 steps of `Pipeline.js`, 900 ms each:

```js
const STEP_MS = 900; // how long each pipeline step shows (the results are already computed)
for (let i = 0; i < STEPS.length; i++) {
  setStep(i);
  await wait(STEP_MS);
  if (run.current !== myRun) return;   // the user picked another scan: stop this animation
}
setStep(STEPS.length);
```

`run` is a counter that goes up on every new scan. If it changed while waiting, the old animation stops. This avoids
showing scan A's result after the user switched to scan B.

**5. Show the result.** When `step === STEPS.length`, `shown` becomes the scan, and three panels fill in:

- **`WhatIsIt.js`**: the predicted name and Bangla name, the confidence bar, the fact card, the top 3, and the true
  label with a ✓ or ✗. If `confidence < unsure_below` (0.5), it says "Not sure, maybe a …" with the second guess. The
  same 0.5 rule changed the prompt in notebook 08.
- **`Chat.js`**: three suggested questions (describe, used for, what PointLLM says on its own). Each answer is the
  saved PointLLM text. Typed questions are matched by **keywords**, not understood:

  ```js
  const KEYWORDS = {
    before: ["pointllm", "own", "original", "without", "before", "alone", "compare"],
    use: ["use", "used", "purpose", "for what", "why", "how do", "how would", "work"],
    describe: ["describe", "look", "shape", "appearance", "what is", "what's", "tell me", "colour", "color", "size"],
  };
  ```

  A question with none of these words gets a fixed message explaining the prototype only has these three answers.
- **`Compare.js`**: PointLLM's "What is this?" answer next to our predicted name and PointLLM's description with our
  recognition. Before any scan is recognised it shows the headline sentences "PointLLM on its own recognised 0 of 22
  Bangladeshi objects" and "it named 27 of 30 real scans it had never seen" (the same numbers as
  `presentation/README.md`; they are typed into the component, not read from the cache).

**The 3D viewer** (`PointCloudViewer.js`) uses three.js: one `THREE.Points` object with a colour per point. Colour shows
**height**, not the real colour of the object:

```js
tmp.copy(LOW).lerp(HIGH, (p[1] + 1) / 2);   // y = -1 (bottom) → muted green, y = +1 (top) → pale lime
```

`(p[1] + 1) / 2` maps y from [−1, 1] (unit sphere) to [0, 1]. Orbit controls let you turn it; the mouse wheel scrolls
the page, and Ctrl/Cmd + wheel zooms.

## Honest limitations

- **No gate in the app.** `grep -ri gate web/` finds nothing. The app only contains our 30 local test scans, and
  the head always answers. Show a chair and it would still say a local class (that is notebook 09's finding). The
  recalibrated gate exists only as a laptop analysis (`CLAUDE.md`: "Notebooks 09/10 and the web app still use the old
  gate"; strictly, the web app has no gate at all).
- **Fixed answers.** The chat can't answer new questions. The "Pipeline" steps are an animation.
- **Hari is left out** (`SKIP_OBJECTS = ["hari"]` in notebook 08): it has no training class.
- When the head is wrong, the description is wrong too, because PointLLM was told the wrong name.
- The Pipeline text says "compares it with 14 local objects". That is the two heads together (7 near + 7 far
  classes); each scan really goes to the head of its own group.

## Run it on your own computer

```bash
cd web
npm install
# put demo_cache.json into web/public/ (or set DEMO_CACHE_URL), then:
npm run dev        # open http://localhost:3000
```
