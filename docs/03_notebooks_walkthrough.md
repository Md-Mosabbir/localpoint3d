# 03 · The notebooks, one by one

The notebooks are where the experiments actually happened. Each one answers **one question**. This page goes through
them in order: the question, the parts, the settings cell, what it saves, and what it found.

Every number on this page is copied from `journal/`, `results/` or `presentation/`, with the file named. Where a
notebook never produced a recorded result, this page says so.

> **There is no notebook 05.** `CLAUDE.md` plans "CLIP with the same options file comes later as notebook 05", but
> no `05_*.ipynb` exists. The CLIP experiment that did happen was Shahedul's MetaCLIP test, with results in `results/clip/`
> and `journal/04_clip_zero_shot.md`.

---

## How the notebooks are organised

### Colab first, then Kaggle

| Notebooks | Where they run | Why |
|---|---|---|
| 01–04 | Google Colab (free T4 GPU) | an *Open in Colab* badge at the top; scans are read from Google Drive |
| 06–10 | Kaggle (2×T4, about 30 GB RAM) | longer runs, run in the background with "Save & Run All", output kept |
| 11 | Colab, CPU only | just maths on saved fingerprints |

All of them follow the same rules (`CLAUDE.md`, "Notebook conventions"):

- **One step per cell**, each with a markdown cell before it saying what and why.
- **One settings cell** near the top (`⚙️ Settings`). It's the only place you should change things.
- **Works top to bottom on a fresh runtime.** Setup cells are safe to run twice.
- **No hidden output**: no `pip -q`. You see what every install does.
- Reusable code lives in `src/` (see [02_src_walkthrough.md](02_src_walkthrough.md)); the notebook clones the repo
  and imports it.

### Why notebooks 06–11 are made by Python scripts

Open `notebooks/` and you'll see `make_06_finetune_head.py`, `make_07_finetune_checks.py`, … `make_11_embedding_map.py`.
Each script *writes* its `.ipynb`.

**Why?** A `.ipynb` is a big JSON file. Editing it by hand is error-prone, and a git diff of a notebook is unreadable.
A Python script is plain text: easy to read, easy to review, and easy to change in one place. Each script builds a
list of cells:

```python
CELLS = []
def md(text):   CELLS.append(("markdown", text))
def code(text): CELLS.append(("code", text))

md("# 08 · Precompute the demo app's results ...")
code(r'''
QUESTION_BEFORE = "What is this?"
...
''')
```

and at the end writes them out (`notebooks/make_08_demo_cache.py`, last lines):

```python
notebook = {"cells": [to_cell(k, t, i) for i, (k, t) in enumerate(CELLS)], ..., "nbformat": 4}
with open(out, "w") as f:
    json.dump(notebook, f, indent=1, ensure_ascii=False)
```

**The rule: edit the generator, not the `.ipynb`.** If you change the `.ipynb` directly, the next person who runs
`python notebooks/make_NN_*.py` overwrites your change. To change notebook 09:

```bash
# 1. edit notebooks/make_09_known_objects.py
python notebooks/make_09_known_objects.py      # 2. regenerate notebooks/09_known_objects.ipynb
git add notebooks/make_09_known_objects.py notebooks/09_known_objects.ipynb
```

### How a Kaggle run works

`kaggle/README.md` is the step-by-step guide. In short:

1. **Push your code to GitHub first.** The notebook's first cells `git clone` this repo on Kaggle, so Kaggle runs
   whatever is on GitHub, not what is on your laptop.
2. Each notebook has a folder in `kaggle/` with a `kernel-metadata.json` that says which datasets to attach
   (scans, saved fingerprints, notebook 07's output), GPU T4, internet on, private.
3. From the terminal:

   ```bash
   cp notebooks/09_known_objects.ipynb kaggle/09_known_objects/   # Kaggle wants the notebook next to its metadata
   kaggle kernels push -p kaggle/09_known_objects                  # upload and run
   kaggle kernels status mosabbir76/localpoint3d-known-objects     # running / complete / error
   kaggle kernels output mosabbir76/localpoint3d-known-objects -p results/kaggle_known_objects
   ```

   Or in the browser: import the notebook from GitHub, add the inputs, then **Save Version → Save & Run All
   (Commit)**. Don't use the interactive session for a real run: "its output is lost when the session stops".
4. Kaggle keeps everything in `/kaggle/working` as the run's output. So the notebooks put big temporary things
   (the PointLLM venv, the cloned repo) in `/tmp/work` instead.
5. The Kaggle token lives in `~/.kaggle/access_token`, **never** in the repo.

`kaggle/cpu_copy.py` is a small helper: it copies notebook 06, sets `REUSE_DIR = "auto"` plus any settings you give
(`python kaggle/cpu_copy.py LEARNING_RATE=1e-4 EPOCHS=60`), so the head can be retrained on a CPU kernel from saved
fingerprints, without the GPU queue.

### The PointLLM setup cells (01, 03, 04, and later the GPU notebooks)

Every notebook that uses PointLLM repeats the same setup, because PointLLM needs Python 3.10 and torch 2.0.1 while
Colab/Kaggle have newer versions:

1. **Check the GPU.** 2. **Get our project code** (clone). 3. **Get PointLLM** (clone its repo).
4. **Build a separate Python 3.10 environment** with `uv` (skipped if it already exists).
5. **Install PointLLM's dependencies into it** (~5 min). 6. **Smoke test.**

Then the model runs as a **background worker** (`src/pointllm_worker.py`), and the notebook sends it JSON lines.
[04_pointllm_inside.md](04_pointllm_inside.md) explains why and how.

---

## 01 · Can PointLLM recognise our scans?

**File:** `notebooks/01_pointllm_recognition_test.ipynb` (Colab). **Journal:** `journal/02_pointllm.md`.

**Question.** If we hand PointLLM our iPhone scans of ordinary things (chairs, cups, keyboards, tables), does it
name them? This is the baseline: if it fails on chairs, failing on rickshaws tells us nothing.

**Parts.**
- *Settings*: `SCANS_DIR`, `RUN_NAME`, `ONLY_SCANS`, `SPECKS` (default `"removed"`), and the single-scan settings
  `ROTATION`, `COLOUR`, `FLOOR`, `SEED`, plus the batch lists `ROTATIONS_TO_TRY`, `COLOURS_TO_TRY`, `FLOORS_TO_TRY`,
  `SEEDS_TO_TRY`, `PROMPTS_TO_TRY`.
- *Part 1 · Setup*: the PointLLM setup cells above.
- *Part 2 · Our scans*: install file readers, connect Drive, find the scans, "what is in each file?" (points, colour,
  size), and **"See what the model will see"**: a picture of each cloud after `preprocess`.
- *Part 3 · Ask PointLLM*: start the worker, ask one question, then a **batch run** (every scan × every setting
  → CSV), a side-by-side comparison (one setting changed), optional free chat, and stop the model.

**Saves.** A CSV of answers per run. The scored copies are in `results/pointllm_open_questions/`
(`results/README.md` lists them).

**What it found** (`journal/02_pointllm.md`):
- Baseline, 18 Oct, 17 raw everyday scans, 3 questions: **26 of 51** answers correct.
- Colour and floor test (21 Oct), answers correct of 51: colour + floor kept 24, grey + floor kept 13, colour + floor
  removed 24, grey + floor removed 19. "Colour matters"; floor removal helps only grey scans.
- **Hand-cleaned** scans (23 Oct, majority over 3 seeds): colour 33/51, grey 32/51. "Cleaning is the biggest effect
  so far."
- **Bangladeshi objects** (25 Oct, 10 scans): colour **12/90**, grey **18/90** answers correct, against 65 % / 58 % for
  everyday objects. Often "right shape, wrong name": rehal → "bench with two side legs at 45 degrees".
- It found that **PointLLM isn't repeatable** without a seed (see [04_pointllm_inside.md](04_pointllm_inside.md)).

**Limitations.** Answers were scored **by hand** (a person read each answer and decided "correct"), so a different
scorer could get slightly different counts. Open answers are hard to score; that is why notebook 03 switched to
multiple choice.

---

## 02 · LiDAR vs photogrammetry: same point cloud?

**File:** `notebooks/02_lidar_vs_photogrammetry.ipynb` (Colab, CPU is fine). **Journal:**
`journal/01_scaniverse_lidar_vs_photogrammetry.md`.

**Question.** Scaniverse can scan with the iPhone's LiDAR sensor or with photos (photogrammetry). If both give about
the same cloud, teammates without a LiDAR phone can help.

**Settings.** `SCAN_A`, `SCAN_B`, `UP_AXIS`, `REMOVE_GROUND`, `GROUND_THRESHOLD_M = 0.02`, `N_POINTS = 20000`.

**Parts.** This notebook keeps its maths **visible in the cells** on purpose (`CLAUDE.md`: "maths we want to learn
from (e.g. ICP, metrics in notebook 02) stays visible").
- *Part 1 · Load and clean*: load both scans, make the point counts similar, remove the ground with a RANSAC plane
  fit, look, normalise (centre + unit sphere).
- *Part 2 · Align*: Kabsch/SVD (best rotation for matched point pairs), then **ICP** (Iterative Closest Point: match
  each point to its nearest neighbour, solve the best rotation, repeat), tried from several starting angles.
- *Part 3 · Measure*: where they differ (heatmap), Chamfer/Hausdorff distances, F-score at 1/2/5 % of the object size.

**What it found.** Only a **test on a synthetic chair** is recorded: "B rotated 70°, one leg removed: alignment was
recovered, F-score@0.02 = 0.96, the missing leg showed up clearly in the heatmap and in the Hausdorff distance (≈ 40
cm)" (journal 01). **There is no recorded result on real LiDAR vs photo scans.** The journal plans
`results/lidar_vs_photo.csv`, but that file doesn't exist. Treat this notebook as a finished tool that wasn't used for
a real comparison.

---

## 03 · Local objects: does PointLLM read the shape, or just guess?

**File:** `notebooks/03_pointllm_mcq_near_ood.ipynb` (Colab). **Journal:** `journal/05_near_ood_mcq.md`.
**Helpers:** `src/mcq_analysis.py`, `src/charts.py`.

**Question.** Open answers are hard to score. With **multiple choice** (4 options, one right) we can count exactly. And
with **blind inputs** (a sphere, random noise) we can tell whether PointLLM looks at the shape or just has a favourite
answer.

**Settings.** `LOCAL_DIR`, `EVERYDAY_DIR`, `COLOUR` (grey), `OPTIONS_FILE` (`data/mcq_options.csv`), `SEEDS` (0–4),
`BLIND_INPUTS`, `SCORE_BY` (`log_prob`), `CIRCULAR_EVAL`, `CAPTION_WORDS`, `K_NEIGHBOURS = 3`.

**How the multiple choice works.** PointLLM does not *write* an answer. The worker's `score` task asks: how likely is
each of the 4 answers, given this cloud? (`pointllm_helpers.score_answers`). The most likely one is the pick. This is
called **scoring by log-likelihood**.

**Parts.**
- *Part 3 · Are our scans out-of-distribution?* (a) Did PointLLM's training captions ever contain these words?
  (b) Fingerprint distance of each local scan to the everyday scans, and a 2D map.
- *Part 4 · Multiple choice + blind test*: build the tests, run → CSV, then four result cells (what it picked; better
  than guessing?; calibrated: how much did the real shape help?; which wrong answer does it fall for?), and optional
  CircularEval (let it write the letter, options rotated).
- *Part 5 · Save*, stop the model, how to read the results.

**Saves.** `results/pointllm_multiple_choice/` (raw scores, summary with p-values, per scan, calibrated, OOD distances,
training-word counts).

**What it found** (`journal/05_near_ood_mcq.md`): run 2 (short options), plain likelihood: everyday **15/17**, local
**0/14**. Calibrated: 11/17 and 3/14. In run 1, dividing scores by answer length picked the longest option 71 % of the
time even for blind inputs, which is why the notebooks now use plain `log_prob`.

**Limitations.** 14 local scans is a small test. Calibration (subtracting the blind-input score) helps some local
answers (0 → 3 of 14) but costs everyday ones (15 → 11 of 17); in notebook 04 journal 05 calls it "over-corrects".

---

## 04 · Far-OOD: objects with no look-alike in PointLLM's training

**File:** `notebooks/04_pointllm_far_ood.ipynb` (Colab). **Journal:** `journal/05_near_ood_mcq.md`. **Helpers:**
`src/ood_analysis.py`, `src/report_writer.py`, `src/charts.py`.

**Question.** "Near-OOD" objects (bodna, piri) look like things PointLLM knows (a jug, a stool). "Far-OOD" objects
(tubewell, sheel pata, rickshaw) have no Western look-alike. Is far-OOD harder? And does PointLLM *know* when it doesn't
know?

**Settings.** `EVERYDAY_DIR`, `NEAR_DIR`, `FAR_DIR`, `GROUP_OVERRIDES` (object → group, wins over the folder),
`SEEDS = [0, 1, 2]`, `CONFUSION_SEEDS = [0]`.

**Parts.**
- *Part 3 · OOD check*: caption words, fingerprint distance to the everyday scans, fingerprint map.
- *Part 4 · Multiple choice* (each object's own 4 options).
- *Part 5 · All-labels test*: every scan scored against **all 39 labels**, confusion matrices, and PointLLM's
  confidence (softmax share of the best label) as a second OOD score.
- *Part 6 · The report*: `report.md` + `report.pdf` + every figure and table in one run folder.

**Saves.** One folder per run, `RESULTS_DIR/<RUN_NAME>_<date>/`. The kept run is in `results/pointllm_far_ood/`
(run `far_ood_2026-11-07_1947`), report in `reports/2026-11-07_far_ood/`.

**What it found** (journal 05, everyday / near / far, as run):
- multiple choice: **18/20**, **0/14**, **0/8**
- fingerprint distance medians: 0.45 / 0.77 / 0.63
- PointLLM confidence medians: 0.84 / 0.53 / 0.37: it *is* less sure on our objects.
- Typical mistakes: tubewell → chair, rickshaw → tricycle.

`presentation/README.md` combines 03 and 04 into the headline "**18/20 vs 0/22**" (everyday vs all our objects).

**Limitation.** In this run thela gari was counted as far-OOD. `results/README.md`: "journal 05 has the numbers
regrouped with it as near-OOD", which changes the distance medians to 0.45 / 0.74 / 0.77.

---

## 06 · Fine-tuning a classifier head

**File:** `notebooks/06_finetune_head.ipynb`, made by `notebooks/make_06_finetune_head.py` (Kaggle GPU).
**Journal:** `journal/07_finetune_head.md`. **Helpers:** `src/finetune_data.py`, `src/embed_clouds.py`.

**Question.** PointLLM can't name our objects. Can a 3D model **learn** them, if we train only a small head on top of
its frozen encoder, using synthetic meshes made from web photos, and test on real scans?

**Why only a head?** (the notebook's own intro) Training all of PointLLM needs many GPUs. Point-BERT already turns a
shape into a 384-number fingerprint; if those fingerprints separate our classes, a small head is enough. This is
**transfer learning** with a **linear probe**-style head (see the glossary in [00_start_here.md](00_start_here.md)).

**The no-cheating rule.** Real scans are **test only, never training**. `src/build_dataset.py` stops if a real scan
matches a synthetic file, and Part B2 runs a leak check.

**Settings.** `DATASET_DIR`, `GROUPS = ["near", "far"]`, `EXCLUDE_CLASSES = ["matir_jug"]` (no real scan to test it),
`COLOUR = "grey"` (most real meshes lost their colour in Blender), `VIEWS = {"train": 10, "val": 2, "test": 10}`,
`SEEDS = [0, 1, 2]`, `EPOCHS = 60`, `BATCH_SIZE = 64`, `LEARNING_RATE = 1e-4`, `HIDDEN = 256`, `DROPOUT = 0.3`,
`WEIGHT_DECAY = 1e-4`, `REUSE_DIR` (`"auto"` = find saved fingerprints and skip the GPU part).

**Parts.**
- *A · Setup*: code, libraries, dataset, run folder.
- *B · Data*: choose files from `manifest.csv`, leak check, build the point clouds (`finetune_data.make_views`:
  random surface samples, small random turns, grey), look before you train.
- *C · Fingerprints* (GPU): `embed_clouds.py` runs in the PointLLM venv and writes `fingerprints.npz`:
  `(n_clouds, 384)`.
- *D · PyTorch*: the part written to teach the training loop. D1 pick one group, D2 standardise, D3 `Dataset`,
  D4 `DataLoader`, D5 the model (384 → 256 → 7), D6 loss + optimizer, D7 the loop, D8 train one group. Each cell's
  markdown explains the PyTorch step. [01_concepts.md](01_concepts.md) has a runnable miniature of the same loop.
- *E · Results*: loss curves, how fast each group converged, **the final exam on real scans**, a before/after
  picture, validation confusion matrix.
- *F · Save*, plus "Honest notes for the presentation".

**What it found** (`journal/07_finetune_head.md`, 20 real scans, lr 1e-4): near **11/13**, far **7/7**, top-3 20/20;
best validation accuracy 89 % near, 96–97 % far. After 23 more real scans were cleaned (43 scans): far 16/17, near
without hari 11/13, hari (labelled patil) 5/13. With hari left out as the team decided, `presentation/README.md` gives
**27/30**.

**Limitations.** Small real test sets (the journal gives 95 % Wilson ranges like 58–96 % for 11/13). Each group has its
own head, and notebook 06 is **told** which group a scan belongs to; the gate in notebook 09 is what chooses the group
automatically.

---

## 07 · Checking the result: baselines, uncertainty, calibration

**File:** `notebooks/07_finetune_checks.ipynb`, made by `make_07_finetune_checks.py` (Kaggle **CPU**, from saved
fingerprints). **Journal:** `journal/07_finetune_head.md`.

**Question.** Is 27/30 impressive, or would anything get that? A result means little without **baselines**.

**Settings.** Notebook 06's recipe (same `GROUPS`, `VIEWS`, `SEEDS`, `EPOCHS`, …) plus `KNN_K = 5` and
`OBJECTS = "scan"` (every scan is a different physical object, confirmed by the team on 2026-11-28).

**Parts.**
1. Setup. 2. **Three kinds of input for the same classifier**: the 384-number fingerprint, 6 simple shape numbers
(PCA shares, height, reach), and 54 shape-histogram numbers. 3. The same head for every input. 4. Two baselines with
no training: **kNN** on fingerprints and **always the most common class**. 5. The real test, per scan **and** per
object, with **Wilson ranges** (an honest range for a percentage measured on few examples). 6. Per-class metrics on
synthetic validation (precision, recall, F1). 7. **Calibration**: is "80 % sure" right 80 % of the time? (ECE,
expected calibration error). 8. Save, **including `heads.pt`**, the trained heads that notebooks 09/10 load.

**What it found** (journal 07, 43-scan run): far 16/17 head, 15/17 kNN, 8/17 six shape numbers, 1/17 most common
class; near without hari 11/13 head, 11/13 kNN, 8/13 shape numbers, 2/13 most common class. On the 30 scans,
`presentation/README.md`: head 27/30, kNN 26/30, 6 shape numbers 16/30.

**The honest reading.** The fingerprint does most of the work: kNN with **no training at all** is almost as good as the
head. The head's real value is a tidy probability per class. Calibration on real scans is worse than on synthetic
validation (`results/finetune_checks/checks_summary_2026-11-28.json`: ECE validation 0.066 / 0.056, real test
0.152 / 0.263 for near / far).

---

## 08 · Precompute the demo app's results

**File:** `notebooks/08_demo_cache.ipynb`, made by `make_08_demo_cache.py` (Kaggle GPU). **Output used by:** the web
app ([05_web_app.md](05_web_app.md)).

**Question.** Not an experiment: it produces the demo. PointLLM needs a big GPU, so the app can't run it live.
Notebook 08 runs everything once and saves the answers.

**Settings.**

```python
QUESTION_BEFORE = "What is this?"
QUESTIONS_AFTER = {
    "describe": "Describe this 3D object in detail.",
    "use": "What is this object used for, and how would someone use it?",
}
UNSURE_BELOW = 0.5            # below this confidence the prompt says "probably X, possibly Y"
ROTATION = "-90 deg about X"  # our Blender-exported real scans are Z-up; PointLLM gets them Y-up (like training)
COLOUR = "grey"
VIEWER_POINTS = 3000          # points per cloud in the app's 3D viewer (small = fast page)
SKIP_OBJECTS = ["hari"]
```

**What it does for each real test scan:**
1. our head's prediction, confidence and top 3 (from notebook 06's saved predictions);
2. PointLLM's answer to "What is this?" with no help (**before**);
3. PointLLM's answers to "describe" and "use" with our prediction and a **fact card** put into the prompt
   (**retrieval-augmented prompting**);
4. a 3,000-point copy of the cloud for the 3D viewer.

The injected context (`context(r)` in the notebook):

```python
if r.confidence >= UNSURE_BELOW:
    who = f"a {card['name']}"
else:
    who = f"probably a {card['name']}, possibly a {cards.loc[r.top3[1]['cls'], 'name']}"
return (f"Our 3D recognition model says this object is {who}. {card['what_it_is']} "
        f"It is used for: {card['used_for']}\n")
```

PointLLM still looks at the points and writes the answer itself; we only tell it what the object is.

**Saves.** `demo_cache.json` (fields: `made`, `unsure_below`, `questions`, `cards`, `scans`; each scan has `id`,
`file`, `group`, `true`, `predicted`, `confidence`, `top3`, `correct`, `answers`, `points`). A readable table of the
answers is in `results/demo_answers/demo_answers.csv` (30 scans).

**Limitations.** There is **no gate** in notebook 08: every scan is one of our local scans and the head always
answers. The answers are only as right as the head; when the head is wrong, PointLLM is told the wrong name and
describes the wrong object. Also, PointLLM sometimes adds invented "facts" even with a fact card (in
`demo_answers.csv`, scan 02 calls a bodna "a type of Indian musical instrument").

---

## 09 · Known objects: did fine-tuning make us forget chairs?

**File:** `notebooks/09_known_objects.ipynb`, made by `make_09_known_objects.py` (Kaggle GPU). **Journal:**
`journal/08_known_unseen_and_next_steps.md`. **Helpers:** `src/open_set.py`.

**Question.** PointLLM itself was never changed, so it can't forget. But our head is **closed-set**: it must call
*anything* one of its 7 classes. So a chair goes in, a rickshaw comes out. Does a **gate** (kNN distance to the
training clouds) fix that?

**Settings.**

```python
KNOWN_DIR = ""                  # folder with one subfolder per class: known/chair/Chair_01_cleaned.ply, ...
HEADS_FILE = ""                 # notebook 07's heads.pt. Not found -> retrain the heads on CPU (~1 min, same recipe)
FINGERPRINTS_DIR = ""           # notebook 06's fingerprints.npz + cloud_info.csv
VIEWS = 10
COLOURS = ["grey", "original"]
ASK_SEEDS = [0, 1, 2]
ROUTER_COLOUR = "original"      # which PointLLM answer the combined system (C) uses
GATE_K = 5                      # distance = average over the 5 most similar training clouds
GATE_KEEP = 0.95                # line drawn so 95 % of our own synthetic validation clouds count as "ours"
```

**Three measurements:** **A** PointLLM alone, **B** head alone, **C** head + gate + PointLLM (if the gate says "ours",
the head answers; otherwise PointLLM does).

**Parts.** A setup; B the new scans (look before you run, build the clouds); C fingerprints (GPU); D the head and gate
on CPU (load or rebuild heads, build the gate, B on known objects, does the gate separate known from local?);
E PointLLM alone (grey and colour); F the combined system, a chart, save.

**What it found** (`results/known_objects/.../summary_table.csv` and the correction in `journal/08`):
- everyday (known) objects, 17 scans: A **10/17**, B **0/17** (it can only answer one of our 7 classes), C **10/17**.
- our local scans, corrected without hari (30 scans): head **24/30**, but the gate keeps only **11/30**, so the system
  gets **11/30**. The gate's line was drawn on synthetic data and is **too strict for real scans**.
- Chairs fooled the head with high confidence: "Chair_01 → rickshaw 71 %" (journal 08).

**Limitation.** The run's own files count 43 local scans, because the fingerprints dataset labels the 13 hari scans
"patil". `results/README.md` warns about this; use the 30-scan numbers.

---

## 10 · Unseen objects, and *where* the model looks

**File:** `notebooks/10_unseen_objects.ipynb`, made by `make_10_unseen_objects.py` (Kaggle GPU). **Journal:**
journal 08.

**Questions.** (1) What happens with objects **nobody** taught the system (hari, matir cup, a wooden bench, a jug)? Does
the gate reject them? (2) **Which part** of a rickshaw makes the head say "rickshaw"?

**Settings** (from the generator):

```python
GATE_K = 5; GATE_KEEP = 0.95
ASK_SEEDS = [0, 1]
RUN_SALIENCY = True
SALIENCY_LOCAL = ["cng", "rickshaw", "thela_gari"]   # one real scan of each (if it exists)
SALIENCY_UNSEEN = ["boti"]
N_REGIONS = 16                  # cut each cloud into this many pieces
REPEATS = 3                     # the encoder is a little random; each cloud is embedded 3 times and averaged
DROP_STEPS = 4                  # point-drop test: remove the 1, 2, 3, 4 most important regions
RANDOM_ORDERS = 3               # ... and compare with 3 random orders
```

**Saliency, in plain words** (`open_set.py`, see [02](02_src_walkthrough.md)): cut the cloud into 16 regions; remove one
region at a time; see how much the head's confidence drops. Big drop = important region. The **point-drop test**
checks the map: remove the most important regions first and compare with removing random ones.

**Parts.** A setup and heads; B the scans and clouds (10 views each, plus saliency clouds); C fingerprints; D head and
gate on unseen objects; E saliency and point-drop; F PointLLM's own words; G figures.

**What it found** (journal 08, with hari treated as unseen):
- The **old gate** rejects 19 of 28 unseen scans, but it also rejects 19 of the 30 local scans: it rejects nearly
  everything. The head on its own is forced to name a local class for 28/28.
- Saliency on a rickshaw: confidence 0.96; 15 of 16 regions lower it when cut, the hood/canopy most (−0.074), and "the
  head never changes its answer". Removing important regions first: 0.96 → 0.83, random order 0.86–0.93.
- Saliency on a thela gari: the head says **rehal** 0.88, which is wrong, so that map explains a mistake.
- No real CNG scan exists, so no CNG map.

**Limitations.** The notebook's own AUROCs (gate 0.71, head confidence 0.76) "have hari on both sides" (journal 08).
The automatic PointLLM verdict only matches object names, so every "use" answer counts as wrong and "bench" was missed
for the wooden bench (`results/README.md`). The saliency effects are small (biggest single drop 7 points).

---

## 11 · Embedding map

**File:** `notebooks/11_embedding_map.ipynb`, made by `make_11_embedding_map.py` (Colab, CPU). **Journal:** journal 08.

**Question.** Where do our scans sit in PointLLM's "shape space"? Are real scans close to the synthetic meshes of the
same class? Where do unseen objects land?

**Settings.** `INPUT_DIR` (a Drive folder holding the three `.npz` files), `UNSEEN_CLASSES` (`""` = all), `SEED = 0`,
`OUT_DIR`.

**Parts.** 1 connect Drive; 2 code and libraries; 3 find `fingerprints.npz`, `known_fingerprints.npz`,
`unseen_fingerprints.npz`; 4 run `src/embedding_map.py`; 5 look at the maps; 6 the numbers; 7 save.

**What it found** (`results/embedding_map/summary.json`): real↔synthetic same class **0.78** vs synthetic↔synthetic
**0.59** (a real-to-synthetic gap), but 20 of 30 real scans are still nearest a mesh of their own class. Unseen objects
sit about as close to the training data as our own real scans (median 0.54 vs 0.51), which explains why a distance
gate struggles. Details in the `embedding_map.py` section of [02](02_src_walkthrough.md).

---

## Other notebooks in the folder

- `triposr.ipynb`: web photos → TripoSR meshes → 8,192-point clouds (Colab T4). This made the synthetic training data.
  Journal 06: 675/675 photos turned into meshes, 602 (89 %) watertight; the first run had background removal off.
- `rgb2point.ipynb`, `RGB2Point_Bangladesh_Object_PointCloud_Dataset.ipynb`, `test/rgb2point_sanity_test.ipynb`:
  Shahedul's RGB2Point experiment (journal 06). Its released checkpoint only knows chairs, airplanes and cars, so our
  objects came out chair-shaped; it was not used for training.
