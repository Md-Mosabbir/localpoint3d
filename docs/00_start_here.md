# 00 · Start here

These docs are for someone who did **not** write this code and wants to be able to explain every part of it
to a teacher, and change it with confidence. You need basic Python, a little NumPy and a little PyTorch.
Everything else is explained on the way.

> **Ground rules for every number in these docs.** Each result is copied from a file in `journal/`, `results/`
> or `presentation/`, and the file is named next to it. If a doc doesn't name a source for a number, treat
> that as a bug in the doc. Where we are not sure what code does, we say so.

---

## 1 · The project in plain words

**The question.** Big 3D AI models are trained on Western 3D data (ModelNet40, ShapeNet, Objaverse). Can one of
them recognise everyday **Bangladeshi** objects: a rickshaw, a thela gari (hand cart), a bodna (spouted water pot),
a piri (low kitchen stool), a tubewell?

**The model we test.** [PointLLM](https://github.com/OpenRunsen/PointLLM) (weights `RunsenXu/PointLLM_7B_v1.2`).
It looks at a 3D point cloud and answers questions about it in English. Inside, it has three parts:

1. **Point-BERT**, a 3D encoder: turns the points into 513 "tokens" of 384 numbers each.
2. a **projector**: turns those tokens into the kind of numbers a language model reads.
3. **Vicuna-7B**, a language model: writes the answer.

**What we found first.** Out of the box, PointLLM picked the right answer for **18/20 everyday objects** (chairs,
cups) but **0/22 Bangladeshi objects** in a 4-option multiple-choice test (`presentation/README.md`, from
`journal/05_near_ood_mcq.md`). It maps our objects onto familiar Western things: a tubewell became "a toy gun" (`presentation/README.md`).

**What we built.** We can't retrain a 7-billion-number model on a free GPU, so we did something much cheaper:

1. Keep PointLLM's 3D encoder **frozen** (we never change it), and use it only to turn each cloud into a
   **fingerprint**: the average of its 513 tokens, so 384 numbers.
2. Train a **small classifier ("head")** on those fingerprints: 384 → 256 → 7 numbers, one head for "near"
   objects (household) and one for "far" objects (outdoors and vehicles), 7 classes each.
3. We have very few real scans, so the head is trained only on **synthetic 3D meshes** that TripoSR made from
   web photos. Real iPhone scans are used **only for testing**, never for training.
4. A **gate** checks "is this one of our 14 local objects at all?" by measuring how far the fingerprint is from
   the training fingerprints (k-nearest-neighbour distance). If it is too far, the head is not asked.
5. For the demo, the head's label plus a short **fact card** is pasted into PointLLM's prompt, and PointLLM writes
   the description (a simple form of retrieval-augmented generation, RAG).

**The headline result.** The head named **27/30 real scanned objects** correctly (far 16/17, near 11/13; 95 %
range 74–97 %), each scan being a different physical object (`presentation/README.md`, from
`journal/07_finetune_head.md`). A kNN on the same fingerprints, with no training at all, got 26/30, and a
classifier on 6 simple shape numbers got 16/30 (same sources). So most of the power is in the frozen encoder,
and the honest lesson is "the frozen fingerprints already separate our shapes; the head just reads them out".

---

## 2 · The whole pipeline in one picture

```
 iPhone (Scaniverse app, LiDAR or photos)
        │  export as Mesh: .ply (Z-up) or .obj (Y-up)          ← never as Gaussian splat
        ▼
 Blender: delete floor, walls, stray specks  →  Thela_Gari_1_cleaned.ply
        │
        ▼
 src/pc_io.py  load_points / sample_surface          mesh → (N, 3) xyz + (N, 3) rgb
        │
        ▼
 src/finetune_data.py  make_views                     8,192 surface points, turned Y-up,
 (or src/pointllm_helpers.py  preprocess)             random spin + small tilt, unit sphere,
        │                                             grey colour                → (8192, 6)
        ▼
 Point-BERT (frozen, inside PointLLM)                 512 patches + 1 summary token → (513, 384)
        │  src/embed_clouds.py / pointllm_helpers.embed
        ▼
 mean over the 513 tokens = FINGERPRINT                                           → (384,)
        │
        ├──────────────► GATE  (src/open_set.py fit_gate / gate_distance)
        │                 kNN-5 cosine distance to training fingerprints
        │                 distance > line?  ──yes──►  "not ours" → PointLLM answers on its own
        │                        │ no
        │                        ▼
        ├──────────────► HEAD  (MLP 384 → 256 → 7, one per group, 3 seeds averaged)
        │                 softmax → class + confidence + top 3       e.g. thela_gari 0.81
        │                        │
        │                        ▼
        │                 fact card (data/demo_fact_cards.csv)
        │                 "Our 3D recognition model says this object is a hand cart. …"
        │                        │
        ▼                        ▼
 PointLLM = Point-BERT → projector → Vicuna-7B  ───►  English description
   (sees the same points + our label in the prompt)
```

Where each box lives: see `02_src_walkthrough.md` (the `src/` files) and `03_notebooks_walkthrough.md` (which
notebook runs which box).

> **Honest note.** The full chain "gate → head → PointLLM with fact card" is not one program. The gate and head
> run in notebooks 09/10 (`src/open_set.py`). The fact-card prompting runs in notebook 08, which uses the head's
> saved predictions and, as far as we can see in `make_08_demo_cache.py`, applies no gate. The web app replays
> notebook 08's cached answers, and nothing in `web/` mentions a gate (searched for the word). The better,
> recalibrated gate (`src/gate_recalibration.py`) exists only as a laptop analysis so far: `CLAUDE.md` says
> "Notebooks 09/10 and the web app still use the old gate".

---

## 3 · Reading order

| Order | File | Read it when you want to… |
|---|---|---|
| 1 | `00_start_here.md` (this file) | get the big picture and the vocabulary |
| 2 | `01_concepts.md` | refresh NumPy shapes, point clouds, rotations, cosine distance, kNN, tokens, the PyTorch loop |
| 3 | `04_pointllm_inside.md` | understand the model we use and how our code talks to it |
| 4 | `02_src_walkthrough.md` | understand every Python file in `src/`, function by function |
| 5 | `03_notebooks_walkthrough.md` | understand what each experiment asked, did and found |
| 6 | `05_web_app.md` | understand the demo website |
| 7 | `06_exercises.md` | check yourself with 15 exercises (solutions included) |

The project's own notes are worth reading too: `CLAUDE.md` (conventions and facts), `README.md`,
`journal/` (one file per topic, dated entries, the reasoning behind every decision), `results/README.md`
(what each results folder holds) and `presentation/README.md` (headline numbers for the demo).

---

## 4 · Glossary

Short definitions, in the order you'll meet them. Shapes are written like `(8192, 3)` = 8,192 rows, 3 columns.

**Point cloud.** A list of 3D points. In code: a NumPy array of shape `(N, 3)` (x, y, z), often with a second
`(N, 3)` array of colours (r, g, b). PointLLM's input is `(8192, 6)`: xyz and rgb side by side.

**Mesh.** A surface made of triangles. Our cleaned scans and the TripoSR objects are meshes; we turn them into
point clouds by picking random points on the triangles (`pc_io.sample_surface`).

**Unit sphere.** After moving the cloud's centre to (0, 0, 0), we divide every point by the distance of the
farthest point, so every point lies inside a ball of radius 1. Every model we use expects this, so size and
position don't matter, only shape.

**Farthest point sampling (FPS).** A way to pick k well-spread points: start at one point, then repeatedly add the
point that is farthest from everything chosen so far. Point-BERT uses it to pick 512 patch centres. Its first point
is chosen at random, which is why PointLLM gives slightly different answers on different runs (see
`04_pointllm_inside.md`).

**kNN (k nearest neighbours).** For a query, find the k most similar items in a reference set. Used here as a
classifier (vote of the 5 nearest training fingerprints) and as a distance (average distance to the 5 nearest).

**Token.** One small chunk of input that a transformer works on. For text, a piece of a word. For Point-BERT, one
patch of 32 neighbouring points (per the Point-BERT paper; not checked in our code), described by 384 numbers.

**Embedding.** A list of numbers that describes something so that similar things get similar numbers.

**Fingerprint.** Our name for the embedding of a whole point cloud: the mean of Point-BERT's 513 tokens, shape
`(384,)`. Code: `pointllm_helpers.embed`, `embed_clouds.py`.

**Encoder.** The part of a model that turns raw input into embeddings (here Point-BERT).

**Projector.** In PointLLM, the small network that turns Point-BERT's 384-number tokens into the larger vectors
Vicuna reads ("point tokens"). We never touch it.

**Frozen.** A model part whose weights are not changed by training. Our Point-BERT is frozen: we only read from it.

**Head.** A small network put on top of a (frozen) encoder to do one job, here: pick one of 7 classes. Ours is
`Linear(384→256) → ReLU → Dropout(0.3) → Linear(256→7)`.

**Linear probe.** A head that is a single linear layer. Ours has one hidden layer, so strictly it is a small MLP
probe, but the idea is the same: test what the frozen embedding already "knows".

**Fine-tuning vs transfer learning.** Transfer learning = reuse a model trained on one task for another.
Fine-tuning = change the reused model's own weights on the new data. We do transfer learning with a frozen encoder
and train only the head; the notebooks call it "fine-tuning the head". LoRA (below) would be true fine-tuning.

**Logits.** The raw scores a classifier outputs, one per class, any real number. The biggest is the guess.

**Softmax.** Turns logits into probabilities that add up to 1: `exp(z_i) / sum(exp(z))`.

**Loss.** One number that says how wrong the model is. We use **cross-entropy**: `−log(probability of the right
class)`. Perfect = 0; guessing evenly among 7 classes gives `ln 7` ≈ 1.95, which notebook 06 draws as a dotted
"guessing" line on its loss plot.

**Optimizer.** The rule that changes the weights to lower the loss. We use **AdamW** (Adam with weight decay).

**Epoch.** One pass over all training examples. We train 60 epochs.

**Batch.** A small group of examples processed together (64 here). One optimizer step per batch.

**Dropout.** During training, randomly switch off a share (30 %) of the hidden numbers, so the network can't lean
on any single one. Off at test time (`model.eval()`).

**Overfitting.** Learning the training examples by heart instead of the general pattern: training loss keeps
falling while validation loss rises. Seen in our runs (`journal/07_finetune_head.md`), which is why we keep the
epoch with the lowest validation loss.

**Validation set.** Examples held back from training and used to pick settings and checkpoints. Ours: 20 % of
the synthetic meshes per class. The real scans are a separate **test** set.

**AUROC.** "Area under the ROC curve": the chance that a randomly chosen item that should be rejected gets a
higher score than a randomly chosen item that should be kept. 1.0 = perfect separation, 0.5 = a coin flip
(`open_set.auroc`).

**OOD / open-set.** OOD = out-of-distribution: inputs unlike the training data. Open-set recognition = a classifier
that can also say "none of my classes". **Near-OOD** objects look like something familiar (bodna ≈ teapot);
**far-OOD** objects have no familiar look-alike (tubewell, CNG).

**Gate.** Our "is this one of ours?" check before the head: if the kNN distance to the training fingerprints is
above a line (threshold), the scan is rejected.

**UMAP / t-SNE.** Two methods that squash high-dimensional points (384 numbers) into 2D for a picture, trying to
keep neighbours together. Distances on these maps are **not** reliable, so we measure distances in 384D
(`src/embedding_map.py`).

**RAG (retrieval-augmented generation).** Give a language model extra facts in its prompt, retrieved from
somewhere else, so it can answer about things it never learned. Ours: the head's label + a fact card from
`data/demo_fact_cards.csv` (notebook 08).

**LoRA (Low-Rank Adaptation).** A cheap way to fine-tune a big model: freeze its weights and train small extra
matrices added to some layers. Discussed as a next step (`journal/08_known_unseen_and_next_steps.md`), **not
done** in this repo.

---

## 5 · Where things are

```
CLAUDE.md          conventions, facts, plan   README.md      short overview
src/               reusable Python (18 files)            → 02_src_walkthrough.md
notebooks/         01–04 (Colab), 06–11 (Kaggle/Colab)   → 03_notebooks_walkthrough.md
  make_NN_*.py     generators for notebooks 06–11: edit these, not the .ipynb
kaggle/            per-notebook push folders + README (how to run on Kaggle)
data/              CSVs: answer options, fact cards, known/unseen classes, image search phrases
journal/           research log, one file per topic
results/           tables and figures worth keeping, one folder per test
reports/           auto-written reports (md + pdf) per run
presentation/      slides, demo script, headline numbers
web/               the demo website (Next.js)      → 05_web_app.md
app/               plain-HTML backup of the same demo
archive/           old notebooks, read only
```

Scans, model weights and web photos are **never** in git (they live on Google Drive and Kaggle).
