# 06 · Exercises (with solutions)

Fifteen small exercises, from easy to harder. Each one teaches one piece of the project by **changing or running real
code from `src/`**. Try each one before opening the solution.

## Before you start

Run everything from the **repository root**, and let Python find `src/`:

```bash
pip install numpy pandas scipy scikit-learn trimesh plyfile matplotlib
# exercise 15 also needs PyTorch (CPU is enough): pip install torch
```

```python
import sys; sys.path.insert(0, "src")
```

**You don't need our scans.** Real scans live on Google Drive, never in git (`CLAUDE.md`). Exercise 1 makes a fake
"scan" file you can use everywhere. If you have a real scan (for example `Chair_01_cleaned.ply`), use it instead.

Exercises 1–14 were run while writing this page and gave the outputs shown. Exercise 15 wasn't run, because
PyTorch couldn't be installed in that environment and the fingerprints file isn't in git; check it yourself.

---

## Easy

### 1 · Make a test scan and load it

Make a box 0.4 × 0.4 × 1.0 m (tall in **z**, like a Scaniverse PLY, which is Z-up) and save it as `test_scan.ply`.
Load it with `pc_io.load_points` and print the shapes of what comes back.

<details><summary>Solution</summary>

```python
import sys; sys.path.insert(0, "src")
import trimesh
from pc_io import load_points

box = trimesh.creation.box(extents=[0.4, 0.4, 1.0])   # x, y, z sizes in metres
box.export("test_scan.ply")

xyz, rgb, info = load_points("test_scan.ply")
print(xyz.shape, rgb, info)        # (100000, 3) None {'kind': 'mesh', 'faces': 12}
```

The file is a **mesh** (it has triangles), so `load_points` samples `MESH_SAMPLES = 100_000` points on its surface.
`rgb` is `None` because the box has no colour. A Scaniverse point-cloud PLY (no triangles) would come back with as many
points as the file has.
</details>

### 2 · Read scan names

What does `pc_io.parse_scan_name` return for `Chair_01_cleaned.ply`, `Thela_Gari_2.obj`, `rickshaw_lidar_01.ply` and
`Matir_Cup_1.ply`? Why is `Matir_Cup_1` not read as object "matir", method "cup"?

<details><summary>Solution</summary>

```python
from pc_io import parse_scan_name
for name in ["Chair_01_cleaned.ply", "Thela_Gari_2.obj", "rickshaw_lidar_01.ply", "Matir_Cup_1.ply"]:
    print(name, parse_scan_name(name))
```

`object` comes out as `chair`, `thela_gari`, `rickshaw`, `matir_cup`; only the rickshaw has a method (`lidar`). A word
only counts as the method if it is in `METHODS = {"lidar", "photo", "detail", "area", "speed"}`. Before that fix,
`Matir_Cup_1` was split wrongly (`journal/02_pointllm.md`, 21 Oct).
</details>

### 3 · What PointLLM will see

Run `pointllm_helpers.preprocess` on your test scan. Check: the shape, that the centre is at (0, 0, 0), and that the
farthest point is at distance 1.

<details><summary>Solution</summary>

```python
import numpy as np
from pointllm_helpers import preprocess

cloud, has_color = preprocess("test_scan.ply")
print(cloud.shape, has_color)                       # (8192, 6) False
xyz, rgb = cloud[:, :3], cloud[:, 3:]
print(xyz.mean(axis=0).round(6))                    # ≈ [0, 0, 0]
print(np.linalg.norm(xyz, axis=1).max())            # 1.0
print(np.unique(rgb))                               # [0.5]: no colour in the file, so grey
```

(8192, 6) = 8,192 points × (x, y, z, r, g, b). This step takes a few seconds: numpy farthest point sampling over 40,000
points is slow-ish.
</details>

### 4 · Colour vs grey: only the colour changes

Give the box a colour, then preprocess it twice, once with `colour="original"` and once with `colour="grey"`, same
seed. Show that the positions are identical and only the colours differ. Why did the team want that?

<details><summary>Solution</summary>

```python
box = trimesh.creation.box(extents=[0.4, 0.4, 1.0])
box.visual.vertex_colors = [200, 30, 30, 255]           # red
box.export("red_box.ply")

a, _ = preprocess("red_box.ply", colour="original", seed=0)
b, _ = preprocess("red_box.ply", colour="grey", seed=0)
print(np.array_equal(a[:, :3], b[:, :3]))              # True: same points
print(a[0, 3:], b[0, 3:])                               # red-ish vs [0.5 0.5 0.5]
```

If anything except colour changed, a difference in PointLLM's answers couldn't be blamed on colour. This is "one change
at a time" (`journal/02_pointllm.md`, colour test).
</details>

---

## Medium

### 5 · Z-up vs Y-up

Your box is tall along **z**. PointLLM was trained on Y-up objects. Preprocess it with `rotation="None"` and with
`rotation="-90 deg about X"`, and print the size of the cloud along x, y, z each time.

<details><summary>Solution</summary>

```python
for rot in ["None", "-90 deg about X"]:
    c, _ = preprocess("test_scan.ply", rotation=rot)
    size = c[:, :3].max(axis=0) - c[:, :3].min(axis=0)
    print(rot, size.round(2))
# None             → biggest size along z
# -90 deg about X  → biggest size along y: the box now stands up the way PointLLM expects
```

A rotation by −90° about X sends (x, y, z) to (x, z, −y): the old height (z) becomes the new y. If you forget this,
PointLLM sees our objects lying on their side (journal 02: a table was called "a bar stool tipped onto its side").
</details>

### 6 · One speck ruins the scale

Add 20 points 5 m away from the box (a "speck", like the dust Scaniverse sometimes captures). Preprocess with
`specks="kept"` and with `specks="removed"`. Compare how big the box is in the unit sphere.

<details><summary>Solution</summary>

```python
import trimesh
xyz, _, _ = load_points("test_scan.ply")
speck = np.random.default_rng(0).normal([5, 0, 0], 0.01, size=(20, 3))
both = np.vstack([xyz, speck]).astype(np.float32)
trimesh.PointCloud(both).export("speck_scan.ply")      # a point-cloud PLY, no triangles

for s in ["kept", "removed"]:
    c, _ = preprocess("speck_scan.ply", specks=s)
    print(s, np.ptp(c[:, :3], axis=0).round(2))
```

With the speck kept, the farthest point is the speck, so dividing by it shrinks the box to a small blob near one end.
With it removed (`cleanup.remove_specks`: 10 cm cubes, pieces under 1 % of the points dropped), the box fills the
sphere again. This is exactly why `CLAUDE.md` says `SPECKS` defaults to "removed".
</details>

### 7 · Farthest point sampling vs random sampling

From the 100,000 box points, pick 1,000 with `farthest_point_sample` and 1,000 at random. For each set, measure the
**largest hole**: the biggest distance from any of the 100,000 points to its nearest chosen point. Which set covers
the box better?

<details><summary>Solution</summary>

```python
from scipy.spatial import cKDTree
from pointllm_helpers import farthest_point_sample

xyz, _, _ = load_points("test_scan.ply")
rng = np.random.default_rng(0)
fps = xyz[farthest_point_sample(xyz[:20000], 1000)]       # on 20,000 points to keep it quick
rnd = xyz[rng.choice(len(xyz), 1000, replace=False)]
for name, pts in [("fps", fps), ("random", rnd)]:
    print(name, cKDTree(pts).query(xyz)[0].max().round(3))
```

FPS gives the smaller "largest hole": it spreads points evenly, which is why both `preprocess` and Point-BERT use it.
Its start point is random, which is where PointLLM's randomness comes from ([04_pointllm_inside.md](04_pointllm_inside.md)).
</details>

### 8 · Cosine distance and `unit`

Make 5 random "fingerprints" of shape (5, 384). Use `open_set.unit` with their own mean and std. Check that every row
has length 1, and that `1 - a @ b.T` equals the cosine distance from `scipy.spatial.distance.cosine`.

<details><summary>Solution</summary>

```python
from scipy.spatial.distance import cosine
from open_set import unit

x = np.random.default_rng(0).normal(size=(5, 384))
mean, std = x.mean(axis=0), x.std(axis=0) + 1e-6
u = unit(x, mean, std)
print(np.linalg.norm(u, axis=1).round(6))               # [1. 1. 1. 1. 1.]
z = (x - mean) / std
print(round(1 - u[0] @ u[1], 6), round(cosine(z[0], z[1]), 6))   # the same number
```

Once every vector has length 1, the dot product **is** the cosine similarity, so one matrix product gives all
similarities at once. The gate uses this trick.
</details>

### 9 · A kNN classifier by hand

Make two clusters of fake fingerprints, 20 labelled "van" around +1 and 20 labelled "cup" around −1 (384 numbers each).
Classify 3 new points by majority vote of their 5 nearest neighbours (cosine distance), in plain numpy.

<details><summary>Solution</summary>

```python
rng = np.random.default_rng(1)
train = np.vstack([rng.normal(+1, 1, (20, 384)), rng.normal(-1, 1, (20, 384))])
labels = np.array(["van"] * 20 + ["cup"] * 20)
new = np.vstack([rng.normal(+1, 1, (2, 384)), rng.normal(-1, 1, (1, 384))])

t = train / np.linalg.norm(train, axis=1, keepdims=True)
n = new / np.linalg.norm(new, axis=1, keepdims=True)
dist = 1 - n @ t.T                                       # (3, 40)
nearest = np.argsort(dist, axis=1)[:, :5]                # 5 closest training points per row
votes = labels[nearest]                                   # (3, 5)
print([pd.Series(v).mode()[0] for v in votes])            # ['van', 'van', 'cup']
```

(`import pandas as pd` first.) This is the "fingerprint + kNN, no training" baseline of notebook 07, which got 26/30
next to the head's 27/30 (`presentation/README.md`).
</details>

### 10 · AUROC three ways

Scores for unseen objects (should be rejected): `[0.9, 0.8, 0.7]`; for our objects: `[0.1, 0.2, 0.75]`. Compute the
AUROC (a) by counting pairs by hand, (b) with `open_set.auroc`, (c) with `sklearn.metrics.roc_auc_score`.

<details><summary>Solution</summary>

```python
from sklearn.metrics import roc_auc_score
from open_set import auroc

pos, neg = [0.9, 0.8, 0.7], [0.1, 0.2, 0.75]
pairs = [(p > n) + 0.5 * (p == n) for p in pos for n in neg]
print(sum(pairs) / len(pairs))                            # 8/9 = 0.889
print(auroc(pos, neg))                                    # 0.889
print(roc_auc_score([1, 1, 1, 0, 0, 0], pos + neg))      # 0.889
```

Only one pair is in the wrong order (0.7 < 0.75), so 8 of 9 pairs are right. AUROC = "the chance that a random unseen
object scores higher than a random one of ours". 1.0 is perfect, 0.5 is a coin.
</details>

---

## Harder

### 11 · Build a gate and check its promise

Make fake training fingerprints (500 × 384) and validation fingerprints (100 × 384) from the same distribution, plus
50 "unknown" ones from a shifted distribution. Fit `open_set.fit_gate` and check: (a) about 95 % of the validation
clouds are under the line; (b) how many unknowns are rejected; (c) the AUROC.

<details><summary>Solution</summary>

```python
from open_set import fit_gate, gate_distance, auroc

rng = np.random.default_rng(0)
centres = rng.normal(0, 3, (7, 384))                     # 7 classes
def sample(n, shift=0):
    return centres[rng.integers(7, size=n)] + rng.normal(0, 1, (n, 384)) + shift
train, val = sample(500), sample(100)
unknown = rng.normal(0, 3, (50, 384)) + rng.normal(0, 1, (50, 384))   # not near any class centre

gate = fit_gate(train, val, k=5, keep=0.95)
d_val, d_unk = gate_distance(gate, val), gate_distance(gate, unknown)
print("line", round(gate["threshold"], 3))
print("val kept", (d_val <= gate["threshold"]).mean())       # ≈ 0.95 by construction
print("unknown rejected", (d_unk > gate["threshold"]).mean())
print("AUROC", auroc(d_unk, d_val))
```

On fake data like this the gate looks perfect. On real scans it wasn't: notebook 09's line (drawn on synthetic
validation clouds, like here) kept only 11 of 30 real local scans (journal 08). The lesson: a line drawn on synthetic
data assumes real scans look like synthetic ones, and they don't (the real↔synthetic gap in
`results/embedding_map/summary.json`: 0.78 vs 0.59).
</details>

### 12 · Does the answer mention the object?

Notebook 10 scores PointLLM's words with `open_set.mentions`. Test it on: "This is a chair.", "Two chairs and a
table", "A chairman sits here", "It's a bench-like seat" with the words `["chair"]` and `["bench"]`. Then explain why
`results/README.md` says notebook 10's verdict "missed 'bench' for the wooden bench".

<details><summary>Solution</summary>

```python
from open_set import mentions
answers = ["This is a chair.", "Two chairs and a table", "A chairman sits here", "It's a bench-like seat"]
for a in answers:
    print(a, "|", mentions(a, ["chair"]), mentions(a, ["bench"]))
# True False / True False / False False / False True
```

`\bchair(s|es)?\b` matches whole words only, with an optional plural. "chairman" isn't a match (good). "bench-like" is,
because "-" is a word boundary. The missed bench was a different problem: the accepted words come from
`data/unseen_objects.csv`, and the bench class (`wooden_benched`) isn't in that file. `kaggle/README.md` says that for
such a class "only its own name counts as a correct PointLLM answer", so a correct answer "bench" never matched.
Name matching can't judge meaning: every "what is it used for?" answer counts as wrong.
</details>

### 13 · Cut a cloud into regions (saliency, part 1)

Preprocess the test scan, then use `open_set.regions(xyz, 16)` to split it into 16 regions. How many points does each
region get? Then use `open_set.without_regions` to remove region 0, and check the result still has shape (8192, 6) and
lies in the unit sphere.

<details><summary>Solution</summary>

```python
from open_set import regions, without_regions

cloud, _ = preprocess("test_scan.ply", rotation="-90 deg about X")
labels = regions(cloud[:, :3], 16)
print(np.bincount(labels))                    # 16 counts that add up to 8,192 (roughly even)
cut = without_regions(cloud, labels, [0])
print(cut.shape, np.linalg.norm(cut[:, :3], axis=1).max())   # (8192, 6) 1.0
```

The gap is filled by **repeating** remaining points, so the model still gets 8,192 points. That is one honest
weakness of occlusion saliency: the encoder sees a cloud with duplicated points, which it never saw in training, and
the re-scaling changes the object's size slightly. The confidence drop mixes "this part mattered" with "this input
looks odd".

Part 2 (needs the GPU and the encoder, so only on Kaggle): notebook 10 embeds each cut cloud, asks the head, and
records the confidence drop per region (`results/unseen_objects/.../saliency_drops.csv`).
</details>

### 14 · Recount the head's results from the saved CSV

`results/finetune_head/head_test_predictions_lr1e-4_2026-11-28.csv` has one row per real test scan. Count the correct
answers per group and check them against `journal/07_finetune_head.md`. Then do the same for the 43-scan file and find
where the 13 hari scans went.

<details><summary>Solution</summary>

```python
import pandas as pd
p = pd.read_csv("results/finetune_head/head_test_predictions_lr1e-4_2026-11-28.csv")
print(p.groupby("group").correct.agg(["sum", "count"]))          # far 7/7, near 11/13
q = pd.read_csv("results/finetune_head/head_test_predictions_lr1e-4_43scans_2026-11-28.csv")
print(q.groupby("group").correct.agg(["sum", "count"]))          # far 16/17, near 16/26
print(q[q.scan.str.lower().str.startswith("hari")][["scan", "true", "predicted", "correct"]])
```

Near 16/26 = 11/13 real near objects + 5/13 hari. The hari rows have `true = patil`: the dataset labelled the hari
plates as patil, which is the double counting that `CLAUDE.md` and journal 08 warn about. With hari left out you get the
30-scan numbers used in the presentation.
</details>

### 15 · Retrain the head with a different hidden size

The head is 384 → **256** → 7. Retrain it with `hidden=64` and `hidden=1024` from the saved fingerprints, and compare
real-scan accuracy. Use `open_set.train_heads` and `open_set.head_probs`.

You need two files from the private Kaggle dataset `localpoint3d-fingerprints-run1` (notebook 06's output):
`fingerprints.npz` and `cloud_info.csv`. Ask Mosabbir for access, or attach the dataset to a Kaggle CPU notebook.

<details><summary>Solution</summary>

```python
import os
import numpy as np, pandas as pd
from open_set import train_heads, head_probs

vectors = np.load("fingerprints.npz")["vectors"]           # (n_clouds, 384), one row per cloud
info = pd.read_csv("cloud_info.csv")                        # one row per cloud: path, group, cls, split, ...
# same filter as notebook 09; keep the original index, because train_heads does vectors[rows.index]
info = info[info.group.isin(["near", "far"]) & (info.cls != "matir_jug")]

def is_hari(path):                                          # hari is labelled patil in this dataset
    return os.path.basename(path).lower().startswith("hari")

for hidden in [64, 256, 1024]:
    heads = train_heads(vectors, info, ["near", "far"], hidden=hidden)   # 3 seeds x 60 epochs each, CPU
    for group, head in heads.items():
        test = info[(info.group == group) & (info.split == "test") & ~info.path.map(is_hari)]
        probs = head_probs(head, vectors[test.index])       # (n_test_clouds, 7), averaged over 3 seeds
        # one answer per scan: average the probabilities of its views (test-time augmentation)
        per_scan = pd.DataFrame(probs, index=test.path.values).groupby(level=0).mean()
        answer = per_scan.values.argmax(axis=1)
        truth = test.groupby("path").cls.first().loc[per_scan.index]
        right = sum(head["classes"][a] == t for a, t in zip(answer, truth))
        print(f"hidden {hidden:4d} {group}: {right}/{len(truth)}")
```

The loading lines are the same as notebook 09 (`make_09_known_objects.py`) and `src/gate_recalibration.py`. The
per-scan averaging is our reconstruction of notebook 06's real-scan test, not copied from it.

**What to expect, and how to read it.** We have no recorded result for other hidden sizes, so there is no "right
answer" to compare with. Think about it this way: with only ~30 real test scans, a difference of 1 scan is 3 points of
accuracy, well inside the Wilson ranges in journal 07. And kNN with no training already gets 26/30. So if all three
sizes land within a scan or two of each other, the honest conclusion is "the hidden size doesn't matter much here; the
fingerprint does the work".
</details>
