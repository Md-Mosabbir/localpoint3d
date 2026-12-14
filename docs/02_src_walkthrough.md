# 02 · Walkthrough of `src/`

One section per file in `src/`, in the order data flows through the project. Each section gives: **purpose**,
**where it is used**, **inputs and outputs** (with shapes), then **every function**: what it does, why it exists,
the key lines, and a "try it" snippet where one is practical.

How to run the "try it" snippets: from the repo root,

```bash
cd src
python3 -c "..."      # or start python3 here, so `import pc_io` etc. work
```

Most files need only `numpy` (+ `trimesh`, `plyfile`, `pandas`, `scipy`, `scikit-learn`, `matplotlib`). Anything that
touches PointLLM needs a GPU and the special Python 3.10 environment (see `04_pointllm_inside.md`); those snippets are
marked **GPU only**. You don't have the scans in git (they live on Google Drive and Kaggle), so snippets that need a
file say `path/to/scan.ply`: use any `.ply`/`.obj` you have.

> **Convention used below.** `file.py:function_name` points at a function. Quoted lines are copied from the code;
> `...` means lines were left out.

| File | One-line job | Runs on |
|---|---|---|
| `pc_io.py` | load any 3D file into numpy arrays | anywhere |
| `cleanup.py` | find "up", remove the floor, remove stray specks | anywhere |
| `pointllm_helpers.py` | 8,192-point input for PointLLM; ask / score / embed | preprocessing anywhere, model GPU |
| `pointllm_worker.py` | keeps PointLLM loaded, answers JSON requests | GPU, venv |
| `embed_clouds.py` | many clouds → many fingerprints | GPU, venv |
| `finetune_data.py` | mesh → augmented 8,192-point training views | anywhere |
| `build_dataset.py` | sort downloads into the training dataset + manifest | laptop |
| `check_clouds.py` | sanity checks on a folder of files | laptop |
| `open_set.py` | heads, gate, routing, AUROC, saliency (notebooks 09/10) | anywhere (torch for heads) |
| `gate_recalibration.py` | re-test the gate with real scans as references | laptop CPU |
| `embedding_map.py` | UMAP / t-SNE map + distances of fingerprints | laptop CPU / Colab |
| `ood_analysis.py` | notebook 04 maths: distances, confusion, confidence | anywhere |
| `mcq_analysis.py` | notebook 03 maths: picks, votes, significance | anywhere |
| `charts.py` | presentation charts with fixed colours | anywhere |
| `report_writer.py` | one content list → report.md + report.pdf | anywhere |
| `slides_open_set.py` | slide figures for notebooks 09/10 | laptop |
| `web_images.py` | collect web photos with licences | laptop |
| `photo_filter.py` | keep only clean one-object photos (CLIP + rembg) | laptop / Colab |

---

## `pc_io.py` · load any 3D file

**Purpose.** One function, `load_points`, that turns whatever file we have (Scaniverse PLY point cloud, PLY/OBJ/GLB
mesh, ModelNet `.off`, …) into plain arrays. Everything else in the project starts here.

**Used by.** `pointllm_helpers.preprocess` (notebooks 01–04), `finetune_data.load_surface` (notebooks 06–10),
`check_clouds.py`, notebook 01's file listing (`describe`), notebook 02.

**In → out.** a file path → `xyz (N, 3) float32`, `rgb (N, 3) float32 in [0, 1]` or `None`, `info` dict.

### `load_points(path, mesh_samples=100_000, seed=0)`

Decides whether the file is a point cloud or a mesh.

```python
if ext == ".ply":
    ply = PlyData.read(path)
    has_faces = "face" in names and ply["face"].count > 0
    if not has_faces:
        return _ply_vertices(ply["vertex"])
# anything with triangles (or a non-ply file) is treated as a mesh
return _sample_mesh(path, mesh_samples, seed)
```

**Why.** A point cloud already *is* points; a mesh is a surface, so we must pick points on it. 100,000 surface points
is plenty to later choose 8,192 from.

### `_ply_vertices(v)`

Reads x, y, z (and red, green, blue if present) from a PLY's vertex table.

```python
if "f_dc_0" in props:
    raise ValueError("This .ply is a Gaussian splat, not a point cloud/mesh. ...")
...
if rgb.max() > 1.0:  # usually stored as 0..255 integers
    rgb /= 255.0
```

**Why the splat check.** Scaniverse can also export Gaussian splats, which look like PLYs but describe blurry blobs,
not surface points (`CLAUDE.md`: export as Mesh, *not* Gaussian splats). Failing loudly is better than a silent
wrong cloud.

### `_sample_mesh(path, n, seed)`

```python
mesh = trimesh.load(path, force="mesh", process=False)
if len(mesh.faces) == 0:            # e.g. an .obj that only has vertices
    return xyz, None, {"kind": "vertices only"}
return sample_surface(mesh, n, seed)
```

`force="mesh"` merges multi-part scenes into one mesh; `process=False` stops trimesh from "fixing" (merging,
reordering) vertices, so we see the file as it is.

### `sample_surface(mesh, n, seed=0)`

Picks `n` random points on the triangles, with colour.

```python
xyz, face_idx = trimesh.sample.sample_surface(mesh, n, seed=seed)
if visual.kind == "texture":
    visual = visual.to_color()                    # bake the texture image into per-vertex colours
if visual.kind in ("vertex", "face"):
    vc = np.asarray(visual.vertex_colors, dtype=np.float32)[:, :3] / 255.0
    rgb = vc[mesh.faces[face_idx]].mean(axis=1)   # average the 3 corners of each triangle
```

`trimesh` picks bigger triangles more often, so points spread evenly over the area. A point's colour is the average
of its triangle's three corners: a simplification (the true texture colour at that spot is lost). Any colour error is
swallowed (`rgb = None`): "colour is a nice-to-have, never crash because of it".

It is public (no underscore) because `finetune_data.load_surface` loads a mesh **once** and calls it many times with
different seeds.

### `describe(path)`

One line per file, e.g. `Chair_1.ply: point cloud, 412,345 points, colour=yes, bounding box 0.55 x 0.60 x 0.90 (file
units)` (illustrative numbers). Used in notebook 01 to list scans.

### `parse_scan_name(path)` and `METHODS`, `VERSIONS`

Reads object / capture method / take / version from a file name. The docstring has the cases:

```
Chair_01_cleaned.ply       -> {"object": "chair",      "method": "unknown", "take": "1", "version": "cleaned"}
Thela_Gari_2.obj           -> {"object": "thela_gari", "method": "unknown", "take": "2", "version": "raw"}
rickshaw_lidar_01.ply      -> {"object": "rickshaw",   "method": "lidar",   "take": "1", "version": "raw"}
```

The method only counts if it is one of `METHODS = {"lidar", "photo", "detail", "area", "speed"}`, because object names
can contain `_` (`thela_gari`). `"01"` becomes `"1"` so raw and cleaned files line up.

**Try it** (needs only numpy):

```python
from pc_io import parse_scan_name
print(parse_scan_name("data/Thela_Gari_2_cleaned.ply"))
```

---

## `cleanup.py` · up-axis, floor, specks

**Purpose.** Clean a raw scan before it goes to a model. From the module docstring: our scans include the floor or
desk, "22-78 % of all points in the 2026-10-18 baseline"; after scaling to the unit sphere "the object can end up as
a small bump on a big flat plane, and the model describes the plane instead".

**Used by.** `pointllm_helpers.preprocess` when `floor="removed"` / `specks="removed"` (notebooks 01–04, 09/10 via the
worker). The Blender-cleaned meshes used from notebook 06 on were cleaned by hand, so this file isn't applied there.

**In → out.** `xyz (N, 3)` (+ optional `rgb (N, 3)`) → a boolean mask `(N,)` or the kept points.

### `guess_up_axis(path)` and `UP_AXIS_BY_EXT`

```python
UP_AXIS_BY_EXT = {".ply": "z", ".obj": "y", ".glb": "y", ".gltf": "y"}
```

A guess from the file type, measured on our Scaniverse exports (journal 02). It is only a guess: a PLY exported from
another tool could be Y-up.

### `find_floor(xyz, up_axis="z", threshold=0.01, iters=300, seed=0)`

**RANSAC** plane fitting, in the docstring's plain words: "pick 3 random points from the lowest 30 % of the scan, they
define a plane. If that plane is roughly horizontal, count the points within `threshold` metres of it. Repeat
`iters` times and keep the plane with the most points."

```python
normal = np.cross(p1 - p0, p2 - p0)             # perpendicular to the plane through the 3 points
normal /= np.linalg.norm(normal)
if abs(normal @ up) < 0.9:
    continue                                    # tilted more than ~25 degrees: not a floor
on_plane = np.abs((xyz - p0) @ normal) < threshold   # distance of every point to the plane
```

**Why 1 cm.** "at 2 cm most of a keyboard (only ~2 cm tall) was deleted along with the desk." **Why only horizontal
planes.** So a wall or a chair's backrest is never taken as the floor. Returns a `(N,)` True/False mask.

### `remove_floor(...)`

Calls `find_floor` and keeps `~floor`. Returns `(xyz, rgb, number_removed)`.

### `find_specks(xyz, voxel=0.10, min_share=0.01)`

Finds small groups of points floating away from the object.

1. Cut space into 10 cm cubes: `cells = np.floor(xyz / voxel)`.
2. Join cubes that touch (also diagonally: 26 neighbours) into connected pieces with a **flood fill**.
3. A piece holding less than 1 % of all points is a speck.

**Why these numbers** (docstring): "with 5 cm / 2 % a real, separately captured chair-leg piece (Chair_05) was
deleted; 10 cm bridges such gaps, and real specks were < 0.3 % of the points." **Why it matters:** "scaling to the
unit sphere uses the farthest point, so one speck 5 m away shrinks the real object to a dot."

The flood fill is a plain Python loop over cubes, so it can be slow on very large scans. That's a speed limitation,
not a correctness one.

### `remove_specks(...)`

Same pattern as `remove_floor`.

**Try it** (numpy only; a fake "object" plus one far speck):

```python
import numpy as np
from cleanup import find_specks
rng = np.random.default_rng(0)
obj = rng.uniform(0, 0.5, size=(5000, 3))          # a 50 cm box of points
speck = np.array([[5.0, 5.0, 5.0]] * 10)           # 10 points, 8 m away
xyz = np.vstack([obj, speck])
mask = find_specks(xyz)
print(mask.sum(), "speck points found")            # 10
```

---

## `pointllm_helpers.py` · input for PointLLM, and talking to it

**Purpose.** Two halves. (1) Preprocessing: turn a scan into exactly what PointLLM expects, `(8192, 6)`, xyz in the
unit sphere, rgb in [0, 1]. This half needs only numpy/matplotlib so it runs in the notebook's own Python. (2) Model:
load PointLLM and ask, score or embed. This half needs torch + PointLLM and runs only inside the Python 3.10 venv
(it imports them inside the functions, "lazily").

**Used by.** `pointllm_worker.py` (all notebooks that ask PointLLM: 01, 03, 04, 08, 09, 10), `embed_clouds.py`
(uses `load_model`), notebook 01's preview cells.

**Constants.** `MODEL_NAME = "RunsenXu/PointLLM_7B_v1.2"`, `N_POINTS = 8192`, `PAPER_PROMPTS` (the three prompts from
the PointLLM paper), `COLOURS = ["original", "grey", "black"]`, `GREY = 0.5`, `BLACK = 0.0` ("PointLLM's own paper fed
colourless ModelNet40 objects as black"), `FAKE_CLOUDS = ["sphere", "noise"]`, `FLOORS`, `SPECKS`.

### `_rot_x(deg)` and `ROTATIONS`

A rotation about the X axis (see `01_concepts.md` §4). `ROTATIONS` names the four choices a notebook can pick:
`"None"`, `"+90 deg about X"` (Y-up → Z-up), `"-90 deg about X"` (Z-up, our Scaniverse PLYs → Y-up), `"180 deg about X"`.

### `farthest_point_sample(xyz, k, seed=0)` → indices `(k,)`

Greedy FPS in numpy:

```python
chosen[0] = rng.integers(len(xyz))                       # random first point
dist = np.full(len(xyz), np.inf)
for i in range(1, k):
    dist = np.minimum(dist, np.sum((xyz - xyz[chosen[i - 1]]) ** 2, axis=1))
    chosen[i] = np.argmax(dist)                          # farthest from everything chosen so far
```

`dist` holds, for every point, its (squared) distance to the nearest already-chosen point. Each step updates it with
the newest point and takes the maximum. **Why FPS rather than random?** Random picks crowd into dense areas (a scan
has many points on big flat parts); FPS spreads them evenly so thin parts (chair legs, a rickshaw's hood frame)
survive. Cost: `k` passes over all points, which is why `preprocess` first cuts to 40,000 points at random.

### `grey_out(xyz, value=GREY)` → `(N, 3)`

`np.full_like(xyz, value)`. Positions are untouched, so "original" vs "grey" differ only in colour.

### `fake_cloud(kind, n_points=8192, seed=0, colour="grey")` → `(8192, 6)`

A **blind input**: `"sphere"` = points on a ball's surface; `"noise"` = points spread through the ball's volume
(`rng.random(...) ** (1/3)` makes the spread even by volume). From the docstring: "If PointLLM gives the same answer
for these as for a real scan, the answer came from its language habits, not from the shape." Notebooks 03/04 use the
scores on these to **calibrate** multiple-choice answers (see `mcq_analysis.py`).

### `preprocess(path, n_points=8192, rotation="None", seed=0, colour="original", floor="kept", specks="kept")`

Returns `((8192, 6) float32, has_color)`. The order of steps matters:

```python
xyz, rgb, _ = load_points(path)                       # (N, 3), (N, 3) or None
if specks == "removed": xyz, rgb, _ = remove_specks(xyz, rgb)
if floor == "removed":  xyz, rgb, _ = remove_floor(xyz, rgb, up_axis=guess_up_axis(path), seed=seed)
...
elif colour == "grey" or not has_color:
    rgb = grey_out(xyz)
if len(xyz) > 40000:                                  # cheap random pre-reduction
    idx = rng.choice(len(xyz), 40000, replace=False)
if len(xyz) >= n_points:
    idx = farthest_point_sample(xyz, n_points, seed)
else:                                                 # too few points: repeat some at random
    idx = rng.choice(len(xyz), n_points, replace=True)
xyz = xyz @ ROTATIONS[rotation].T
xyz = xyz - xyz.mean(axis=0)
xyz = xyz / np.max(np.linalg.norm(xyz, axis=1))       # unit sphere
```

Shapes: `(N, 3)` → (specks/floor) `(N', 3)` → `(≤40000, 3)` → `(8192, 3)` → `+ rgb` → `(8192, 6)`.

**Why this order.** Cleaning comes first so FPS doesn't waste points on the floor; colour is chosen before sampling so
the *same seed picks the same points* in colour and grey (the docstring calls this out); normalising comes last so
it describes the final 8,192 points. `has_color` tells whether the **file** had colour (if not, "original" is grey
anyway).

**Honest notes.** The random pre-reduction to 40,000 happens *before* FPS, so the evenness is limited to those
40,000. The rotation is chosen by the caller; nothing checks it is right for the file.

**Try it** (CPU, needs `trimesh` + `plyfile`):

```python
from pointllm_helpers import preprocess
pts, has_color = preprocess("path/to/scan.ply", rotation="-90 deg about X", colour="grey", specks="removed")
print(pts.shape, has_color, abs(pts[:, :3]).max())     # (8192, 6) ... <= 1
```

### `preview(points, title=None)` → PIL image

Three flat side views (X-Y, X-Z, Y-Z) with matplotlib, so you can **see what the model will see** before loading it.

### `load_model(model_name=MODEL_NAME)` → `(model, tokenizer)` · **GPU only**

Float16, streamed to GPU 0 with `device_map={"": 0}`, falls back to `.cuda()`. Details in `04_pointllm_inside.md` §2c.

### `_conversation(model, prompt)` · **GPU env**

Builds the Vicuna chat prompt with the run of point placeholder tokens. See `04_pointllm_inside.md` §1b.

### `ask(model, tokenizer, points, prompt, sample=False, seed=0)` → `str` · **GPU only**

Generates an answer. Greedy by default; `torch.manual_seed(seed)` before generating makes it repeatable (the
encoder's random FPS start, `04_pointllm_inside.md` §3). `max_length=2048`, stops at the chat separator.

### `score_answers(model, tokenizer, points, prompt, answers, seed=0)` → `[(log_prob, n_tokens), ...]` · **GPU only**

Multiple choice by likelihood instead of generation. Key lines and reasons in `04_pointllm_inside.md` §2d. The seed is
set before every option, so every option "sees exactly the same point tokens".

### `embed(model, points, seed=0)` → `(384,)` · **GPU only**

```python
tokens = model.get_model().point_backbone(pc)[0]  # (513, 384)
return tokens.float().mean(dim=0).cpu().numpy()
```

The fingerprint. `(8192, 6)` → `(1, 8192, 6)` (`unsqueeze(0)` adds the batch axis) → `(513, 384)` → `(384,)`.

---

## `pointllm_worker.py` · the background PointLLM process

**Purpose.** Keep the 7B model loaded once and answer many requests over stdin/stdout, one JSON per line. Full
explanation with the protocol in `04_pointllm_inside.md` §2b.

**Used by.** Notebooks 01, 03, 04 (Colab), 08, 09, 10 (Kaggle), started with `subprocess.Popen([PY, "-u", ".../src/pointllm_worker.py"], ...)`.

**In → out.** One JSON request line → one `@@RESULT@@{json}` line (`{"answer", "has_color"}`, `{"scores"}`,
`{"vector"}` or `{"error"}`).

It has no functions, only a top-level loop. Lines worth explaining:

```python
sys.path.insert(0, os.environ.get("POINTLLM_DIR", "/content/PointLLM"))  # so `import pointllm` works
...
key = (req["path"], req.get("rotation", "None"), req.get("colour", "original"), req.get("floor", "kept"),
       req.get("specks", "kept"))
if key not in cache:
    if key[0].startswith("fake:"):
        cache[key] = (fake_cloud(key[0][len("fake:"):], colour=key[2]), False)
    else:
        cache[key] = preprocess(key[0], rotation=key[1], colour=key[2], floor=key[3], specks=key[4])
```

Note the cache key has **no seed**: `preprocess` is always called with its default `seed=0`, so the 8,192 points are
the same for every request about a file; the request's `seed` only reaches `ask` / `score_answers` / `embed` (the
model's own randomness). That's a reasonable choice, but it means "different seeds" vary only PointLLM's grouping,
not our point selection.

`POINTLLM_DIR` defaults to Colab's `/content/PointLLM`; the Kaggle notebooks set the environment variable.

---

## `embed_clouds.py` · many fingerprints at once

**Purpose.** Turn a file of many clouds into a file of many fingerprints, in GPU batches. Faster than one worker
request per cloud.

**Used by.** Notebooks 06 (Part C), 09 and 10, run as `<venv>/bin/python src/embed_clouds.py clouds.npz fingerprints.npz`.

**In → out.** `clouds.npz["clouds"]` `(N, 8192, 6)` → `fingerprints.npz["vectors"]` `(N, 384)`.

### `main(src, dst, seed=0)` · **GPU only**

```python
model, _ = load_model()
backbone = model.get_model().point_backbone
torch.manual_seed(seed)          # the encoder picks its patch centres at random; fixed seed = repeatable
for i in range(0, len(clouds), BATCH):                     # BATCH = 16
    batch = torch.from_numpy(clouds[i:i + BATCH]).to(model.dtype).cuda()   # (16, 8192, 6)
    with torch.inference_mode():
        tokens = backbone(batch)                           # (16, 513, 384)
    vectors.append(tokens.float().mean(dim=1).cpu().numpy())   # (16, 384)
```

`dim=1` here (not `dim=0` as in `embed`) because axis 0 is now the batch. The seed is set **once** before the loop,
so each batch's random FPS start depends on the batches before it: re-running the same file gives the same vectors,
but embedding a cloud alone would give slightly different numbers than embedding it inside a batch. (This follows from
how the random generator works; we have not measured the size of the difference.)

The whole language model is loaded although only the encoder is used, because `load_model` is reused. That costs time
and GPU memory but keeps one tested loading path.

---

## `finetune_data.py` · training views from meshes

**Purpose.** Turn each mesh listed in `data/dataset/manifest.csv` into several augmented 8,192-point "views". From
the docstring: the model "sees the same object in many slightly different ways, so it has to learn the SHAPE instead
of memorising one exact set of points. This is called data augmentation."

**Used by.** Notebook 06 (Part B, `build_clouds`), notebooks 09 and 10 (`make_views` for the test scans).

**In → out.** manifest rows → `clouds (M, 8192, 6)` and an `info` table with one row per cloud (`path, group, cls,
split, source, view`).

### `rotation_x`, `rotation_y`, `rotation_z(deg)` → `(3, 3)` and `Z_UP_TO_Y_UP`

Standard rotation matrices. `Z_UP_TO_Y_UP = rotation_x(-90)`: "our Blender-exported real scans are Z-up; TripoSR
meshes are Y-up".

### `load_surface(path)` → a function `sample(n, seed) -> (xyz, rgb or None)`

```python
mesh = trimesh.load(path, force="mesh", process=False)
if len(mesh.faces) > 0:
    return lambda n, seed: sample_surface(mesh, n, seed)[:2]
xyz, rgb, _ = load_points(path)            # a plain point cloud: pick n of its points instead
def pick(n, seed): ...
return pick
```

**Why return a function** (a "closure")? Loading a mesh is slow; sampling it is fast. The file is loaded once and the
returned function remembers the mesh, so `make_views` can draw many views cheaply.

### `normalise(xyz)`

Centre + divide by the farthest point's distance (unit sphere). Same as `01_concepts.md` §3.

### `make_views(path, n_views, seed, z_up=False, augment=True, colour="grey", max_tilt=10)` → `(n_views, 8192, 6)`

```python
xyz, rgb = sample(N_POINTS, seed * 1000 + v)            # fresh random surface points per view
if z_up:
    xyz = xyz @ Z_UP_TO_Y_UP.T                          # real scans: Z-up -> Y-up
if augment:
    turn = rotation_y(rng.uniform(0, 360))              # spin around the vertical axis
    tilt = rotation_x(rng.uniform(-max_tilt, max_tilt)) @ rotation_z(rng.uniform(-max_tilt, max_tilt))
    xyz = xyz @ (tilt @ turn).T
xyz = normalise(xyz)
if colour == "grey" or rgb is None:
    rgb = np.full_like(xyz, GREY)
```

**Why a random spin.** A scanned object can face any direction; spinning teaches the head that direction doesn't
matter. **Why only ±10° tilt.** Objects stand upright in the real world, so a big tilt would show the head shapes it
will never meet. **Why grey.** Most real meshes lost their colour in Blender (`CLAUDE.md`), so training in colour
would teach a cue the test scans don't have.

**Important difference from `preprocess`.** This file picks points **at random on the surface**, not by farthest point
sampling, and it never removes floors or specks (the meshes are already Blender-cleaned). So the PointLLM-question
notebooks (01–04) and the head notebooks (06–10) feed the encoder clouds made in two different ways. Each is used
consistently within its own experiments.

### `build_clouds(rows, dataset_dir, views_per_split, colour="grey", seed=0, workers=4)`

```python
jobs = [(os.path.join(dataset_dir, r.path), views_per_split[r.split], seed + i, r.source == "real", colour)
        for i, r in enumerate(rows.itertuples())]
with ProcessPoolExecutor(workers) as pool:
    results = list(pool.map(_job, jobs, chunksize=4))
```

- `views_per_split` is notebook 06's `VIEWS = {"train": 10, "val": 2, "test": 10}`.
- `r.source == "real"` sets `z_up=True`: only real scans get rotated.
- `ProcessPoolExecutor` builds several meshes at once on different CPU cores.
- Returns `np.concatenate(results)` `(M, 8192, 6)` plus the info table.

Real **test** scans are also augmented (`_job` always passes `augment=True`): each test scan becomes 10 randomly
spun views, and the head's answers on them are averaged ("test-time augmentation").

### `_job(args)`

Unpacks one job tuple and calls `make_views`. It exists because `ProcessPoolExecutor` needs a plain top-level function.

**Try it** (CPU, needs `trimesh`; uses a trimesh box as a fake mesh):

```python
import trimesh, finetune_data as fd
trimesh.creation.box(extents=[2, 1, 0.5]).export("/tmp/box.ply")
views = fd.make_views("/tmp/box.ply", n_views=3, seed=0)
print(views.shape)                                   # (3, 8192, 6)
print(abs(views[0, :, :3]).max(), views[0, 0, 3:])   # <= 1, grey [0.5 0.5 0.5]
```

---

## `build_dataset.py` · sort the downloads into one dataset

**Purpose.** Turn messy Google Drive downloads (TripoSR meshes and our own scans, many copies and formats) into one
clean folder plus `manifest.csv`, with the "no cheating" rule built in: **real scans are never training data**.

**Used by.** Run once on the laptop: `python src/build_dataset.py`. Its output was uploaded as the private Kaggle
dataset `mosabbir76/localpoint3d-dataset` (`CLAUDE.md`), which notebooks 06–10 read.

**In → out.** folders `data/triposr/...` (synthetic) and `data/real_scans_raw/`, `data/real_scans_new/` (real) →
`data/dataset/{synthetic,real}/<group>/<class>/<file>` (hard links) + `data/dataset/manifest.csv` with columns
`path, source, group, cls, item, split, raw_path, md5`.

**Settings at the top.** `SYNTHETIC_DIRS` (near/far TripoSR folders), `REAL_DIRS`, `EVERYDAY_FOLDER =
"cleared_test_data"`, `CLASS_ALIASES = {}` (the comment explains hari was briefly counted as patil, then made its own
unscored class), `VAL_SHARE = 0.2`, `SEED = 0`.

### `md5(path)`

A fingerprint of the file's bytes, read in 1 MB blocks. Two files with the same md5 are the same file.

### `is_wanted(name)`

```python
return "cleaned" in low and not low.startswith("copy of") and low.endswith(EXTENSIONS)
```

Only Blender-cleaned files count; "Copy of …" duplicates from Drive are skipped.

### `is_empty(path)`

True for a `.ply` whose header says 0 points (a failed export). Uses `check_clouds.header_facts`, so it doesn't load
the file.

### `synthetic_rows()`

One row per TripoSR file, class = folder name. `item` comes from the file name (`cng_0002_cleaned.ply` → `cng_0002`).

### `real_rows(near_classes, far_classes)`

One row per real scan. The group is decided by: inside the everyday folder → `everyday`; class among the synthetic
near classes → `near`; far → `far`; otherwise `unmatched` (e.g. hari).

### `drop_doubles(table)`

Same md5 → keep one; a real scan saved as both `.ply` and `.obj` → keep the `.ply` (decided by `(class, take)`).

### `assign_splits(table, train_classes)`

```python
for (group, cls), idx in table[table.source == "synthetic"].groupby(["group", "cls"]).groups.items():
    rng.shuffle(idx)
    n_val = max(1, round(len(idx) * VAL_SHARE))
    table.loc[idx[:n_val], "split"] = "val"
    table.loc[idx[n_val:], "split"] = "train"
...
table.loc[real & matched, "split"] = "test"
table.loc[real & ~matched, "split"] = "extra"
```

80/20 train/val **per class**, so every class has validation meshes. Real scans of a trained class → `test`;
everything else real → `extra`.

**Honest limitation.** The split is by mesh. Each mesh comes from one web photo; near-identical photos were removed at
collection time with a perceptual hash (`web_images.py`, `dhash_64`), but two different photos of the *same* physical
object could still end up one in train and one in val. We have not checked how often that happens, so validation
accuracy may be a little optimistic. The real-scan test set doesn't have this problem.

### `link_files(table)`

Hard links (`os.link`): the file appears in the new folder without using extra disk space; falls back to a copy
(e.g. across drives).

### `main()`

Builds the table, then the **leak check**:

```python
leaks = set(table[table.source == "real"].md5) & set(table[table.source == "synthetic"].md5)
if leaks:
    raise SystemExit(f"STOP: {len(leaks)} real scan(s) also appear among the synthetic files.")
```

then `drop_doubles` → `assign_splits` → `link_files` → save `manifest.csv` and print a class × split table.
It catches identical files only; a real scan re-exported with different bytes would not be caught.

---

## `check_clouds.py` · health check for a folder

**Purpose.** Before training, find broken, empty, duplicated or speck-ridden files.

**Used by.** Laptop: `python src/check_clouds.py <folder> [<folder> ...] --out check.csv`. `build_dataset.is_empty` uses
`header_facts`.

**In → out.** folders → one CSV row per file: `file, folder, points, faces, has_colour, format, kind, nan_points,
size_xyz, stray_ratio, error, is_8192, md5`, plus printed summaries.

### `read_ply_header(path)` and `header_facts(path)`

Reads only the text header of a PLY (until `end_header`) to get point count, face count, colour and format
**without loading** the file. Fast even for a thousand files.

### `stray_ratio(xyz)`

```python
centre = np.median(xyz, axis=0)
dist = np.linalg.norm(xyz - centre, axis=1)
typical = np.percentile(dist, 95)
return float(dist.max() / typical)
```

Farthest point ÷ a "typical far" point. The docstring says "around 1.5 is normal"; files above `STRAY_LIMIT = 3.0`
are flagged. The median and 95th percentile are used because a single speck barely moves them, while it does move
the maximum.

### `md5(path)`, `check_file(path, root)`, `main()`

`check_file` fills one row and catches any error ("one broken file must not stop the check"). `main` walks the
folders, saves the CSV, and prints: files per kind, unreadable files, stray files, and identical files found in more
than one place.

**Try it:** `python src/check_clouds.py data/Models_Cleaned --out /tmp/check.csv` (if you have the local copy).

---

## `open_set.py` · heads, gate, routing, saliency (notebooks 09/10)

**Purpose.** From the docstring: "our fine-tuned head always picks one of its 7 local classes. What happens when the
object is something else: a chair it should leave to PointLLM, or a boti nobody taught it?" This file holds every
piece the two open-set notebooks share.

**Used by.** Notebooks 09 and 10 (`import open_set as osr`), and `gate_recalibration.py` reuses its ideas (its own
copies of `unit`, `auroc`).

**In → out (main pieces).** fingerprints `(n, 384)` → class probabilities `(n, 7)`, gate distances `(n,)`, group
choice `(n,)`, a verdict table per scan.

### `list_scans(root)` → DataFrame `cls, scan, path, up`

Every scan file under `root/<class>/`; the folder name is the class (`known/chair/Chair_01_cleaned.ply` → `chair`).
`up = "z"` for PLY, `"y"` for OBJ/GLB.

### `find_folder(name, base="/kaggle/input")`

Finds a folder called `known` or `unseen` anywhere inside the attached Kaggle datasets, so teammates don't have to type
paths (the notebooks' `KNOWN_DIR` / `UNSEEN_DIR` settings).

### `_head_class()` → the `Head` class

```python
self.layers = nn.Sequential(nn.Linear(n_in, hidden), nn.ReLU(), nn.Dropout(dropout),
                            nn.Linear(hidden, n_classes))
```

Same architecture as notebooks 06/07: `(n, 384)` → `(n, 256)` → `(n, 7)` logits. Defined inside a function so that
importing `open_set` doesn't need torch.

### `load_heads(path)` → `{group: {"classes": [...], "seeds": [{"model", "mean", "std"}, ...]}}`

Loads notebook 07's `heads.pt`: for each group (near, far), three heads (seeds 0, 1, 2), each with the mean and std
used to standardise its input.

```python
saved = torch.load(path, map_location="cpu", weights_only=False)
```

**Security note (from the docstring).** `weights_only=False` is needed because the file also holds numpy arrays, but
"an untrusted .pt file can run code". Only load `heads.pt` files the team made.

### `train_heads(vectors, info, groups, seeds=(0, 1, 2), epochs=60, batch_size=64, lr=1e-4, hidden=256, dropout=0.3, weight_decay=1e-4)`

Retrains the heads from saved fingerprints, "a few seconds per head on CPU". Same recipe as notebook 06/07:

```python
mean, std = x_tr.mean(axis=0), x_tr.std(axis=0) + 1e-6            # standardise with TRAINING numbers
loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(len(y_tr) / (len(classes) * counts), ...))
opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
best = (val_loss(), copy.deepcopy(model.state_dict()))
for _ in range(epochs):
    ... train one epoch ...
    v = val_loss()
    if v < best[0]:
        best = (v, copy.deepcopy(model.state_dict()))           # remember the best epoch
model.load_state_dict(best[1])
```

- `+ 1e-6` avoids dividing by zero for a column that never changes.
- **Class weights**: a class with half the meshes gets twice the weight, so the head can't win by favouring big classes.
- **Best epoch, not last**: guards against overfitting (training loss keeps falling while validation loss rises).
- `copy.deepcopy` matters: without it `best` would point at the live weights and keep changing.

### `head_probs(head, x)` → `(n, n_classes)`

Standardises `x` with each seed's mean/std, applies softmax, and **averages the three seeds**. Averaging several
independently trained heads ("an ensemble") makes predictions steadier.

### `unit(x, mean, std)` → `(n, 384)`, each row length 1

```python
z = (x - mean) / std
return z / np.linalg.norm(z, axis=1, keepdims=True)
```

After this, `A @ B.T` is the cosine similarity of every pair (see `01_concepts.md` §5).

### `fit_gate(train_x, val_x, k=5, keep=0.95)` → `gate` dict

```python
gate = {"mean": mean, "std": std, "ref": unit(train_x, mean, std), "k": k, "keep": keep}
gate["threshold"] = float(np.quantile(gate_distance(gate, val_x), keep))
```

The reference set is the **synthetic training** fingerprints; the line is drawn so 95 % of **synthetic validation**
clouds fall below it. Notebook 09 measured the line at **0.442** (`journal/08_known_unseen_and_next_steps.md`;
`results/gate_recalibration/settings.json` has 0.4420 as the "old" line).

**Honest limitation, measured.** Because the line is fitted on synthetic clouds, it rejects most real scans: the gate
kept only **11 of 30** real local scans (`journal/08_known_unseen_and_next_steps.md`, corrected numbers without hari).
That's the real-vs-synthetic gap; `gate_recalibration.py` is the fix that was tested.

### `gate_distance(gate, x)` → `(n,)`

```python
sims = unit(x, gate["mean"], gate["std"]) @ gate["ref"].T          # (n, n_train) cosine similarities
nearest = -np.sort(-sims, axis=1)[:, :gate["k"]]                   # the 5 most similar
return 1 - nearest.mean(axis=1)
```

`-np.sort(-sims)` sorts from biggest to smallest (NumPy only sorts upwards). The method follows Sun et al. 2022, kNN
distance for OOD detection (cited in the module docstring and `journal/05_near_ood_mcq.md`).

### `nearest_training(gate, x, info_train, k=5)` → indices `(n, k)`

The k most similar training clouds, for "which training mesh does this look like?" (notebook 10). The `info_train`
argument isn't used inside the function.

### `choose_group(gate, x, train_groups, k=5)` → `(n,)` of "near"/"far"

A new scan's group is unknown, so it is decided by a majority vote of its 5 nearest training clouds' groups. Wrong
group = wrong head = guaranteed wrong answer, so this routing step is itself a source of errors.

### `auroc(positive, negative)`

```python
greater = (pos[:, None] > neg[None, :]).mean()
ties = (pos[:, None] == neg[None, :]).mean()
return float(greater + ties / 2)
```

Compares **every** positive with **every** negative (broadcasting makes a `(n_pos, n_neg)` table) and counts how often
the positive scores higher. Here positive = should be rejected. 1.0 = perfect, 0.5 = coin flip.

**Try it** (numpy only):

```python
from open_set import auroc
print(auroc([0.9, 0.8, 0.7], [0.1, 0.2, 0.75]))   # 8 of 9 pairs right -> 0.889
```

### `word_list(text)` and `mentions(answer, words)`

`data/known_objects.csv` / `data/unseen_objects.csv` list accepted words as `chair|armchair|seat`. `mentions` checks
whether PointLLM's answer contains one as a whole word, allowing a plural:

```python
re.search(rf"\b{re.escape(w)}(s|es)?\b", answer)
```

**Limitation.** It only matches names. `CLAUDE.md`: notebook 10's automatic verdict "only matches names: 'use'
answers always count as wrong". A correct description without the word ("a seat with four legs" when only `chair` is
listed) counts as wrong; read answers yourself.

### `regions(xyz, n_regions, seed=0)` → labels `(N,)`

Splits a cloud into compact pieces for saliency: FPS picks spread-out centres, then 5 k-means steps move each centre
to the middle of its points so pieces come out similar in size. Each point gets the label of its nearest centre.

### `without_regions(cloud, labels, drop, seed=0)` → `(N, 6)`

Removes the chosen regions, then refills to 8,192 points by repeating random remaining points and re-normalises to the
unit sphere ("like every other input"). **Side effect worth knowing:** re-normalising after a cut changes the scale of
what's left, so a score change mixes "this part is gone" with "the rest got bigger".

### `occlusion_clouds(cloud, n_regions=16, seed=0)` → `(16, N, 6)`, labels

One cloud per region with that region removed. The head's confidence on each tells which part mattered most
(occlusion sensitivity, Zeiler & Fergus 2014, cited in journal 08). Notebook 10's result for a rickshaw: confidence
0.96; 15 of 16 regions lower the confidence when cut out, the **hood/canopy** most (−0.074), and in the
point-drop test "the head never changes its answer" (`journal/08_known_unseen_and_next_steps.md`). The biggest single
drop is only 7 points, so the effect is small. The thela gari map explains a **wrong** answer (the head said rehal,
0.88), so it shows what the head used, not what is correct.

### `judge_scans(x, scans, heads, gate, train_groups)` → one row per scan

For all views of each scan: gate distance (mean over views), group (majority over views), head probabilities (mean
over views), top 3. Then:

```python
table["gate_says"] = np.where(table.gate_distance > gate["threshold"], "not ours", "ours")
```

Note the head still makes a "forced pick" even when the gate says "not ours". In notebook 10 the head picked one of
its classes for all 28 unseen scans (it has no "none" option) and was ≥50 % confident on 17 of 28
(`journal/08_known_unseen_and_next_steps.md`). That's why the gate exists.

---

## `gate_recalibration.py` · re-test the gate with real scans (laptop CPU)

**Purpose.** Notebook 09's gate drew its line on synthetic validation clouds and kept only 11 of 30 real local scans.
This script asks: can real scans fix that, measured honestly with cross-validation so that "a scan is never judged by
a line that was drawn using it" (module docstring)?

**Used by.** Run on the laptop (no torch, no GPU):

```bash
uv run --no-project --with numpy,pandas,matplotlib,scikit-learn python src/gate_recalibration.py \
    --fingerprints <localpoint3d-fingerprints-run1> --known <nb09 run> --tables <nb09 run> [--unseen <nb10 run>] --out results/gate_recalibration
```

Output: `results/gate_recalibration/` (`summary.csv`, `folds.csv`, `kept_per_scan.csv`, `kept_per_object.csv`,
`scores_per_scan.csv`, `notebook09_line.csv`, `unseen_heldout_*.csv`, `settings.json`, `figures/`). The `.npz`
inputs are kept outside the repo.

**In → out.** synthetic training fingerprints `(n_train, 384)`, real views `(n_views, 384)` for 30 local + 17
everyday scans, notebook 09's per-scan tables → per-method AUROC and counts (median and range over 20 repeats).

**Constants.** `K = 5`, `FOLDS = 5`, `REPEATS = 20`, `REAL_REF = "kNN-5 to synthetic + real local scans"`.

### Loading: `object_name(scan)`, `load(fp_dir, known_dir, tables_dir, drop_objects=("hari",))`

`object_name("Thela_Gari_1_cleaned.ply")` → `"thela_gari"`. `load` reads the three inputs, **drops hari** (the
fingerprints dataset labels hari as patil, but the team decided hari is its own unseen class), and builds one table
row per real scan with `role` (local/everyday), `answer_right` (would the system be right *if* routed correctly:
the head for local scans, PointLLM for everyday), `msp` (head confidence), and notebook 09's distance. It ends with a
safety check:

```python
assert set(scans.scan) == set(real_scan), "scan names in the tables and the fingerprints don't match"
```

### Scores: `unit`, `per_scan`, `fit_synthetic`, `synthetic_view_scores`, `fixed_scores`

Five candidate "less like ours" scores (higher = reject):

| Score | Idea |
|---|---|
| kNN-5 to synthetic | notebook 09's gate score |
| 1-NN | distance to the single nearest synthetic view |
| Mahalanobis to class centres | distance that accounts for how spread out the data is in each direction (Lee et al. 2018); covariance from `LedoitWolf` because 384 dimensions with few examples need "shrinkage" |
| head confidence (MSP) | `1 − max softmax probability` |
| **kNN-5 to synthetic + real local scans** | the new one (below) |

`per_scan` averages a score over a scan's 10 views. The Mahalanobis line uses `np.einsum("ij,jk,ik->i", d, P, d)`,
which computes `dᵀ P d` for every row at once.

### The new score: `knn_real_views(...)`, `knn_with_real(...)`

Add the **real local scans** to the reference set, but never a scan as its own reference:

```python
rr = q_query @ q_real[real_ref].T
rr[np.asarray(query_scan)[:, None] == real_scan[real_ref][None, :]] = -np.inf     # never compare a scan with itself
top = -np.sort(-np.hstack([q_query @ ref.T, rr]), axis=1)[:, :K]
return 1 - top.mean(axis=1)
```

Setting a similarity to `-inf` guarantees it is never among the top 5. Inside cross-validation only the training
folds' local scans are references.

### Drawing the line: `best_line(score, should_reject)` and `auroc(pos, neg)`

`best_line` tries every cut between neighbouring score values and keeps the one with the highest **Youden's J**
(share of local scans kept + share of everyday scans rejected). Note the "should reject" examples here are the
**everyday** scans: the line is tuned to separate our local objects from everyday objects, not from truly unseen ones.

### `cross_validate(scores, q, model, real_scan, scans, seed_count=20)`

`StratifiedKFold(5, shuffle=True, random_state=rep)` for 20 repeats: each fold keeps the local/everyday mix. For each
fold: draw the line on the 4 training folds, judge the 5th. Records per fold: gate right, system right; per repeat:
out-of-fold AUROC; per scan: how often it was kept.

### `old_line_rows(scans, line)`, `held_out_unseen(...)`, `summarise(...)`

- `old_line_rows`: the gate exactly as notebook 09 ran it, for comparison.
- `held_out_unseen`: draws each method's final line on **all** 47 calibration scans, then judges notebook 10's 28
  unseen scans (hari, matir cup, matir jug, wooden bench), which "played no part in any line or reference set".
- `summarise`: medians and min–max ranges over the 20 repeats.

### Figures and `main()`

`roc_points`, `roc_figure`, `system_figure` draw the ROC curves and a system-accuracy bar chart; `main` parses the
arguments and writes all outputs listed above.

**What it found** (`journal/08_known_unseen_and_next_steps.md`, re-run without hari; files in
`results/gate_recalibration/`):

| | AUROC | local kept (of 30) | system right, local | system right, everyday (of 17) |
|---|---|---|---|---|
| notebook 09 as run (line 0.442) | 0.82 | 11 | 11 | 10 |
| same score, line redrawn on real scans | 0.82 | 21 (16–26) | 17.5 (13–20) | 5 (3–7) |
| **real local scans as references** | **0.96 (0.945–0.967)** | **27 (24–27)** | **22 (20–22)** | **10 (9–10)** |
| best possible | | | 24 | 10 |

The final line on all 47 scans is 0.428 (journal 08; `settings.json` has 0.4276).

**Honest limitations, from the same journal entry.**

- On the 28 held-out **unseen** scans, the new gate rejects only **14/28** (old gate 19/28, but the old gate also
  rejected 19 of our 30 local scans). A wooden bench slips through as thela gari: per-object AUROC 0.23.
- The new gate only helps classes we have several real scans of; classes with a single real scan (hurricane lamp,
  sheel pata) are rejected.
- The best score was picked among five on the same scans, so "the exact 0.97 is optimistic" (journal, about the
  earlier run).
- Notebooks 09/10 and the web app don't use it yet (`CLAUDE.md`).

---

## `embedding_map.py` · a map of the fingerprints (laptop CPU or Colab)

**Purpose.** Draw every scan and mesh as one dot so the team can *see* the real-vs-synthetic gap and where unseen
objects land, while measuring every number in the full 384-number space. From the docstring: UMAP and t-SNE "only
*draw* the picture: every number in the tables is measured in the original 384-number space, never in 2D (2D maps
stretch and squash distances)."

**Used by.** Laptop command in the docstring (`uv run ... python src/embedding_map.py --fingerprints ... --known ...
--unseen ...`) and notebook 11 (Colab CPU). Output: `results/embedding_map/`.

**In → out.** the same three `.npz` inputs as the gate recalibration → `map_points.csv` (2D positions),
`class_gap.csv`, `group_distances.csv`, `unseen_nearest*.csv`, `summary.json`, `figures/`, two slide figures.

**Functions.**

- `pretty(cls)`, `object_name(scan)`, `npz_and_folder(path, npz_name)`: small name and path helpers.
- `load(...)`: synthetic training views (minus matir_jug), local real scans (minus hari and matir_jug), everyday scans,
  unseen scans (skipping notebook 10's everyday and saliency rows).
- `unit(x, mean, std)`: as in `open_set.py`.
- `per_object(x, views)`: **one fingerprint per object** = mean of its views, scaled to length 1. A mesh with 10 views
  becomes one dot.
- `cos_dist(a, b) = 1 - a @ b.T`, `centre(v)`: the class centre, scaled to length 1.
- `class_gap(objs, vec)`: per local class, average distance real→synthetic (same class), synthetic→synthetic, real→
  synthetic (other classes), and how many real scans have an own-class mesh as their nearest neighbour.
  `gap_ratio = real_to_synthetic_same_class / synthetic_to_synthetic`.
- `group_distances(objs, vec)`: per group (synthetic, local, everyday, unseen), median distance to the nearest
  synthetic mesh; a synthetic mesh is not its own neighbour (`d[own, np.arange(len(own))] = np.inf`).
- `unseen_nearest(objs, vec, folder="")`: for each unseen scan, nearest local class by synthetic centre, by real
  centre, and by a 5-NN vote.
- `embed_2d(vec, seed)`: UMAP (`n_neighbors=min(15, n-1)`, `min_dist=0.15`, cosine) and t-SNE
  (`perplexity=min(30, max(2, (n-1)/3))`, cosine, `init="pca"`), same seed. `n_jobs=1` because a fixed seed needs one
  thread to be repeatable.
- `_plt`, `_label`, `_spread_labels`, `_unstack_labels`, `draw_by_group`, `draw_by_class`, `map_figure`, `slide_map`,
  `slide_gap`: drawing; labels are pushed apart so they don't overlap.
- `main()`: argument parsing and writing every output.

**What it found** (`results/embedding_map/summary.json`, `journal/08_known_unseen_and_next_steps.md`):
433 synthetic, 30 local, 17 everyday, 28 unseen objects. Mean over classes: synthetic↔synthetic **0.59**, real↔
synthetic same class **0.78**, real↔synthetic other classes **1.02**, gap ratio **1.32**. **20/30** real scans have
an own-class mesh nearest. Median distance to the nearest synthetic mesh: synthetic 0.20, local 0.51, unseen 0.54,
everyday 0.65. Reading: real scans are clearly farther from their class's meshes than meshes are from each other (the
synthetic-to-real gap), but still closer to their own class than to others; and unseen objects sit about as close to
training data as our own real scans, which is why a distance gate struggles to reject them.

---

## `ood_analysis.py` · notebook 04's maths (everyday vs near-OOD vs far-OOD)

**Purpose.** Two kinds of evidence that our objects are out-of-distribution for PointLLM (docstring): fingerprint
distance to everyday scans, and an all-labels test (every scan scored against every answer in the options file).

**Used by.** Notebook 04. Numpy/pandas only, so the results can be re-analysed on the laptop.

**Functions.**

- `normalise(raw, reference)`: subtract the **average everyday fingerprint**, then length 1. "Every fingerprint shares
  a big common part; removing it lets the differences between scans show."
- `knn_table(fingerprints, group_of, object_of, reference_group="everyday", k=3, quantile=95)` → `(table,
  threshold)`: each scan's mean cosine distance to its 3 nearest everyday scans (leave one out for everyday scans
  themselves); the OOD line is the 95th percentile of the everyday distances.
- `group_summary(table, value)`: median/min/max per group.
- `pca_2d(vectors)`: centre, SVD, keep the two strongest directions, for a 2D map.
- `add_calibrated(scores)`: `calibrated = log P(label | scan) − mean log P(label | sphere, noise)` per seed; removes
  the advantage of common or short labels.
- `predictions(scores, score="log_prob")`: best label per seed, then majority over seeds; plus the top 3 by average.
- `mark_correct(pred, correct_label_of)`: adds `correct` and `in_top3`.
- `confusion(pred, object_order, label_order=None)`: rows = true object, columns = predicted label; empty columns
  dropped.
- `confidence(scores)`: per scan, softmax over **all** labels' log-probabilities → `max_share` (share of the best
  label) and `entropy`. The idea of the MCM score (Ming et al. 2022) applied to PointLLM.

**What it found** (`journal/05_near_ood_mcq.md`, far-OOD run): fingerprint distance medians everyday 0.45, near
0.77, far 0.63 (as run); confidence medians 0.84 / 0.53 / 0.37. Confidence dropped in the expected order. The
journal also notes the calibrated confusion matrix "over-corrects", so the plain one is the one to show.

---

## `mcq_analysis.py` · notebook 03's maths (multiple choice)

**Purpose.** Turn the per-answer log-probabilities into picks, accuracies and margins.

**Input.** The `mcq` table: one row per input × seed × answer with columns `set, object, input ("real" / "sphere" /
"noise" / "other"), file, seed, role, option, answer, log_prob`. `role` is `correct`, `look_alike`, `same_family` or
`unrelated` (the columns of `data/mcq_options.csv`).

**Functions.**

- `length_warnings(options, roles, max_word_gap=1)`: flags objects whose options differ by more than one word,
  because "very different lengths make the likelihood comparison unfair, whatever score is used".
- `picks(mcq, score="log_prob")`: the highest-scoring answer per input and seed (`groupby(...).idxmax()`).
- `vote(best, options)`: majority over seeds, how many seeds agreed, the pick as text.
- `per_scan(votes)`: one row per real scan with what the blind inputs of the same object got
  (`same_as_sphere` shows when a pick is just the model's habit).
- `accuracy_summary(table, votes, chance, blind_inputs)`: % correct with a **one-sided binomial test** against
  guessing (`binomtest(k, n, chance, alternative="greater")`), for real scans per scan and per object, and for each
  blind input. Chance is 1/4 with four options.
- `calibrated_margins(mcq, roles)`: `margin = calibrated(correct) − best calibrated(wrong)`; positive means the shape
  points to the right answer.
- `sign_test(margins)`: is the margin positive more often than a coin flip?

**Why plain `log_prob`** (docstring): dividing by length "is biased towards long answers: in the 2026-10-31 run it
picked the longest option 71 % of the time even for random noise".

**What it found** (`journal/05_near_ood_mcq.md`): run 2, plain likelihood everyday 15/17, local **0/14**; calibrated
11/17 and 3/14.

---

## `charts.py` · presentation charts

**Purpose.** All notebook charts in one consistent style: fixed colour per answer type, colour-blind checked
(`CLAUDE.md`).

**Used by.** Notebooks 03 and 04 (saved as PNG to `RESULTS_DIR/figures_<run>/`), `embedding_map.py`,
`slides_open_set.py`.

**Constants.** `INK`, `GRID`, `SURFACE`, `NEUTRAL`, `ROLE_COLOURS = {"correct": "#2a78d6", "look_alike": "#eb6834",
"same_family": "#1baf7a", "unrelated": "#eda100"}`, `HIGHLIGHT`, `NEGATIVE`, `GROUP_STYLE` (colour **and** marker
shape per group, "so the groups differ by more than colour").

**Functions.** `_plt()` (matplotlib with the house style), `_titles(fig, title, subtitle)`, `save(fig, path)`
(200 dpi), and one function per chart: `caption_counts`, `ood_distances`, `accuracy_by_input`, `picks_by_object`,
`shape_margin`, `_group_legend`, `group_distances`, `group_strip`, `confusion_heatmap`, `fingerprint_map`. Each takes a
table from `mcq_analysis` / `ood_analysis` and returns a figure; none computes results itself.

---

## `report_writer.py` · one report, two formats

**Purpose.** Write the same content as `report.md` and `report.pdf` (notebook 04's last step).

```python
rep = Report("Far-OOD test", subtitle="run far_ood_2026-11-08")
rep.heading("1. Summary"); rep.bullets(["...", "..."]); rep.table(df); rep.figure("figures/x.png", "caption")
rep.save(run_dir)  # -> run_dir/report.md and run_dir/report.pdf
```

**How it works.** `Report` keeps a list of **blocks** (`("title", ...)`, `("heading", ...)`, `("text", ...)`,
`("bullets", ...)`, `("table", df)`, `("figure", path, caption)`). `markdown()` turns each block into Markdown lines;
`pdf(path, base_dir)` builds the same blocks with `reportlab`. Describing content once and rendering it twice keeps
the two files in step. `table()` cuts to 60 rows and rounds to 3 decimals. `PLAIN` swaps characters like `→`, `≥`,
`×` for ASCII when the PDF font can't draw them; `_fonts()` looks for DejaVu or Liberation fonts. Figure paths are
relative to the run folder so links still work after copying the folder.

---

## `slides_open_set.py` · slide figures for notebooks 09/10

**Purpose.** Rebuild the four open-set slide figures from files committed in `results/`, on any laptop:

```bash
uv run --no-project --with numpy,pandas,matplotlib,pillow python src/slides_open_set.py
```

**Output** (`presentation/figures/`): `slide_saliency_rickshaw.png`, `slide_point_drop.png`,
`slide_unseen_table.png`, `slide_gate_tradeoff.png`. 16:9, white, large text (`BIG = 22`, `TITLE = 28`).

**Functions.** `plt_big()`, `title(fig, text, sub)`, `save(fig, name)`, then one function per figure:
`saliency_rickshaw()` (crop of notebook 10's map + legend), `point_drop()` (important-first vs random region removal),
`unseen_table()` (PointLLM's words, the head's forced pick, both gates), `gate_tradeoff()` (old vs recalibrated gate on
local, everyday and unseen). It only reads results; it computes nothing new.

---

## `web_images.py` · collecting web photos (with licences)

**Purpose.** Collect photos of each object from web image searches, one folder per object, recording where each
came from and its licence. These photos became the TripoSR meshes that train the head.

**Used by.** Laptop, before the TripoSR notebook:

```bash
python src/web_images.py collect data/web_image_queries.csv data/web_images --target 250
python src/web_images.py sheets data/web_images --per-sheet 30     # numbered contact sheets for checking by eye
python src/web_images.py reject data/web_images bodna 3 8 21       # move wrong pictures to _rejected/
python src/web_images.py restore data/web_images bodna 8           # undo
```

**Settings.** `MIN_SIDE = 128`, `MAX_SIDE = 640` ("the model only looks at 224 x 224"), `SOURCES = ["wikimedia",
"openverse", "bing", "duckduckgo"]` ("licensed sources first"), honest User-Agent strings, `API_PAUSE = 1.0` s between
API requests, `OPENVERSE_MAX = 40`. Google Images is **not** used: it blocks scripts (`CLAUDE.md`: don't try to get
around the block).

**Functions.**

- Searching: `search_bing`, `search_duckduckgo`, `search_wikimedia`, `search_openverse`; `download_one`,
  `download_politely`, `strip_html`.
- Near-duplicate check: `dhash_64(pil_image)` shrinks a picture to 9×8 grey pixels and records, for each pair of
  neighbours, whether brightness goes up: 64 bits. `different_bits(a, b)` counts differing bits; few = same picture.
- `save_as_jpeg`, `collect_object(name, queries, out_dir, target, ...)`: the main loop per object.
- `write_manifest`, `read_manifest`, `read_queries`: the `manifest.csv` with `image_source, source_url, license, ...`.
- `numbered_pictures`, `make_sheets`: numbered overview images for checking by eye.
- `log_reason`, `reject`, `restore`: move pictures in and out of `_rejected/`, logging why.
- `main()`: the four subcommands.

**Honest limitation.** Bing/DuckDuckGo give no licence. Journal 06: "Only 29 of the 323 kept photos (9 %) have a
licence from the source". The output folder is gitignored; never commit web images.

---

## `photo_filter.py` · keep only clean one-object photos

**Purpose.** An automatic first pass before a person looks: drop photos that show the wrong thing, several things,
or a cut-off object. TripoSR rebuilds whatever is in the photo (`CLAUDE.md`: the first TripoSR run had background removal off, "so backgrounds,
hands and second objects were rebuilt too"), so clean photos give clean meshes.

**Used by.** Laptop or Colab: `python src/photo_filter.py data/web_images_far_ood --only rickshaw`.

**Two checks per photo.**

1. `ClipJudge` (CLIP `openai/clip-vit-base-patch16`): the photo must match `"a photo of <class prompt>"` better than
   every decoy (`"a photo of a person"`, `"... a crowd"`, `"... text or a poster"`, `"a drawing or cartoon"`, `"... a
   map"`, `"... a room interior"`) **and** better than the other classes' prompts. `CLASS_PROMPTS` uses plain words
   CLIP knows ("it doesn't know 'leguna'").
2. `object_checks(image, session)` (rembg `u2netp` background removal): exactly one main object (a second piece
   bigger than 30 % of the main one counts as a second object; pieces under 0.5 % are ignored), filling 10–80 % of
   the picture, not cut off at an edge (touching more than 5 % of an edge).

`filter_class(out_dir, name, ...)` runs both, moves rejects to `_rejected/<class>/` (never deletes), and logs every
decision in `filter_log.csv` so a re-run only checks new photos. `main()` parses `--only`, `--clip`, `--rembg`.

**Result** (`journal/06_*`, 2026-11-27): 4,022 far-OOD photos collected → **323** kept across 7 classes. `CLAUDE.md`
warns that "CLIP confuses leguna/CNG/rickshaw-van, so look at what it drops ('rescue pool') before trusting it".
