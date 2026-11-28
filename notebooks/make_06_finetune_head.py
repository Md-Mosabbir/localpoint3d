"""Writes notebooks/06_finetune_head.ipynb. Edit the cells here, then run:  python notebooks/make_06_finetune_head.py

Why a generator: the notebook has ~70 cells; keeping them as plain text here makes them easy to edit and diff.
"""
import json
import os

CELLS = []


def md(text):
    CELLS.append(("markdown", text.strip("\n")))


def code(text):
    CELLS.append(("code", text.strip("\n")))


# =====================================================================================================  intro
md(r"""
# 06 · Fine-tuning a classifier head: can a 3D model *learn* Bangladeshi objects?

[![Open in Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/Md-Mosabbir/localpoint3d/blob/main/notebooks/06_finetune_head.ipynb)

**Runs on Kaggle** (GPU T4, internet on, dataset `localpoint3d-dataset` attached).

### The question
Notebooks 03 and 04 showed that PointLLM, out of the box, recognises **0 of 22** Bangladeshi objects in multiple choice.
Now we ask: if we **teach** it with synthetic data, does it recognise our **real** scans?
And does it learn **near-OOD** objects (look like something it knows) **faster** than **far-OOD** ones?

### The pipeline
```
web photo ──TripoSR──▶ 3D mesh ──sample 8,192 points──▶ point cloud
                                                            │
                                     PointLLM's 3D encoder (Point-BERT), FROZEN
                                                            │
                                               fingerprint: 384 numbers
                                                            │
                                     small classifier head  ◀── the only part we train
                                                            │
                                               "this is a rickshaw (87 %)"
```

### Why only a "head"?
Fully fine-tuning PointLLM means training all 7 billion weights, which needs ~85+ GB of GPU memory
(weights + gradients + optimizer memory). A Kaggle T4 has 16 GB. So we **freeze** the encoder (nothing in it
changes) and train a small network on top of what it outputs. That's the classic first step of transfer learning,
the same idea as `learn.fine_tune()` in fast.ai, where the body is frozen at first and only the head is trained.
LoRA, which trains small add-ons inside PointLLM itself, comes after the demo.

### The no-cheating rule
- **train / val** = synthetic clouds only (TripoSR, from web photos)
- **test** = our real Scaniverse scans only, used **once**, at the very end

### Parts
| part | what | where it runs |
|---|---|---|
| A | setup: code, libraries, find the dataset | CPU |
| B | data: choose classes, leak check, build point clouds | CPU |
| C | fingerprints from the frozen encoder | **GPU** |
| D | **PyTorch: Dataset → model → loss → training loop** | CPU is enough |
| E | results: loss curves, real-scan test | CPU |
| F | save everything | CPU |

Part D is where the learning happens. Every piece of the PyTorch training loop gets its own cell, and the
markdown above each cell explains how that code works line by line.
""")

# =====================================================================================================  settings
md(r"""
## ⚙️ Settings
Everything you're expected to change is in this one cell.
""")

code(r'''
# ---- Data
DATASET_DIR = ""                      # "" = find it automatically under /kaggle/input
GROUPS = ["near", "far"]              # train one classifier per group, with identical settings
EXCLUDE_CLASSES = ["matir_jug"]       # no real scan to test it on; dropping it gives 7 near vs 7 far classes
COLOUR = "grey"                       # "grey" = shape only. Most real scans lost their colour in Blender, the
                                      # synthetic ones didn't, so colour would let the model cheat ("coloured = synthetic")
VIEWS = {"train": 10, "val": 2, "test": 10}   # point clouds made from each mesh (each a new random sample + turn)

# ---- Training
SEEDS = [0, 1, 2]                     # train each group 3 times with different randomness, to see how stable it is
EPOCHS = 60
BATCH_SIZE = 64
LEARNING_RATE = 1e-4                  # 1e-3 learned everything in epoch 1 (run 1); 1e-4 spreads it over ~5 epochs
HIDDEN = 256                          # size of the head's hidden layer
DROPOUT = 0.3                         # share of hidden numbers switched off at random while training (against memorising)
WEIGHT_DECAY = 1e-4                   # gently pulls weights towards 0 (also against memorising)

# ---- Re-use an earlier run (skip parts B-build and C, no GPU needed)
REUSE_DIR = ""                        # a folder with fingerprints.npz + cloud_info.csv from an earlier run, or "",
                                      # or "auto" = find them in an attached Kaggle dataset (CPU-only re-run, no GPU queue)

# ---- Output
RUN_NAME = "finetune_head"
RESULTS_DIR = "/kaggle/working/results"   # on Kaggle, everything under /kaggle/working is saved as the run's output
REPO_URL = "https://github.com/Md-Mosabbir/localpoint3d.git"
''')

# =====================================================================================================  part A
md(r"""
---
# Part A · Setup

### A1 · Get our code
We clone the repo to get `src/` (our helper modules). It goes into `/tmp/work`, not `/kaggle/working`,
because Kaggle saves everything in `/kaggle/working` as output, and we don't want gigabytes of code and
libraries in the output.

> 🧠 `!git clone ...` in a notebook runs a terminal command. `{REPO_URL}` inside a `!` line is replaced
> by the Python variable's value.
""")

code(r'''
import os
import sys

WORK = "/tmp/work"
REPO_DIR = f"{WORK}/localpoint3d"
os.makedirs(WORK, exist_ok=True)

if os.path.isdir(REPO_DIR):
    !git -C {REPO_DIR} pull
else:
    !git clone --depth 1 {REPO_URL} {REPO_DIR}

sys.path.insert(0, f"{REPO_DIR}/src")   # so `import finetune_data` finds our modules
''')

md(r"""
### A2 · Libraries
Kaggle already has PyTorch, numpy, pandas and matplotlib. We add `trimesh` (reads meshes, samples points
on their surface) and `plyfile` (reads `.ply` files).
""")

code(r'''
!pip install trimesh plyfile
''')

md(r"""
### A3 · Find the dataset and make a run folder
On Kaggle the attached dataset appears somewhere under `/kaggle/input/`. Instead of guessing the exact path,
we search for its `manifest.csv`. If it isn't found: **Add Input → Your Datasets → localpoint3d-dataset**.

`manifest.csv` has one row per 3D file. The columns that matter:
`path` · `source` (synthetic/real) · `group` (near/far/…) · `cls` (class) · `split` (train/val/test/extra).
""")

code(r'''
import glob
import json
from datetime import datetime

import numpy as np
import pandas as pd
from IPython.display import display


def find_dataset():
    if DATASET_DIR:
        return DATASET_DIR
    hits = glob.glob("/kaggle/input/**/manifest.csv", recursive=True)
    if not hits:
        raise FileNotFoundError("No manifest.csv under /kaggle/input. Attach the dataset: "
                                "Add Input -> Your Datasets -> localpoint3d-dataset")
    return os.path.dirname(hits[0])


if REUSE_DIR == "auto":
    hits = glob.glob("/kaggle/input/**/fingerprints.npz", recursive=True)
    if not hits:
        raise FileNotFoundError("REUSE_DIR = 'auto' but no fingerprints.npz under /kaggle/input")
    REUSE_DIR = os.path.dirname(hits[0])
DATA_DIR = "" if REUSE_DIR else find_dataset()
RUN_DIR = f"{RESULTS_DIR}/{RUN_NAME}_{datetime.now():%Y-%m-%d_%H%M}"
FIG_DIR = f"{RUN_DIR}/figures"
os.makedirs(FIG_DIR, exist_ok=True)
print("dataset :", DATA_DIR or "(re-using an earlier run)")
print("results :", RUN_DIR)
''')

# =====================================================================================================  part B
md(r"""
---
# Part B · Data

### B1 · Choose the files
We keep the near and far groups, the train/val/test splits, and drop the excluded classes.

> 🧠 `manifest[condition]` keeps only the rows where the condition is True. `&` means "and",
> `~` means "not", `.isin([...])` checks membership. `pd.crosstab` counts rows per combination,
> here class × split.
""")

code(r'''
if REUSE_DIR:
    print("Re-using an earlier run: skipped.")
else:
    manifest = pd.read_csv(f"{DATA_DIR}/manifest.csv")
    use = manifest[manifest.group.isin(GROUPS)
                   & manifest.split.isin(["train", "val", "test"])
                   & ~manifest.cls.isin(EXCLUDE_CLASSES)].reset_index(drop=True)
    missing = [p for p in use.path if not os.path.exists(f"{DATA_DIR}/{p}")]
    print(f"{len(use)} files chosen, {len(missing)} missing on disk")
    display(pd.crosstab([use.group, use.cls], use.split, margins=True))
''')

md(r"""
### B2 · Leak check: are we cheating?
**Data leakage** = the model sees the exam questions while studying. Then it can score well without learning anything.
We check it with code instead of trusting ourselves:
1. train and val contain **only synthetic** files, test **only real** ones;
2. no file appears on both sides (compared by `md5`, a fingerprint of the file's bytes);
3. every class we test on has training data (you can't recognise a class you never learned).

> 🧠 `assert condition, "message"` stops the notebook with that message if the condition is False.
> It turns "I'm pretty sure" into "the code proved it".
""")

code(r'''
if not REUSE_DIR:
    study = use[use.split.isin(["train", "val"])]
    exam = use[use.split == "test"]
    assert set(study.source) == {"synthetic"}, "a real scan is in train/val!"
    assert set(exam.source) == {"real"}, "a synthetic file is in the test set!"
    assert not set(study.md5) & set(exam.md5), "the same file is in training and test!"
    untrained = set(exam.cls) - set(use[use.split == "train"].cls)
    assert not untrained, f"test classes with no training data: {untrained}"
    print("✅ No leaks: train/val = synthetic only, test = real only, no shared files.")
''')

md(r"""
### B3 · Build the point clouds
Each mesh becomes several 8,192-point clouds ("views", see `VIEWS` in the settings). For each view
(`src/finetune_data.py`):
1. pick 8,192 random points on the mesh **surface** (bigger triangles get more points);
2. real scans only: turn them **Z-up → Y-up**. Our Blender exports stand on the z-axis, TripoSR meshes on the y-axis.
   Without this, every real scan would reach the model lying on its side;
3. **augmentation**: spin around the vertical axis by a random angle and tilt up to 10°.
   A rickshaw is a rickshaw from any side, so the model should learn the shape, not one camera angle;
4. centre the cloud and scale it so the farthest point is at distance 1 (PointLLM's input format);
5. colour → grey (see `COLOUR`).

The test scans get views too. Averaging the model's answer over 10 views of one scan is called
**test-time augmentation**: one unlucky angle can't decide the result.

> 🧠 This runs on all CPU cores at once (`ProcessPoolExecutor`): each core builds clouds for different files.
""")

code(r'''
import time
import finetune_data as fd

CLOUDS_FILE = f"{WORK}/clouds.npz"
if REUSE_DIR:
    info = pd.read_csv(f"{REUSE_DIR}/cloud_info.csv")
    print(f"Re-using {len(info)} clouds from {REUSE_DIR}")
else:
    start = time.time()
    clouds, info = fd.build_clouds(use, DATA_DIR, VIEWS, colour=COLOUR, seed=0, workers=os.cpu_count())
    np.savez(CLOUDS_FILE, clouds=clouds)
    info.to_csv(f"{RUN_DIR}/cloud_info.csv", index=False)
    print(f"{clouds.shape[0]} clouds of {clouds.shape[1]} points in {time.time() - start:.0f} s "
          f"({clouds.nbytes / 1e9:.1f} GB in memory)")
    display(info.groupby(["group", "split"]).size().unstack())
''')

md(r"""
### B4 · Look before you train
Always look at what the model will get. Below: one synthetic and one real cloud of the same class, seen from the front
(x across, y up). **Both should stand upright.** If the real one lies on its side, the Z-up → Y-up turn is wrong.
""")

code(r'''
import matplotlib.pyplot as plt


def front_view(ax, cloud, title):
    ax.scatter(cloud[:, 0], cloud[:, 1], s=0.2, c="#333333")
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=9)


if not REUSE_DIR:
    shown = [c for c in ["tubewell", "thela_gari", "piri", "bodna"] if c in set(info[info.split == "test"].cls)][:3]
    fig, axes = plt.subplots(len(shown), 3, figsize=(8, 2.8 * len(shown)))
    for row, cls in zip(np.atleast_2d(axes), shown):
        syn = info[(info.cls == cls) & (info.split == "train")].index[:2]
        real = info[(info.cls == cls) & (info.split == "test")].index[0]
        front_view(row[0], clouds[syn[0]], f"synthetic {cls}, view 1")
        front_view(row[1], clouds[syn[1]], f"synthetic {cls}, view 2")
        front_view(row[2], clouds[real], f"REAL {cls}")
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/input_check.png", dpi=150)
    plt.show()
''')

# =====================================================================================================  part C
md(r"""
---
# Part C · Fingerprints from the frozen encoder (GPU)

PointLLM's 3D encoder (Point-BERT) cuts a cloud into 512 small patches plus one summary token and describes each
with 384 numbers: a `(513, 384)` table. We average the 513 rows into **one fingerprint of 384 numbers**.
Similar shapes → similar fingerprints. We used the same fingerprints for the OOD distance test in notebook 04.

The encoder is **frozen**: we only read from it. So we can compute every fingerprint **once**, save it, and then
train the head on the saved numbers as often as we like. That's why Part D doesn't need a GPU.

PointLLM needs Python 3.10 + torch 2.0.1, older than Kaggle's own Python. So, like notebooks 01–04, it gets its own
environment (`uv venv`), and `src/embed_clouds.py` runs inside it as a separate program.
The first run downloads the model (~14 GB) and takes a while.
""")

code(r'''
import subprocess

POINTLLM_DIR = f"{WORK}/PointLLM"
VENV = f"{WORK}/venv"
PY = f"{VENV}/bin/python"

if not REUSE_DIR:
    if not os.path.isdir(POINTLLM_DIR):
        !git clone --depth 1 https://github.com/InternRobotics/PointLLM.git {POINTLLM_DIR}
    !pip install uv
    if not os.path.isdir(VENV):
        !uv venv --python 3.10 {VENV}
    else:
        print("venv already exists, keeping it")
''')

md(r"""
Install PointLLM and its exact old library versions into that environment (a few minutes).

**`"torch==2.0.1"` is repeated in every command on purpose.** PointLLM's own package list doesn't pin torch, so
without it the second command quietly replaces 2.0.1 with the newest torch (we saw it install 2.14 built for CUDA 13
on our first Kaggle run). Naming the version each time forces `uv` to pick the other packages around it instead.
""")

code(r'''
if not REUSE_DIR:
    !cd {POINTLLM_DIR} && uv pip install --python {PY} "torch==2.0.1" "numpy<2"
    !cd {POINTLLM_DIR} && uv pip install --python {PY} -e . "torch==2.0.1" "numpy<2"
    !cd {POINTLLM_DIR} && uv pip install --python {PY} accelerate plyfile trimesh "torch==2.0.1" "numpy<2"
''')

md(r"""
**Check before the long download:** the environment must have torch 2.0.1 and see the GPU. If not, stop here instead
of finding out after downloading 14 GB.
""")

code(r'''
if not REUSE_DIR:
    check = subprocess.run([PY, "-c", "import torch; print(torch.__version__, torch.cuda.is_available())"],
                           capture_output=True, text=True)
    print(check.stdout, check.stderr[-2000:])
    version, gpu = check.stdout.split()
    assert version.startswith("2.0.1"), f"wrong torch in the PointLLM environment: {version}"
    assert gpu == "True", "the PointLLM environment cannot see the GPU (Settings -> Accelerator -> GPU T4)"
    print("✅ torch 2.0.1 with GPU")
''')

md(r"""
Run the encoder on every cloud. The log streams below while it works.

> 🧠 `subprocess.Popen` starts another program (here: Python 3.10 running `embed_clouds.py`) and lets us read
> its output line by line while it runs.
""")

code(r'''
import subprocess

FP_FILE = f"{RUN_DIR}/fingerprints.npz"
if REUSE_DIR:
    vectors = np.load(f"{REUSE_DIR}/fingerprints.npz")["vectors"]
else:
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}   # keep Kaggle's own packages out of the venv
    env["POINTLLM_DIR"] = POINTLLM_DIR
    proc = subprocess.Popen([PY, "-u", f"{REPO_DIR}/src/embed_clouds.py", CLOUDS_FILE, FP_FILE],
                            cwd=POINTLLM_DIR, env=env, text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    for line in proc.stdout:
        print(line, end="")
    if proc.wait() != 0:
        raise RuntimeError("embed_clouds.py failed, read the log above")
    vectors = np.load(FP_FILE)["vectors"]
print("fingerprints:", vectors.shape)
assert len(vectors) == len(info), "one fingerprint per cloud expected"
''')

md(r"""
**Quick sanity check.** If the encoder "sees" shape, two views of the *same* object should be more alike than views of
*different* objects. We compare with **cosine similarity** (1 = pointing the same way, 0 = unrelated).
""")

code(r'''
def cosine(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


rng = np.random.default_rng(0)
train_idx = info.index[info.split == "train"].to_numpy()
same, other = [], []
for i in rng.choice(train_idx, 300):
    twins = info.index[(info.path == info.path[i]) & (info.index != i)]
    strangers = info.index[(info.split == "train") & (info.cls != info.cls[i])]
    same.append(cosine(vectors[i], vectors[rng.choice(twins)]))
    other.append(cosine(vectors[i], vectors[rng.choice(strangers)]))
print(f"same object, different view : {np.mean(same):.3f}")
print(f"different class             : {np.mean(other):.3f}")
''')

# =====================================================================================================  part D
md(r"""
---
# Part D · PyTorch: training the head

This is the loop fast.ai runs for you inside `learn.fit()`, written out piece by piece:

```
fingerprints ─▶ standardise ─▶ Dataset ─▶ DataLoader (batches) ─▶ model ─▶ logits ─▶ loss
                                                                     ▲                 │
                                                                     └── optimizer ◀── backward()
```

We train **one head per group** (near, far), each choosing among 7 classes, and record the loss every epoch.
Those numbers become the **loss curves**.
""")

md(r"""
### D1 · Pick one group's data

> 🧠 A neural network needs numbers, not names, so each class gets an index: `bodna → 0, hurricane_lamp → 1, …`.
> `classes.index(name)` finds a name's position in the list.
""")

code(r'''
def group_arrays(group):
    """Fingerprints (x) and class numbers (y) for one group, per split."""
    rows = info[info.group == group]
    classes = sorted(rows[rows.split == "train"].cls.unique())
    out = {}
    for split in ["train", "val", "test"]:
        part = rows[rows.split == split]
        out[split] = (vectors[part.index], np.array([classes.index(c) for c in part.cls]))
    return out, classes


example, example_classes = group_arrays("near")
print("near classes:", example_classes)
for split, (x, y) in example.items():
    print(f"{split:5s}: x {x.shape}, y {y.shape}")
''')

md(r"""
### D2 · Standardise the fingerprints
The 384 numbers have different typical sizes: some around 0.01, some around 3. Networks learn faster when every input
is on the same scale, so we shift each column to mean 0 and stretch it to standard deviation 1:
`x_std = (x - mean) / std`.

**Important:** mean and std come from the **training set only**, and the same numbers are then applied to val and test.
Computing them on test data would be a small leak: the model would "know" something about the exam.
""")

code(r'''
def standardise(train_x, *others):
    mean = train_x.mean(axis=0)
    std = train_x.std(axis=0) + 1e-6
    return [(x - mean) / std for x in (train_x, *others)]


a, b = standardise(example["train"][0], example["val"][0])
print(f"train after: mean {a.mean():+.3f}, std {a.std():.3f}   val after: mean {b.mean():+.3f}, std {b.std():.3f}")
''')

md(r"""
### D3 · A PyTorch `Dataset`
A `Dataset` is PyTorch's way of saying "here are my examples". It needs exactly three methods:
- `__init__`: store the data, as **tensors** (PyTorch's arrays, which can live on a GPU and track gradients);
- `__len__`: how many examples there are;
- `__getitem__(i)`: return example number `i` as `(input, label)`.

> 🧠 Methods with double underscores are Python's "magic" methods: `len(ds)` calls `ds.__len__()`, and
> `ds[5]` calls `ds.__getitem__(5)`.
>
> 🧠 dtypes: inputs are `float32` (`torch.float32`), class labels are whole numbers (`torch.long`).
> `CrossEntropyLoss` insists on `long` labels.
""")

code(r'''
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


class FingerprintDataset(Dataset):
    def __init__(self, x, y):
        self.x = torch.tensor(x, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.x[i], self.y[i]


ds = FingerprintDataset(*example["train"])
print(len(ds), "examples; first one:", ds[0][0].shape, "label", ds[0][1].item())
''')

md(r"""
### D4 · `DataLoader`: serving batches
The model doesn't learn from one example at a time, and not from all at once either. It learns from **batches**
(here 64). A `DataLoader` wraps a `Dataset` and hands out batches.

`shuffle=True` for training mixes the order every epoch, so the model can't learn anything from the order.
Validation and test don't need shuffling.
""")

code(r'''
loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True)
xb, yb = next(iter(loader))     # take one batch to look at
print("one batch:", xb.shape, yb.shape, "labels:", yb[:10].tolist())
''')

md(r"""
### D5 · The model: a small head
Input: 384 numbers. Output: **7 numbers, one score per class**, called **logits**. The biggest logit is the guess.

```
384 ─▶ Linear ─▶ 256 ─▶ ReLU ─▶ Dropout ─▶ Linear ─▶ 7 logits
```
- `nn.Linear(a, b)`: every output is a weighted sum of all inputs (+ a bias). The weights are what training learns.
- `nn.ReLU()`: keeps positives, turns negatives into 0. Without it, two Linears in a row are just one Linear,
  and the network couldn't learn curved boundaries between classes.
- `nn.Dropout(p)`: while training, switches off a random share `p` of the 256 numbers each step, so the model can't lean
  on any single one. It's automatically off during evaluation.

> 🧠 Every PyTorch model is a class that inherits `nn.Module`, builds its layers in `__init__`, and says how data flows
> in `forward(x)`. Calling `model(x)` runs `forward`. `nn.Sequential` chains layers in order.
""")

code(r'''
class Head(nn.Module):
    def __init__(self, n_in, n_classes, hidden=HIDDEN, dropout=DROPOUT):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(n_in, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, n_classes),
        )

    def forward(self, x):
        return self.layers(x)


model = Head(384, len(example_classes))
print(model)
print("trainable numbers (weights + biases):", sum(p.numel() for p in model.parameters()))
print("logits for one batch:", model(xb).shape)
''')

md(r"""
### D6 · Loss and optimizer
**Loss = how wrong the model is, as one number.** For classification we use **cross-entropy**:
the logits are turned into probabilities (softmax), and the loss is `−log(probability of the correct class)`.

| model gives the right class | loss |
|---|---|
| 1/7 = 14 % (pure guessing among 7) | **1.95** = ln 7 |
| 50 % | 0.69 |
| 90 % | 0.11 |

So both curves should **start near 1.95**: before training, the head is guessing. That makes near and far comparable.

**Class weights.** Tubewell has 79 training meshes, thela gari only 9. Without care, the model would get rewarded for
saying "tubewell" a lot. We give each class a weight `total / (n_classes × count)`, so rare classes count more per
example and every class matters equally overall.

**Optimizer = who changes the weights.** After `loss.backward()` computes, for every weight, which direction makes the
loss smaller (the **gradient**), the optimizer takes a small step that way. **AdamW** is the usual default:
`lr` = step size, `weight_decay` = gentle pull towards small weights.
""")

code(r'''
def class_weights(y, n_classes):
    counts = np.bincount(y, minlength=n_classes)
    return torch.tensor(len(y) / (n_classes * counts), dtype=torch.float32)


w = class_weights(example["train"][1], len(example_classes))
print({c: round(float(v), 2) for c, v in zip(example_classes, w)})
loss_fn = nn.CrossEntropyLoss(weight=w)
print("loss of the untrained head on one batch:", round(loss_fn(model(xb), yb).item(), 3), "(guessing = 1.95)")
''')

md(r"""
### D7 · The training loop
One **epoch** = one pass over all training batches. For each batch, the 5 steps every PyTorch training does:
```python
logits = model(x)            # 1. forward: make guesses
loss = loss_fn(logits, y)    # 2. measure how wrong
optimizer.zero_grad()        # 3. clear the previous batch's gradients (PyTorch adds them up otherwise)
loss.backward()              # 4. backward: compute the gradient of every weight
optimizer.step()             # 5. update the weights a little
```
For **validation** we only do steps 1–2. No learning, just measuring, and no gradients
(`torch.no_grad()`, which saves memory and time).
`model.train()` / `model.eval()` switch Dropout on/off.

We write one function for both: if it gets an optimizer it trains, otherwise it only measures.
""")

code(r'''
def run_epoch(model, loader, loss_fn, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss, correct, seen = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for x, y in loader:
            logits = model(x)
            loss = loss_fn(logits, y)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(y)
            correct += (logits.argmax(dim=1) == y).sum().item()
            seen += len(y)
    return total_loss / seen, correct / seen
''')

md(r"""
### D8 · Put it together: train one group
`train_group` wires D1–D7 together and records train/val loss and accuracy after **every epoch** (the history).

**Which model do we keep?** The one from the epoch with the **lowest validation loss**. Later epochs may start
**overfitting**: training loss keeps falling while validation loss rises, because the model memorises the training
clouds. We choose by **val**, never by test. Test stays untouched until the end.

> 🧠 `copy.deepcopy(model.state_dict())` saves a snapshot of all weights. `load_state_dict` puts them back.
> `torch.manual_seed(seed)` makes the random parts (starting weights, shuffling, dropout) repeatable.
""")

code(r'''
import copy


def train_group(group, seed):
    torch.manual_seed(seed)
    data, classes = group_arrays(group)
    (x_train, y_train), (x_val, y_val), (x_test, y_test) = data["train"], data["val"], data["test"]
    mean, std = x_train.mean(axis=0), x_train.std(axis=0) + 1e-6       # kept so the saved head can be re-used
    x_train, x_val, x_test = standardise(x_train, x_val, x_test)

    train_loader = DataLoader(FingerprintDataset(x_train, y_train), batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(FingerprintDataset(x_val, y_val), batch_size=BATCH_SIZE)

    model = Head(x_train.shape[1], len(classes))
    loss_fn = nn.CrossEntropyLoss(weight=class_weights(y_train, len(classes)))
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

    history, best = [], (float("inf"), None, 0)
    val_loss, val_acc = run_epoch(model, val_loader, loss_fn)              # epoch 0 = before any training
    train_loss, train_acc = run_epoch(model, train_loader, loss_fn)
    history.append({"epoch": 0, "train_loss": train_loss, "val_loss": val_loss, "train_acc": train_acc, "val_acc": val_acc})
    for epoch in range(1, EPOCHS + 1):
        train_loss, train_acc = run_epoch(model, train_loader, loss_fn, optimizer)
        val_loss, val_acc = run_epoch(model, val_loader, loss_fn)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
                        "train_acc": train_acc, "val_acc": val_acc})
        if val_loss < best[0]:
            best = (val_loss, copy.deepcopy(model.state_dict()), epoch)

    model.load_state_dict(best[1])
    history = pd.DataFrame(history).assign(group=group, seed=seed)
    return {"model": model, "history": history, "classes": classes, "best_epoch": best[2], "mean": mean, "std": std,
            "x_test": x_test, "y_test": y_test, "x_val": x_val, "y_val": y_val}


runs = {}
for group in GROUPS:
    for seed in SEEDS:
        runs[(group, seed)] = train_group(group, seed)
        h = runs[(group, seed)]["history"]
        best = runs[(group, seed)]["best_epoch"]
        print(f"{group:4s} seed {seed}: best epoch {best:2d}, val loss {h.val_loss[best]:.3f}, val acc {h.val_acc[best]:.0%}")
history = pd.concat([r["history"] for r in runs.values()], ignore_index=True)
''')

# =====================================================================================================  part E
md(r"""
---
# Part E · Results

### E1 · Loss curves: near vs far
Solid line = **validation** (synthetic clouds the model never trained on), dashed = **training**.
Lines = average of the seeds, shaded band = lowest to highest seed.

How to read it:
- both start near **1.95** (guessing among 7);
- **steeper early drop = faster learning** → the hypothesis says near falls faster than far;
- a val line that flattens or rises while train keeps falling = overfitting.
""")

code(r'''
import charts

STYLE = {"near": {"colour": charts.GROUP_STYLE["near_ood"]["colour"], "label": "near-OOD"},
         "far": {"colour": charts.GROUP_STYLE["far_ood"]["colour"], "label": "far-OOD"}}

fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(12, 4.5))
for group in GROUPS:
    g = history[history.group == group].groupby("epoch")
    colour, label = STYLE[group]["colour"], STYLE[group]["label"]
    for column, ax in [("loss", ax_loss), ("acc", ax_acc)]:
        val, train = g[f"val_{column}"], g[f"train_{column}"]
        ax.plot(val.mean().index, val.mean(), color=colour, lw=2, label=f"{label} · validation")
        ax.fill_between(val.mean().index, val.min(), val.max(), color=colour, alpha=0.15)
        ax.plot(train.mean().index, train.mean(), color=colour, lw=1, ls="--", label=f"{label} · training")
ax_loss.axhline(np.log(7), color="grey", lw=0.8, ls=":")
ax_loss.text(EPOCHS, np.log(7), " guessing (ln 7)", va="bottom", ha="right", fontsize=8, color="grey")
ax_acc.axhline(1 / 7, color="grey", lw=0.8, ls=":")
ax_acc.text(EPOCHS, 1 / 7, " guessing (1/7)", va="bottom", ha="right", fontsize=8, color="grey")
ax_loss.set(title="Loss (lower = better)", xlabel="epoch", ylabel="cross-entropy loss")
ax_acc.set(title="Accuracy on synthetic clouds", xlabel="epoch", ylabel="accuracy", ylim=(0, 1))
ax_acc.yaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1.0))
ax_loss.legend(fontsize=8)
for ax in (ax_loss, ax_acc):
    ax.grid(alpha=0.3)
plt.suptitle("Fine-tuning a classifier head on frozen PointLLM fingerprints", fontweight="bold")
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/loss_curves.png", dpi=200)
plt.show()
''')

md(r"""
### E2 · How fast did each group converge?
"Converged" needs a definition we can compute. Ours: **the first epoch where the validation loss has done 90 % of its
total improvement** (from epoch 0 down to its lowest value). Fewer epochs = faster.
""")

code(r'''
def epochs_to_converge(val_loss, share=0.9):
    start, lowest = val_loss.iloc[0], val_loss.min()
    target = start - share * (start - lowest)
    return int(np.argmax(val_loss.to_numpy() <= target))


rows = []
for (group, seed), r in runs.items():
    h = r["history"]
    rows.append({"group": group, "seed": seed, "epochs_to_90%": epochs_to_converge(h.val_loss),
                 "lowest_val_loss": round(h.val_loss.min(), 3), "best_val_acc": round(h.val_acc.max(), 3)})
convergence = pd.DataFrame(rows)
display(convergence.groupby("group")[["epochs_to_90%", "lowest_val_loss", "best_val_acc"]].agg(["mean", "min", "max"]).round(3))
''')

md(r"""
### E3 · The final exam: our real scans
Now, once, the test set. For each real scan we average the predicted probabilities over its 10 views
(test-time augmentation) and over the 3 seeds' models (an **ensemble**: three opinions are steadier than one).
The class with the highest average probability is the answer.

For reference: out of the box (notebooks 03/04), PointLLM got **0/14 near** and **0/8 far** Bangladeshi scans right
in multiple choice. Guessing among 7 classes would get ~14 %.
""")

code(r'''
def predict_test(group):
    first = runs[(group, SEEDS[0])]
    probs = 0
    for seed in SEEDS:
        r = runs[(group, seed)]
        r["model"].eval()
        with torch.no_grad():
            probs = probs + torch.softmax(r["model"](torch.tensor(r["x_test"], dtype=torch.float32)), dim=1).numpy()
    probs = probs / len(SEEDS)
    rows = info[(info.group == group) & (info.split == "test")].reset_index(drop=True)
    table = rows.assign(**{c: probs[:, i] for i, c in enumerate(first["classes"])})
    per_scan = table.groupby(["path", "cls"])[first["classes"]].mean()     # average over the 10 views
    out = []
    for (path, true_cls), p in per_scan.iterrows():
        ranked = p.sort_values(ascending=False)
        out.append({"group": group, "scan": os.path.basename(path), "true": true_cls,
                    "predicted": ranked.index[0], "confidence": round(ranked.iloc[0], 2),
                    "correct": ranked.index[0] == true_cls, "in_top_3": true_cls in ranked.index[:3],
                    "top_3": ", ".join(f"{c} {v:.0%}" for c, v in ranked.iloc[:3].items())})
    return pd.DataFrame(out)


test_results = pd.concat([predict_test(g) for g in GROUPS], ignore_index=True)
display(test_results)
summary = test_results.groupby("group").agg(scans=("scan", "size"), top1=("correct", "sum"), top3=("in_top_3", "sum"))
summary["top1_%"] = (summary.top1 / summary.scans * 100).round(0)
summary["top3_%"] = (summary.top3 / summary.scans * 100).round(0)
display(summary)
''')

md(r"""
### E4 · Before vs after, in one picture
Real scans only. "Before" = PointLLM out of the box (multiple choice, notebooks 03/04). "After" = our trained head.
""")

code(r'''
BEFORE = {"near": 0.0, "far": 0.0}       # PointLLM multiple choice: 0/14 near, 0/8 far (reports/2026-11-07_far_ood)
fig, ax = plt.subplots(figsize=(7, 4))
x = np.arange(len(GROUPS))
after = [summary.loc[g, "top1"] / summary.loc[g, "scans"] for g in GROUPS]
ax.bar(x - 0.2, [BEFORE[g] for g in GROUPS], 0.4, color=charts.NEUTRAL, label="before: PointLLM out of the box")
bars = ax.bar(x + 0.2, after, 0.4, color=[STYLE[g]["colour"] for g in GROUPS], label="after: trained head")
for b, g in zip(bars, GROUPS):
    ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.02,
            f"{summary.loc[g, 'top1']}/{summary.loc[g, 'scans']}", ha="center", fontsize=10)
ax.axhline(1 / 7, color="grey", ls=":", lw=0.8)
ax.text(len(GROUPS) - 0.5, 1 / 7, "guessing", fontsize=8, color="grey", va="bottom", ha="right")
ax.set_xticks(x, [STYLE[g]["label"] for g in GROUPS])
ax.set(ylim=(0, 1), ylabel="real scans recognised (top-1)", title="Recognising our real scans: before vs after")
ax.yaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1.0))
ax.legend(fontsize=8, loc="upper left")
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/before_after.png", dpi=200)
plt.show()
''')

md(r"""
### E5 · Where does it get confused? (validation, synthetic)
A **confusion matrix**: rows = true class, columns = predicted class. The diagonal is correct, and anything off the
diagonal shows which classes get mixed up. We use the validation set: it has enough examples per class
(the real test set is too small for this).
""")

code(r'''
fig, axes = plt.subplots(1, len(GROUPS), figsize=(6 * len(GROUPS), 5))
for ax, group in zip(np.atleast_1d(axes), GROUPS):
    r = runs[(group, SEEDS[0])]
    r["model"].eval()
    with torch.no_grad():
        pred = r["model"](torch.tensor(r["x_val"], dtype=torch.float32)).argmax(dim=1).numpy()
    n = len(r["classes"])
    cm = np.zeros((n, n), dtype=int)
    for t, p in zip(r["y_val"], pred):
        cm[t, p] += 1
    share = cm / cm.sum(axis=1, keepdims=True)
    ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
    for i in range(n):
        for j in range(n):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8, color="white" if share[i, j] > 0.5 else "black")
    ax.set_xticks(range(n), r["classes"], rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(n), r["classes"], fontsize=8)
    ax.set(xlabel="predicted", ylabel="true", title=f"{STYLE[group]['label']} · validation")
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/confusion_val.png", dpi=200)
plt.show()
''')

# =====================================================================================================  part F
md(r"""
---
# Part F · Save everything
All tables, figures and the trained heads (`heads.pt`: weights + standardisation numbers + class names) go to the run folder. On Kaggle it becomes the run's **Output**, which you can download
(or fetch with `kaggle kernels output`). `fingerprints.npz` + `cloud_info.csv` let anyone re-train the head
**on a laptop CPU, without a GPU**: set `REUSE_DIR` to the folder that holds them.
""")

code(r'''
history.to_csv(f"{RUN_DIR}/history.csv", index=False)
convergence.to_csv(f"{RUN_DIR}/convergence.csv", index=False)
test_results.to_csv(f"{RUN_DIR}/test_predictions.csv", index=False)
if REUSE_DIR:
    np.savez(f"{RUN_DIR}/fingerprints.npz", vectors=vectors)
    info.to_csv(f"{RUN_DIR}/cloud_info.csv", index=False)
settings = {k: globals()[k] for k in ["GROUPS", "EXCLUDE_CLASSES", "COLOUR", "VIEWS", "SEEDS", "EPOCHS", "BATCH_SIZE",
                                      "LEARNING_RATE", "HIDDEN", "DROPOUT", "WEIGHT_DECAY"]}
result = {"settings": settings,
          "convergence_epochs_mean": convergence.groupby("group")["epochs_to_90%"].mean().to_dict(),
          "test": summary[["scans", "top1", "top3"]].astype(int).to_dict(orient="index")}
with open(f"{RUN_DIR}/summary.json", "w") as f:
    json.dump(result, f, indent=2)
torch.save({"classes": {g: runs[(g, SEEDS[0])]["classes"] for g in GROUPS},       # the trained heads, for new scans
            "heads": {f"{g}_seed{s}": {"weights": r["model"].state_dict(), "mean": r["mean"], "std": r["std"]}
                      for (g, s), r in runs.items()},
            "settings": settings}, f"{RUN_DIR}/heads.pt")
print(json.dumps(result, indent=2))
print("\nSaved in", RUN_DIR)
for name in sorted(os.listdir(RUN_DIR)):
    print("  ", name)
''')

md(r"""
---
## Honest notes for the presentation
- **Small test set:** 13 near and 7 far real scans; far covers only 3 of its 7 classes (no cleaned real rickshaw yet).
  One scan more or less moves the percentage a lot. Today's new scans will make this stronger once they're cleaned.
- **Unique objects vs views:** some classes have few source photos (thela gari 11, piri 13, van 14). Views are
  augmented copies, not new objects.
- **Synthetic → real gap:** TripoSR guesses the hidden back side of each object, and real scans have holes and noise.
  The val accuracy (synthetic) vs test accuracy (real) gap measures exactly this.
- **Frozen encoder:** only the head learned. If accuracy is limited, the encoder's fingerprints may not separate these
  shapes well. That's the motivation for LoRA (training inside PointLLM) in the next phase.
""")


# =====================================================================================================  write
def to_cell(kind, text, number):
    lines = text.split("\n")
    source = [line + "\n" for line in lines[:-1]] + [lines[-1]]
    cell = {"cell_type": kind, "id": f"cell-{number:02d}", "metadata": {}, "source": source}
    if kind == "code":
        cell.update({"execution_count": None, "outputs": []})
    return cell


notebook = {
    "cells": [to_cell(k, t, i) for i, (k, t) in enumerate(CELLS)],
    "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                 "language_info": {"name": "python"},
                 "accelerator": "GPU"},
    "nbformat": 4,
    "nbformat_minor": 5,
}
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "06_finetune_head.ipynb")
with open(out, "w") as f:
    json.dump(notebook, f, indent=1, ensure_ascii=False)
print(f"wrote {out} ({len(CELLS)} cells)")
