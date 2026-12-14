# 01 · Concepts you need

Short primers. Each one says **why** the idea matters in this project, then shows a tiny example you can paste
into Python (NumPy examples need only `pip install numpy`; the PyTorch example needs `pip install torch`).
None of these examples touch the project's data, so they run anywhere.

---

## 1 · NumPy arrays and shapes

**Why it matters.** Every point cloud, fingerprint and prediction in this project is a NumPy array, and most bugs
are shape bugs. Get into the habit of printing `.shape`.

An array has a **shape**: a tuple with one number per axis. `(8192, 3)` means 8,192 rows and 3 columns.

```python
import numpy as np

a = np.array([[1.0, 2.0, 3.0],
              [4.0, 5.0, 6.0]])
print(a.shape)          # (2, 3): 2 points, 3 numbers each
print(a[0])             # first row  -> [1. 2. 3.]
print(a[:, 2])          # third column (all z values) -> [3. 6.]
print(a.mean(axis=0))   # average over rows -> [2.5 3.5 4.5]   shape (3,)
print(a.mean(axis=1))   # average over columns -> [2. 5.]     shape (2,)
```

`axis=0` means "collapse the rows". That one line is exactly how a fingerprint is made from Point-BERT's tokens:
`(513, 384).mean(axis=0)` → `(384,)` (in PyTorch it's `.mean(dim=0)`, same idea).

**Broadcasting.** NumPy lets you combine arrays of different shapes when the trailing sizes match:

```python
points = np.random.rand(5, 3)       # (5, 3)
centre = points.mean(axis=0)        # (3,)
moved = points - centre             # (5, 3) - (3,) -> centre is subtracted from every row
print(moved.mean(axis=0).round(6))  # ~[0. 0. 0.]
```

**Stacking.** Many clouds of the same size become one 3D array:

```python
clouds = np.stack([np.zeros((8192, 6)), np.ones((8192, 6))])
print(clouds.shape)                 # (2, 8192, 6): 2 clouds, 8192 points, xyz+rgb
```

---

## 2 · A point cloud is just an (N, 3) array

**Why it matters.** A 3D scan becomes a table of coordinates. Everything the models "see" is in that table:
there is no picture, only positions (and optionally colours).

```python
import numpy as np

rng = np.random.default_rng(0)
xyz = rng.uniform(-1, 1, size=(1000, 3))         # 1000 random points in a cube
rgb = np.full((1000, 3), 0.5)                    # all grey (0.5 is what this project uses for "grey")
cloud = np.concatenate([xyz, rgb], axis=1)       # (1000, 6) -- the layout PointLLM expects
print(cloud.shape, xyz.min(axis=0).round(2), xyz.max(axis=0).round(2))
```

In this project:

- `src/pc_io.py:load_points` returns `xyz` `(N, 3)` and `rgb` `(N, 3)` (or `None` when the file has no colour).
- PointLLM wants exactly **8,192** points, so we pick 8,192 out of the (often hundreds of thousands of) scan points:
  `pointllm_helpers.py:preprocess` uses farthest point sampling; `finetune_data.py:make_views` picks random
  points on the mesh surface. (Two different samplers: see `02_src_walkthrough.md`.)
- Colours are in `[0, 1]`. Files store them as 0–255; `pc_io.py:_ply_vertices` divides by 255.

---

## 3 · Normalising to a unit sphere

**Why it matters.** A real rickshaw is about 3 m long, a cup about 10 cm. The models were trained on objects
scaled to fit inside a ball of radius 1, so we do the same. After this, only **shape** is left, not size or position.

```python
import numpy as np

def normalise(xyz):
    centred = xyz - xyz.mean(axis=0)                    # move the centre to (0, 0, 0)
    radius = np.linalg.norm(centred, axis=1).max()      # distance of the farthest point
    return centred / radius                             # now every point is within distance 1

cup = np.random.default_rng(1).normal(size=(500, 3)) * 0.05 + [3.0, 2.0, 0.8]
out = normalise(cup)
print(np.linalg.norm(out, axis=1).max())   # 1.0 (up to rounding)
```

This is what `finetune_data.py:normalise` and the end of `pointllm_helpers.py:preprocess` do.

**Honest weakness.** Because the scale comes from the single farthest point, **one stray speck** a few metres away
shrinks the real object to a dot. That's why `src/cleanup.py:remove_specks` exists (`CLAUDE.md`, "Speck removal").

---

## 4 · Rotation matrices: Z-up vs Y-up

**Why it matters.** Different tools disagree about which axis points "up". Scaniverse PLY exports and the
Blender-exported real scans are **Z-up**; Scaniverse OBJ exports and TripoSR meshes are **Y-up** (`CLAUDE.md`,
"Facts worth remembering"). If training data is Y-up and test scans are Z-up, the model sees a rickshaw lying on
its side. So real scans are rotated by −90° about the X axis before use.

A rotation is a 3×3 matrix `R`. To rotate many points stored as rows, multiply by its transpose: `xyz @ R.T`.

```python
import numpy as np

def rotation_x(deg):
    t = np.radians(deg)
    c, s = np.cos(t), np.sin(t)
    return np.array([[1, 0, 0],
                     [0, c, -s],
                     [0, s,  c]])

up_in_z = np.array([[0.0, 0.0, 1.0]])     # a point straight "up" in a Z-up file
turned = up_in_z @ rotation_x(-90).T
print(turned.round(6))                    # [[0. 1. 0.]] -> now "up" is +Y
```

The project's own version is `finetune_data.py:rotation_x` and the constant `finetune_data.Z_UP_TO_Y_UP =
rotation_x(-90)`. Notebooks 01–04 use the named options in `pointllm_helpers.ROTATIONS` (`"-90 deg about X"`, …).

**Try it:** rotate by +90 instead and check that "up" becomes −Y.

---

## 5 · Cosine distance

**Why it matters.** The gate, the kNN baselines and the embedding map all compare fingerprints with cosine
distance. It ignores how long a vector is and only looks at the direction it points in.

- cosine similarity = `a·b / (|a| |b|)`: 1 = same direction, 0 = unrelated, −1 = opposite
- cosine distance = `1 − similarity`: 0 = same, 1 = unrelated, 2 = opposite

```python
import numpy as np

def cosine_distance(a, b):
    return 1 - a @ b / (np.linalg.norm(a) * np.linalg.norm(b))

a = np.array([1.0, 0.0])
print(cosine_distance(a, np.array([5.0, 0.0])))   # 0.0  (same direction, different length)
print(cosine_distance(a, np.array([0.0, 2.0])))   # 1.0  (at right angles)
```

A trick used all over `src/open_set.py`, `src/gate_recalibration.py` and `src/embedding_map.py`: first scale every
vector to length 1 ("unit"), then the cosine similarity of all pairs is just a matrix product.

```python
X = np.random.default_rng(0).normal(size=(4, 384))          # 4 fingerprints
Xu = X / np.linalg.norm(X, axis=1, keepdims=True)           # each row now has length 1
sim = Xu @ Xu.T                                             # (4, 4) cosine similarities
print(np.diag(sim).round(6))                                # [1. 1. 1. 1.]: each vs itself
```

(`open_set.py:unit` also **standardises** each of the 384 columns with the training mean and spread before
scaling to length 1, so that no single column dominates. See `02_src_walkthrough.md`.)

---

## 6 · kNN (k nearest neighbours)

**Why it matters.** kNN appears three times in this project:

1. as a **classifier baseline** (notebook 07): the class most common among the 5 nearest training fingerprints;
2. as the **gate's score**: the average distance to the 5 nearest training fingerprints. Far away = "not ours";
3. as the **group router** (`open_set.py:choose_group`): near or far group, by vote of the 5 nearest.

```python
import numpy as np

train = np.array([[0, 0], [0, 1], [1, 0], [10, 10], [10, 11]], dtype=float)
labels = np.array(["cup", "cup", "cup", "van", "van"])
query = np.array([9.0, 9.5])

dist = np.linalg.norm(train - query, axis=1)    # distance to every training point, shape (5,)
nearest = np.argsort(dist)[:3]                  # indices of the 3 closest
print(labels[nearest])                          # ['van' 'van' 'cup']  -> vote: van
print(dist[nearest].mean().round(2))            # the "how far from training" score a gate would use
```

kNN has no training step at all, which makes it a fair test: if kNN on frozen fingerprints already does well, the
fingerprints themselves carry most of the information. In this project kNN got 26/30 real scans vs the trained
head's 27/30 (`presentation/README.md`).

---

## 7 · What a transformer token is

**Why it matters.** PointLLM is two transformers chained together, and our fingerprint is literally an average of
tokens. Knowing what a token is makes "(513, 384)" make sense.

A **transformer** takes a list of vectors ("tokens") and, layer by layer, lets every token look at every other
token ("attention") and update itself. Out comes a list of the same length, each vector now describing its piece
*in the context of the whole*.

- For text (Vicuna), a token is a piece of a word, e.g. `"rick"`, `"shaw"`.
- For Point-BERT, a token is a **patch**: a small group of neighbouring points around a centre picked by farthest
  point sampling. Point-BERT turns 8,192 points into **512 patch tokens + 1 extra summary token = 513 tokens**,
  each described by **384 numbers**. Shape `(513, 384)`. (How each patch becomes a vector is in
  `04_pointllm_inside.md`; those internals come from the Point-BERT paper and are not visible in our code.)

Shapes in this project:

```
cloud (8192, 6) --Point-BERT--> tokens (513, 384) --mean over tokens--> fingerprint (384,)
                                       \--projector--> point tokens for Vicuna (size: see 04_pointllm_inside.md)
```

Averaging throws away **where** each patch was. It keeps "what kinds of parts does this object have". That is a
deliberate simplification: cheap, one fixed-size vector per object, but it can't tell two objects apart that have
the same parts arranged differently.

---

## 8 · The PyTorch training loop

**Why it matters.** Notebook 06 trains the head with exactly this loop (Part D explains each step in its markdown
cells, generated by `notebooks/make_06_finetune_head.py`). If you can explain these ten lines, you can explain the
training.

The pieces:

| Piece | Job | In notebook 06 |
|---|---|---|
| `Dataset` | "give me example number i" (a fingerprint and its label) | D3 |
| `DataLoader` | groups examples into shuffled batches of 64 | D4 |
| `nn.Module` | the model; its `forward()` says how input becomes logits | D5 `class Head` |
| loss | one number, how wrong the batch was (cross-entropy) | D6 |
| `loss.backward()` | computes, for every weight, which way it should move | D7 |
| `optimizer.step()` | moves the weights a little (AdamW, lr 1e-4) | D7 |
| `optimizer.zero_grad()` | clears the old directions; PyTorch otherwise *adds* them up | D7 |
| `model.train()` / `model.eval()` | dropout on / off | D7 |
| `torch.no_grad()` | don't record steps for backward (saves memory at test time) | D7 |

A complete, runnable miniature (fake data, same structure as the project's head):

```python
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader

torch.manual_seed(0)

# fake "fingerprints": 210 examples, 384 numbers, 7 classes
X = torch.randn(210, 384)
y = torch.arange(210) % 7
X[torch.arange(210), y] += 3.0          # make the classes learnable

class Fingerprints(Dataset):
    def __init__(self, X, y): self.X, self.y = X, y
    def __len__(self): return len(self.y)
    def __getitem__(self, i): return self.X[i], self.y[i]

loader = DataLoader(Fingerprints(X, y), batch_size=64, shuffle=True)

class Head(nn.Module):
    def __init__(self, n_in=384, hidden=256, n_classes=7, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_in, hidden), nn.ReLU(),
                                 nn.Dropout(dropout), nn.Linear(hidden, n_classes))
    def forward(self, x):            # x: (batch, 384)
        return self.net(x)           # logits: (batch, 7)

model = Head()
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

for epoch in range(20):
    model.train()                    # dropout ON
    for xb, yb in loader:
        logits = model(xb)           # forward
        loss = loss_fn(logits, yb)   # how wrong?
        optimizer.zero_grad()        # forget last batch's gradients
        loss.backward()              # compute new gradients
        optimizer.step()             # nudge the weights

model.eval()                         # dropout OFF
with torch.no_grad():
    acc = (model(X).argmax(dim=1) == y).float().mean().item()
print(f"training accuracy {acc:.2f}")    # high, because this data is easy (and it's the training set)
```

Differences from the real notebook 06 (so you can explain them):

- The real head first **standardises** each of the 384 inputs with the training mean and spread (step D2).
- The loss is **class-weighted** (`weight = len(y) / (n_classes * count_per_class)`), so a class with fewer meshes
  counts as much as a big one (D6).
- The real run uses lr **1e-4**, 60 epochs, and keeps the weights from the epoch with the **lowest validation
  loss** (`copy.deepcopy(model.state_dict())`), not the last epoch (D8). It trains 3 times with seeds 0/1/2 and
  averages the three heads' softmax outputs.
- Accuracy above is on the training data, which says little. The project reports accuracy on **real scans the head
  never saw**.

**Logits → probabilities.** `torch.softmax(logits, dim=1)` turns each row of 7 logits into 7 probabilities that sum
to 1. The biggest is the prediction; its value is the "confidence" the web app shows.
