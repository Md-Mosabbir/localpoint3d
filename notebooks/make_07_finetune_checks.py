"""Writes notebooks/07_finetune_checks.ipynb. Edit the cells here, then run:  python notebooks/make_07_finetune_checks.py

Notebook 07 = honesty checks for notebook 06's result. CPU only (Kaggle), re-uses 06's saved fingerprints.
"""
import json
import os

CELLS = []


def md(text):
    CELLS.append(("markdown", text.strip("\n")))


def code(text):
    CELLS.append(("code", text.strip("\n")))


md(r"""
# 07 · Checking the fine-tuning result: baselines, uncertainty, calibration

[![Open in Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/Md-Mosabbir/localpoint3d/blob/main/notebooks/07_finetune_checks.ipynb)

**Runs on Kaggle, CPU only** (no GPU queue). Inputs: datasets `localpoint3d-dataset` and `localpoint3d-fingerprints-run1`
(the fingerprints notebook 06 computed on the GPU).

Notebook 06 found that a small head on frozen PointLLM fingerprints, trained only on synthetic TripoSR models,
recognises **18–19 of 20 real scans**. Before we believe that, we check it:

| check | question it answers |
|---|---|
| **dumb baselines** | Could simple shape numbers (tall/flat/round) do just as well? Then the test is too easy to prove the encoder sees detail. |
| **kNN on fingerprints** | Does the trained head add anything over "find the most similar training cloud"? |
| **majority baseline** | What does a lazy model that always says one class score? |
| **per-object accuracy + confidence ranges** | Repeat takes of one object aren't independent. How sure can we be with so few objects? |
| **per-class metrics** | Which classes are weak (on synthetic validation)? |
| **calibration** | When the model says "80 % sure", is it right 80 % of the time? |

It also **saves the trained heads**, so new scans later only need their fingerprints.
""")

md(r"""
## ⚙️ Settings
Training settings are the same as notebook 06's second run (lr 1e-4), so the fingerprint head here reproduces it.
""")

code(r'''
# ---- Same as notebook 06 (run 2)
GROUPS = ["near", "far"]
EXCLUDE_CLASSES = ["matir_jug"]
COLOUR = "grey"
VIEWS = {"train": 10, "val": 2, "test": 10}
SEEDS = [0, 1, 2]
EPOCHS = 60
BATCH_SIZE = 64
LEARNING_RATE = 1e-4
HIDDEN = 256
DROPOUT = 0.3
WEIGHT_DECAY = 1e-4

# ---- Checks
KNN_K = 5                 # kNN: look at the 5 most similar training clouds
OBJECTS = "scan"          # "scan" = every scan is a different physical object (confirmed by the team, 2026-11-28)
                          # "class" = all scans of a class are one object (the strictest assumption)
OBJECT_OF_SCAN = {}       # optional exceptions: scan name -> object id, e.g. {"Bodna_2": "bodna_1"}

# ---- Output
RUN_NAME = "finetune_checks"
RESULTS_DIR = "/kaggle/working/results"
REPO_URL = "https://github.com/Md-Mosabbir/localpoint3d.git"
''')

md(r"""
---
## 1 · Setup
Clone our code into `/tmp/work` (not saved as output), install `trimesh` + `plyfile`, and find both attached datasets
by searching for their files.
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
sys.path.insert(0, f"{REPO_DIR}/src")
!pip install trimesh plyfile
''')

code(r'''
import copy
import glob
import json
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from IPython.display import display
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

import charts
import finetune_data as fd


def find(pattern):
    hits = glob.glob(f"/kaggle/input/**/{pattern}", recursive=True)
    if not hits:
        raise FileNotFoundError(f"{pattern} not found under /kaggle/input: attach the dataset")
    return os.path.dirname(hits[0])


DATA_DIR = find("manifest.csv")
FP_DIR = find("fingerprints.npz")
RUN_DIR = f"{RESULTS_DIR}/{RUN_NAME}_{datetime.now():%Y-%m-%d_%H%M}"
FIG_DIR = f"{RUN_DIR}/figures"
os.makedirs(FIG_DIR, exist_ok=True)
print("dataset     :", DATA_DIR)
print("fingerprints:", FP_DIR)
print("results     :", RUN_DIR)

STYLE = {"near": {"colour": charts.GROUP_STYLE["near_ood"]["colour"], "label": "near-OOD"},
         "far": {"colour": charts.GROUP_STYLE["far_ood"]["colour"], "label": "far-OOD"}}
''')

md(r"""
---
## 2 · Three kinds of input for the same classifier
1. **fingerprint** (384 numbers): PointLLM's frozen Point-BERT encoder, from notebook 06.
2. **shape_basic** (6 numbers): the dumbest description of a shape:
   - how stretched the cloud is along its 3 main directions (PCA eigenvalue shares: "a stick" vs "a plate" vs "a ball");
   - its height;
   - its widest horizontal reach;
   - its average distance from the centre.
3. **shape_hist** (54 numbers): shape_basic + three histograms, of distance from the centre, horizontal distance and height.
   This is a classic hand-made shape descriptor, a bit like the old "D2 shape distribution" idea.

If **shape_basic** already gets ~19/20 on real scans, our test only needs coarse proportions, and it can't show that
Point-BERT sees more than that.

> 🧠 PCA eigenvalues: the covariance matrix of the points says how spread out they are in each direction; its
> eigenvalues are the spread along the 3 main axes, whichever way the object is turned. Dividing by their sum makes
> them shares that add up to 1.
""")

code(r'''
vectors = np.load(f"{FP_DIR}/fingerprints.npz")["vectors"]
fp_info = pd.read_csv(f"{FP_DIR}/cloud_info.csv")
print("fingerprints:", vectors.shape)

manifest = pd.read_csv(f"{DATA_DIR}/manifest.csv")
use = manifest[manifest.group.isin(GROUPS) & manifest.split.isin(["train", "val", "test"])
               & ~manifest.cls.isin(EXCLUDE_CLASSES)].reset_index(drop=True)
clouds, geo_info = fd.build_clouds(use, DATA_DIR, VIEWS, colour=COLOUR, seed=0, workers=os.cpu_count())
print("clouds for the shape baselines:", clouds.shape)


def shape_stats(cloud, bins=18):
    xyz = cloud[:, :3] - cloud[:, :3].mean(axis=0)
    eig = np.sort(np.linalg.eigvalsh(np.cov(xyz.T)))[::-1]
    eig = eig / eig.sum()
    radial = np.linalg.norm(xyz, axis=1)              # distance from the centre
    horizontal = np.linalg.norm(xyz[:, [0, 2]], axis=1)  # distance from the vertical axis
    height = xyz[:, 1]
    basic = np.array([*eig, np.ptp(height), horizontal.max(), radial.mean()])
    hists = [np.histogram(radial, bins, (0, 1))[0], np.histogram(horizontal, bins, (0, 1))[0],
             np.histogram(height, bins, (-1, 1))[0]]
    return basic, np.concatenate([basic] + [h / len(xyz) for h in hists])


stats = [shape_stats(c) for c in clouds]
FEATURES = {
    "fingerprint": (vectors, fp_info),
    "shape_basic": (np.stack([s[0] for s in stats]).astype(np.float32), geo_info),
    "shape_hist": (np.stack([s[1] for s in stats]).astype(np.float32), geo_info),
}
for name, (x, info) in FEATURES.items():
    print(f"{name:12s}: {x.shape[1]:3d} numbers per cloud, {len(x)} clouds")
''')

md(r"""
---
## 3 · The same head for every input
Exactly notebook 06's head (Linear → ReLU → Dropout → Linear), loss (class-weighted cross-entropy), optimizer (AdamW)
and checkpoint rule (lowest validation loss). Only the input changes, so any difference comes from the input.
""")

code(r'''
class Head(nn.Module):
    def __init__(self, n_in, n_classes):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(n_in, HIDDEN), nn.ReLU(), nn.Dropout(DROPOUT), nn.Linear(HIDDEN, n_classes))

    def forward(self, x):
        return self.layers(x)


def split_arrays(x, info, group):
    rows = info[info.group == group]
    classes = sorted(rows[rows.split == "train"].cls.unique())
    out = {}
    for split in ["train", "val", "test"]:
        part = rows[rows.split == split]
        out[split] = (x[part.index], np.array([classes.index(c) for c in part.cls]), part.reset_index(drop=True))
    return out, classes


def mean_loss(model, x, y, loss_fn):
    model.eval()
    with torch.no_grad():
        return loss_fn(model(x), y).item()


def train_head(data, n_classes, seed):
    torch.manual_seed(seed)
    (x_tr, y_tr, _), (x_va, y_va, _) = data["train"], data["val"]
    mean, std = x_tr.mean(axis=0), x_tr.std(axis=0) + 1e-6          # training statistics only
    t = lambda a: torch.tensor((a - mean) / std, dtype=torch.float32)
    x_tr_t, x_va_t = t(x_tr), t(x_va)
    y_tr_t, y_va_t = torch.tensor(y_tr), torch.tensor(y_va)
    counts = np.bincount(y_tr, minlength=n_classes)
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(len(y_tr) / (n_classes * counts), dtype=torch.float32))
    model = Head(x_tr.shape[1], n_classes)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    loader = DataLoader(TensorDataset(x_tr_t, y_tr_t), batch_size=BATCH_SIZE, shuffle=True)
    best = (mean_loss(model, x_va_t, y_va_t, loss_fn), copy.deepcopy(model.state_dict()), 0)
    for epoch in range(1, EPOCHS + 1):
        model.train()
        for xb, yb in loader:
            loss = loss_fn(model(xb), yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        val_loss = mean_loss(model, x_va_t, y_va_t, loss_fn)
        if val_loss < best[0]:
            best = (val_loss, copy.deepcopy(model.state_dict()), epoch)
    model.load_state_dict(best[1])
    model.eval()
    return {"model": model, "mean": mean, "std": std, "best_epoch": best[2], "best_val_loss": best[0]}


def probabilities(head, x):
    with torch.no_grad():
        z = torch.tensor((x - head["mean"]) / head["std"], dtype=torch.float32)
        return torch.softmax(head["model"](z), dim=1).numpy()
''')

md(r"""
Train every input × group × seed (3 × 2 × 3 = 18 small heads, a few seconds each on CPU). For val and test we keep
the probabilities averaged over the 3 seeds.
""")

code(r'''
heads, probs = {}, {}     # probs[(feature, group, split)] = (probabilities, labels, rows, classes)
for feature, (x, info) in FEATURES.items():
    for group in GROUPS:
        data, classes = split_arrays(x, info, group)
        trained = [train_head(data, len(classes), seed) for seed in SEEDS]
        heads[(feature, group)] = (trained, classes)
        for split in ["val", "test"]:
            p = np.mean([probabilities(h, data[split][0]) for h in trained], axis=0)
            probs[(feature, group, split)] = (p, data[split][1], data[split][2], classes)
        print(f"{feature:12s} {group:4s}: best epochs {[h['best_epoch'] for h in trained]}, "
              f"val loss {np.mean([h['best_val_loss'] for h in trained]):.3f}")
''')

md(r"""
---
## 4 · Two baselines with no training at all
- **kNN on fingerprints:** for each test view, find the 5 training views with the most similar fingerprint
  (cosine similarity after standardising) and let them vote. If kNN is as good as the head, the head adds nothing:
  the encoder alone already puts each class in its own neighbourhood.
- **Majority:** always answer the most common *training* class (what a lazy model learns from imbalance).
  For reference we also show the most common *test* class, which you could only pick by peeking at the exam.
""")

code(r'''
def knn_probs(x_train, y_train, x_query, n_classes, k=KNN_K):
    mean, std = x_train.mean(axis=0), x_train.std(axis=0) + 1e-6
    a = (x_train - mean) / std
    b = (x_query - mean) / std
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    b /= np.linalg.norm(b, axis=1, keepdims=True)
    nearest = np.argsort(-(b @ a.T), axis=1)[:, :k]
    votes = np.zeros((len(x_query), n_classes))
    for i, idx in enumerate(nearest):
        for label in y_train[idx]:
            votes[i, label] += 1 / k
    return votes


x, info = FEATURES["fingerprint"]
for group in GROUPS:
    data, classes = split_arrays(x, info, group)
    for split in ["val", "test"]:
        p = knn_probs(data["train"][0], data["train"][1], data[split][0], len(classes))
        probs[("knn_fingerprint", group, split)] = (p, data[split][1], data[split][2], classes)
        majority = np.bincount(data["train"][1], minlength=len(classes)).argmax()
        p_major = np.zeros_like(p)
        p_major[:, majority] = 1
        probs[("majority_train", group, split)] = (p_major, data[split][1], data[split][2], classes)
''')

md(r"""
---
## 5 · The real test, counted per scan **and** per object
Per scan: average each scan's 10 views, take the top class. Per object: average over **all takes** of one physical
object too (see `OBJECTS`: the team confirmed every scan is a different physical object, so per object = per scan;
`OBJECTS = "class"` shows the strictest case where all scans of a class would be one object).

**95 % confidence range (Wilson interval):** with few test items, "19/20" could come from a model whose true
accuracy is anywhere in a wide range. The Wilson interval gives that range. It is the standard choice for small counts
because it never goes below 0 or above 1.
""")

code(r'''
def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def scan_name(path):
    return os.path.basename(path).replace("_cleaned.ply", "").replace("_cleaned.obj", "")


def real_scores(method, group):
    p, _, rows, classes = probs[(method, group, "test")]
    table = pd.DataFrame(p, columns=classes).assign(scan=rows.path.map(scan_name), true=rows.cls.values)
    table["object"] = [OBJECT_OF_SCAN.get(s, s if OBJECTS == "scan" else t) for s, t in zip(table.scan, table.true)]
    per_scan = table.groupby(["scan", "object", "true"])[classes].mean().reset_index()
    per_scan["predicted"] = per_scan[classes].idxmax(axis=1)
    per_object = table.groupby(["object", "true"])[classes].mean().reset_index()
    per_object["predicted"] = per_object[classes].idxmax(axis=1)
    return per_scan, per_object


rows, scan_tables = [], {}
methods = ["fingerprint", "knn_fingerprint", "shape_hist", "shape_basic", "majority_train"]
for method in methods:
    for group in GROUPS:
        per_scan, per_object = real_scores(method, group)
        scan_tables[(method, group)] = per_scan
        ks, ns = int((per_scan.predicted == per_scan.true).sum()), len(per_scan)
        ko, no = int((per_object.predicted == per_object.true).sum()), len(per_object)
        lo_s, hi_s = wilson(ks, ns)
        lo_o, hi_o = wilson(ko, no)
        rows.append({"method": method, "group": group, "scans": f"{ks}/{ns}",
                     "scans_95%": f"{lo_s:.0%}–{hi_s:.0%}", "objects": f"{ko}/{no}", "objects_95%": f"{lo_o:.0%}–{hi_o:.0%}",
                     "k_scan": ks, "n_scan": ns, "lo": lo_s, "hi": hi_s})
real = pd.DataFrame(rows)
for group in GROUPS:   # the "peeking" reference: always say the most common TEST class
    s = scan_tables[("fingerprint", group)]
    top = s.true.value_counts()
    print(f"{group}: always saying '{top.index[0]}' (most common test class) would get {top.iloc[0]}/{len(s)} scans")
display(real.drop(columns=["k_scan", "n_scan", "lo", "hi"]))
''')

md(r"""
Same numbers as a chart. The bar is the per-scan score, the black line its 95 % range.
""")

code(r'''
fig, ax = plt.subplots(figsize=(10, 4.5))
width = 0.38
names = {"fingerprint": "fingerprint\n+ head", "knn_fingerprint": "fingerprint\n+ kNN (no training)",
         "shape_hist": "shape histograms\n+ head", "shape_basic": "6 shape numbers\n+ head", "majority_train": "always the most\ncommon class"}
for i, group in enumerate(GROUPS):
    part = real[real.group == group].set_index("method").loc[methods]
    xs = np.arange(len(methods)) + (i - 0.5) * width
    acc = part.k_scan / part.n_scan
    ax.bar(xs, acc, width, color=STYLE[group]["colour"], label=STYLE[group]["label"])
    ax.errorbar(xs, acc, yerr=[acc - part.lo, part.hi - acc], fmt="none", ecolor="black", capsize=3, lw=1)
    for xv, (k, n) in zip(xs, zip(part.k_scan, part.n_scan)):
        ax.text(xv, 0.02, f"{k}/{n}", ha="center", fontsize=8, color="white", fontweight="bold")
ax.axhline(1 / 7, color="grey", ls=":", lw=0.8)
ax.set_xticks(np.arange(len(methods)), [names[m] for m in methods], fontsize=8)
ax.set(ylim=(0, 1.05), ylabel="real scans recognised (top-1)", title="Real scans: our model vs simpler baselines (95 % ranges)")
ax.yaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1.0))
ax.legend(fontsize=8)
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/baselines_real.png", dpi=200)
plt.show()
''')

md(r"""
Per-scan answers of the fingerprint head next to the dumb baseline, to see *where* they differ.
""")

code(r'''
side = []
for group in GROUPS:
    a = scan_tables[("fingerprint", group)]
    b = scan_tables[("shape_basic", group)].set_index("scan")
    c = scan_tables[("knn_fingerprint", group)].set_index("scan")
    for r in a.itertuples():
        side.append({"group": group, "scan": r.scan, "true": r.true, "fingerprint+head": r.predicted,
                     "kNN": c.loc[r.scan, "predicted"], "6 shape numbers": b.loc[r.scan, "predicted"]})
side = pd.DataFrame(side)
display(side)
''')

md(r"""
---
## 6 · Per-class metrics (synthetic validation)
- **precision**: when the model says "piri", how often is it really piri?
- **recall**: of all real piris, how many did it find?
- **F1**: one number that balances the two.
- **balanced accuracy**: the average recall over classes, so big classes (tubewell) can't hide small ones.
""")

code(r'''
from sklearn.metrics import balanced_accuracy_score, precision_recall_fscore_support

metric_rows, overall = [], []
for method in ["fingerprint", "knn_fingerprint", "shape_hist", "shape_basic"]:
    for group in GROUPS:
        p, y, _, classes = probs[(method, group, "val")]
        pred = p.argmax(axis=1)
        prec, rec, f1, support = precision_recall_fscore_support(y, pred, labels=range(len(classes)), zero_division=0)
        overall.append({"method": method, "group": group, "val_accuracy": (pred == y).mean(),
                        "balanced_accuracy": balanced_accuracy_score(y, pred), "macro_F1": f1.mean()})
        if method == "fingerprint":
            for c, pr, rc, f, s in zip(classes, prec, rec, f1, support):
                metric_rows.append({"group": group, "class": c, "precision": pr, "recall": rc, "F1": f, "val_views": int(s)})
overall = pd.DataFrame(overall).round(3)
per_class = pd.DataFrame(metric_rows).round(2)
display(overall)
display(per_class)
''')

md(r"""
---
## 7 · Calibration: is "80 % sure" right 80 % of the time?
We sort the validation answers into bins by confidence (the top probability) and compare each bin's average confidence
with how often it was actually right. A perfectly calibrated model lies on the diagonal. Below the diagonal it's
**over-confident**, the pattern the rising validation loss in notebook 06 hinted at.
**ECE** (expected calibration error) = the average gap, weighted by how many answers fall in each bin (0 = perfect).
""")

code(r'''
def calibration(p, y, bins=10):
    confidence, correct = p.max(axis=1), (p.argmax(axis=1) == y)
    edges = np.linspace(0, 1, bins + 1)
    rows, ece = [], 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        inside = (confidence > lo) & (confidence <= hi)
        if inside.any():
            rows.append((confidence[inside].mean(), correct[inside].mean(), inside.sum()))
            ece += inside.mean() * abs(confidence[inside].mean() - correct[inside].mean())
    return np.array(rows), ece


fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
ece_rows = []
for ax, split in zip(axes, ["val", "test"]):
    for group in GROUPS:
        p, y, rows_, classes = probs[("fingerprint", group, split)]
        if split == "test":   # per scan: average the 10 views first
            frame = pd.DataFrame(p).assign(scan=rows_.path.values, y=y)
            g = frame.groupby("scan").mean()
            p, y = g.drop(columns="y").to_numpy(), g.y.astype(int).to_numpy()
        table, ece = calibration(p, y, bins=10 if split == "val" else 5)
        ece_rows.append({"split": split, "group": group, "ECE": round(ece, 3), "answers": len(y)})
        ax.plot(table[:, 0], table[:, 1], "o-", color=STYLE[group]["colour"], label=f"{STYLE[group]['label']} (ECE {ece:.2f})")
    ax.plot([0, 1], [0, 1], color="grey", ls=":", lw=1)
    ax.set(xlim=(0, 1), ylim=(0, 1.05), xlabel="model's confidence", ylabel="actually correct",
           title="synthetic validation (views)" if split == "val" else "real test (scans, few points!)")
    ax.legend(fontsize=8)
plt.suptitle("Calibration of the fingerprint head", fontweight="bold")
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/calibration.png", dpi=200)
plt.show()
display(pd.DataFrame(ece_rows))
''')

md(r"""
---
## 8 · Save
`heads.pt` holds the fingerprint heads (weights + the standardisation numbers + class names). With it, a new real scan
only needs its fingerprint (GPU) and then a single multiplication. No retraining.
""")

code(r'''
torch.save({
    "classes": {g: heads[("fingerprint", g)][1] for g in GROUPS},
    "heads": {f"{g}_seed{s}": {"weights": h["model"].state_dict(), "mean": h["mean"], "std": h["std"]}
              for g in GROUPS for s, h in zip(SEEDS, heads[("fingerprint", g)][0])},
    "settings": {"HIDDEN": HIDDEN, "DROPOUT": DROPOUT, "LEARNING_RATE": LEARNING_RATE, "EPOCHS": EPOCHS},
}, f"{RUN_DIR}/heads.pt")
real.drop(columns=["lo", "hi"]).to_csv(f"{RUN_DIR}/real_baselines.csv", index=False)
side.to_csv(f"{RUN_DIR}/real_per_scan_methods.csv", index=False)
overall.to_csv(f"{RUN_DIR}/val_overall_metrics.csv", index=False)
per_class.to_csv(f"{RUN_DIR}/val_per_class_metrics.csv", index=False)
pd.DataFrame(ece_rows).to_csv(f"{RUN_DIR}/calibration_ece.csv", index=False)
summary = {"real": real.drop(columns=["lo", "hi"]).to_dict(orient="records"),
           "val_overall": overall.to_dict(orient="records"), "ece": ece_rows,
           "objects": OBJECTS, "object_of_scan": OBJECT_OF_SCAN}
with open(f"{RUN_DIR}/summary.json", "w") as f:
    json.dump(summary, f, indent=2, default=str)
print("Saved in", RUN_DIR)
for name in sorted(os.listdir(RUN_DIR)):
    print("  ", name)
''')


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
                 "language_info": {"name": "python"}},
    "nbformat": 4,
    "nbformat_minor": 5,
}
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "07_finetune_checks.ipynb")
with open(out, "w") as f:
    json.dump(notebook, f, indent=1, ensure_ascii=False)
print(f"wrote {out} ({len(CELLS)} cells)")
