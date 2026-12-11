"""Open-set helpers for notebooks 09 (known objects) and 10 (unseen objects).

The question both notebooks ask: our fine-tuned head always picks one of its 7 local classes. What happens when
the object is something else: a chair it should leave to PointLLM, or a boti nobody taught it?

Pieces (numpy for everything except the head, which needs torch):
- list_scans         : find scan files in folders named after their class (known/chair/Chair_01_cleaned.ply)
- load_heads / train_heads / head_probs : notebook 07's heads, loaded from heads.pt or retrained in seconds on CPU
- choose_group       : near or far head? Ask the nearest training fingerprints
- fit_gate / gate_distance : "is this one of our local objects at all?" (kNN distance, Sun et al. 2022)
- auroc              : how well a score separates two groups (1 = perfectly, 0.5 = coin flip)
- mentions           : does PointLLM's answer contain one of the accepted words?
- occlusion_clouds   : the cloud with one region cut out at a time, for the saliency map
"""
import copy
import glob
import os
import re

import numpy as np
import pandas as pd

SCAN_EXTENSIONS = (".ply", ".obj", ".glb")


# ---------------------------------------------------------------- scans on disk

def list_scans(root):
    """One row per scan file under root/<class>/. The folder name is the class.

    up = which axis points up in the file: "z" for PLY (Scaniverse and our Blender exports), "y" for OBJ/GLB.
    """
    rows = []
    for path in sorted(glob.glob(os.path.join(root, "**", "*"), recursive=True)):
        if not path.lower().endswith(SCAN_EXTENSIONS):
            continue
        cls = os.path.basename(os.path.dirname(path)).lower().replace(" ", "_").replace("-", "_")
        ext = os.path.splitext(path)[1].lower()
        rows.append({"cls": cls, "scan": os.path.basename(path), "path": path, "up": "z" if ext == ".ply" else "y"})
    return pd.DataFrame(rows, columns=["cls", "scan", "path", "up"])


def find_folder(name, base="/kaggle/input"):
    """The first folder called `name` anywhere under base, or "" if there is none."""
    hits = [p for p in glob.glob(os.path.join(base, "**", name), recursive=True) if os.path.isdir(p)]
    return sorted(hits, key=len)[0] if hits else ""


# ---------------------------------------------------------------- the head (same as notebook 07)

def _head_class():
    from torch import nn

    class Head(nn.Module):
        def __init__(self, n_in, n_classes, hidden=256, dropout=0.3):
            super().__init__()
            self.layers = nn.Sequential(nn.Linear(n_in, hidden), nn.ReLU(), nn.Dropout(dropout),
                                        nn.Linear(hidden, n_classes))

        def forward(self, x):
            return self.layers(x)

    return Head


def load_heads(path):
    """heads.pt from notebook 07 -> {group: {"classes": [...], "seeds": [{"model", "mean", "std"}, ...]}}.

    weights_only=False because the file also holds numpy arrays (the standardisation numbers). Only load files
    we made ourselves this way: an untrusted .pt file can run code.
    """
    import torch

    saved = torch.load(path, map_location="cpu", weights_only=False)
    Head = _head_class()
    hidden, dropout = saved["settings"]["HIDDEN"], saved["settings"].get("DROPOUT", 0.3)
    out = {}
    for group, classes in saved["classes"].items():
        seeds = []
        for name, h in sorted(saved["heads"].items()):
            if not name.startswith(f"{group}_seed"):
                continue
            model = Head(len(h["mean"]), len(classes), hidden, dropout)
            model.load_state_dict(h["weights"])
            model.eval()
            seeds.append({"model": model, "mean": np.asarray(h["mean"]), "std": np.asarray(h["std"])})
        out[group] = {"classes": list(classes), "seeds": seeds}
    return out


def train_heads(vectors, info, groups, seeds=(0, 1, 2), epochs=60, batch_size=64, lr=1e-4, hidden=256,
                dropout=0.3, weight_decay=1e-4):
    """Retrain notebook 07's heads from saved fingerprints (a few seconds per head on CPU).

    Same recipe: standardise with training statistics, class-weighted cross-entropy, AdamW,
    keep the epoch with the lowest validation loss. Returns the same structure as load_heads.
    """
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset

    Head = _head_class()
    out = {}
    for group in groups:
        rows = info[info.group == group]
        classes = sorted(rows[rows.split == "train"].cls.unique())
        tr, va = rows[rows.split == "train"], rows[rows.split == "val"]
        x_tr, x_va = vectors[tr.index], vectors[va.index]
        y_tr = np.array([classes.index(c) for c in tr.cls])
        y_va = np.array([classes.index(c) for c in va.cls])
        trained = []
        for seed in seeds:
            torch.manual_seed(seed)
            mean, std = x_tr.mean(axis=0), x_tr.std(axis=0) + 1e-6
            t = lambda a: torch.tensor((a - mean) / std, dtype=torch.float32)
            counts = np.bincount(y_tr, minlength=len(classes))
            loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(len(y_tr) / (len(classes) * counts), dtype=torch.float32))
            model = Head(x_tr.shape[1], len(classes), hidden, dropout)
            opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
            loader = DataLoader(TensorDataset(t(x_tr), torch.tensor(y_tr)), batch_size=batch_size, shuffle=True)
            x_va_t, y_va_t = t(x_va), torch.tensor(y_va)

            def val_loss():
                model.eval()
                with torch.no_grad():
                    return loss_fn(model(x_va_t), y_va_t).item()

            best = (val_loss(), copy.deepcopy(model.state_dict()))
            for _ in range(epochs):
                model.train()
                for xb, yb in loader:
                    loss = loss_fn(model(xb), yb)
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                v = val_loss()
                if v < best[0]:
                    best = (v, copy.deepcopy(model.state_dict()))
            model.load_state_dict(best[1])
            model.eval()
            trained.append({"model": model, "mean": mean, "std": std})
        out[group] = {"classes": classes, "seeds": trained}
    return out


def head_probs(head, x):
    """Class probabilities for fingerprints x (n, 384), averaged over the head's seeds."""
    import torch

    probs = []
    for h in head["seeds"]:
        with torch.no_grad():
            z = torch.tensor((x - h["mean"]) / h["std"], dtype=torch.float32)
            probs.append(torch.softmax(h["model"](z), dim=1).numpy())
    return np.mean(probs, axis=0)


# ---------------------------------------------------------------- distances in fingerprint space

def unit(x, mean, std):
    """Standardise each number (training mean/std), then scale every fingerprint to length 1."""
    z = (x - mean) / std
    return z / np.linalg.norm(z, axis=1, keepdims=True)


def fit_gate(train_x, val_x, k=5, keep=0.95):
    """The 'is it one of ours?' gate.

    A fingerprint's distance = average cosine distance to its k nearest training fingerprints.
    The line is set so that `keep` (95 %) of our own synthetic *validation* clouds fall below it.
    Further than the line = "not one of our local objects" -> leave it to PointLLM.
    """
    mean, std = train_x.mean(axis=0), train_x.std(axis=0) + 1e-6
    gate = {"mean": mean, "std": std, "ref": unit(train_x, mean, std), "k": k, "keep": keep}
    gate["threshold"] = float(np.quantile(gate_distance(gate, val_x), keep))
    return gate


def gate_distance(gate, x):
    sims = unit(x, gate["mean"], gate["std"]) @ gate["ref"].T          # cosine similarity to every training cloud
    nearest = -np.sort(-sims, axis=1)[:, :gate["k"]]                   # the k most similar
    return 1 - nearest.mean(axis=1)


def nearest_training(gate, x, info_train, k=5):
    """Indices (into info_train) of the k most similar training clouds for every fingerprint."""
    sims = unit(x, gate["mean"], gate["std"]) @ gate["ref"].T
    return np.argsort(-sims, axis=1)[:, :k]


def choose_group(gate, x, train_groups, k=5):
    """near or far? Majority vote of the k nearest training clouds' groups (we don't know the group of a new scan)."""
    idx = nearest_training(gate, x, None, k)
    groups = np.asarray(train_groups)[idx]
    return np.array([pd.Series(row).mode()[0] for row in groups])


def auroc(positive, negative):
    """Chance that a random 'positive' scores higher than a random 'negative' (ties count half).

    Here positive = should be rejected (unknown / unseen), negative = our local objects.
    1.0 = the score separates them perfectly, 0.5 = no better than a coin.
    """
    pos, neg = np.asarray(positive, float), np.asarray(negative, float)
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    greater = (pos[:, None] > neg[None, :]).mean()
    ties = (pos[:, None] == neg[None, :]).mean()
    return float(greater + ties / 2)


# ---------------------------------------------------------------- reading PointLLM's answers

def word_list(text):
    """'chair|armchair|seat' -> ['chair', 'armchair', 'seat'] (empty cells give [])."""
    if not isinstance(text, str):
        return []
    return [w.strip().lower() for w in text.split("|") if w.strip()]


def mentions(answer, words):
    """True if the answer contains one of the words as a whole word ('chair' matches 'a chair.' and 'chairs')."""
    answer = str(answer).lower()
    return any(re.search(rf"\b{re.escape(w)}(s|es)?\b", answer) for w in words)


# ---------------------------------------------------------------- saliency by cutting out regions

def regions(xyz, n_regions, seed=0):
    """Split a cloud into n_regions compact pieces: spread-out centres, every point joins its nearest centre."""
    rng = np.random.default_rng(seed)
    centres = [rng.integers(len(xyz))]
    dist = np.full(len(xyz), np.inf)
    for _ in range(n_regions - 1):
        dist = np.minimum(dist, np.sum((xyz - xyz[centres[-1]]) ** 2, axis=1))
        centres.append(int(np.argmax(dist)))
    centres = xyz[centres]
    for _ in range(5):  # a few k-means steps: move each centre to the middle of its points, so pieces are even
        labels = ((xyz[:, None, :] - centres[None, :, :]) ** 2).sum(axis=2).argmin(axis=1)
        centres = np.stack([xyz[labels == r].mean(axis=0) if np.any(labels == r) else centres[r]
                            for r in range(n_regions)])
    return ((xyz[:, None, :] - centres[None, :, :]) ** 2).sum(axis=2).argmin(axis=1)


def without_regions(cloud, labels, drop, seed=0):
    """The cloud with the regions in `drop` removed.

    The model expects 8,192 points, so the gap is filled by repeating random remaining points, and the result is
    centred and scaled into the unit sphere again (like every other input).
    """
    rng = np.random.default_rng(seed)
    rest = cloud[~np.isin(labels, list(drop))]
    filled = rest[rng.choice(len(rest), len(cloud), replace=len(rest) < len(cloud))].copy()
    xyz = filled[:, :3] - filled[:, :3].mean(axis=0)
    filled[:, :3] = xyz / np.max(np.linalg.norm(xyz, axis=1))
    return filled.astype(np.float32)


def occlusion_clouds(cloud, n_regions=16, seed=0):
    """One cloud per region with that region removed. Returns (clouds (n_regions, N, 6), labels per point)."""
    labels = regions(cloud[:, :3], n_regions, seed)
    return np.stack([without_regions(cloud, labels, [r], seed) for r in range(n_regions)]), labels


# ---------------------------------------------------------------- one verdict per scan

def judge_scans(x, scans, heads, gate, train_groups):
    """One row per scan: the gate's distance and verdict, which head (near/far), the head's forced pick.

    x      : fingerprints (n_views_total, 384), several views per scan
    scans  : the scan name of every row of x
    Everything is averaged over a scan's views (test-time augmentation, as in notebooks 06/07).
    """
    scans = np.asarray(scans)
    dist = gate_distance(gate, x)
    group = choose_group(gate, x, train_groups, k=gate["k"])
    rows = []
    for scan in pd.unique(scans):
        m = scans == scan
        g = pd.Series(group[m]).mode()[0]
        p = head_probs(heads[g], x[m]).mean(axis=0)
        top = np.argsort(-p)[:3]
        names = heads[g]["classes"]
        rows.append({"scan": scan, "head_group": g, "head_pick": names[top[0]], "head_conf": round(float(p[top[0]]), 3),
                     "head_top3": ", ".join(f"{names[i]} {p[i]:.0%}" for i in top),
                     "gate_distance": round(float(dist[m].mean()), 4)})
    table = pd.DataFrame(rows)
    table["gate_says"] = np.where(table.gate_distance > gate["threshold"], "not ours", "ours")
    return table
