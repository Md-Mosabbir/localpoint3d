"""Writes notebooks/09_known_objects.ipynb. Edit the cells here, then run:  python notebooks/make_09_known_objects.py

Notebook 09 = did fine-tuning make the system worse at objects PointLLM already knew (chairs, tables, cups)?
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
# 09 · Known objects: did fine-tuning make us forget chairs?

**Runs on Kaggle: GPU T4, internet on.** About 1 hour for ~40 scans. Step-by-step run guide: `kaggle/README.md`.

### The question
After notebooks 06/07 our system recognises 27 of 30 real Bangladeshi scans. But a demo visitor might put a **chair**
in front of it. Does the fine-tuned system still recognise the everyday things PointLLM already knew?

### Why "forgetting" needs care here
In machine learning, *catastrophic forgetting* means a network loses old skills when its weights are trained on new data.
**PointLLM itself was never changed**: we froze it and only trained a small head on top (notebook 06). So PointLLM cannot
have forgotten anything. The real risk is different: **the head only knows 7 local classes and always picks one of them.**
Show it a chair and it will say "piri" or "muura". That's a *closed-set* classifier facing an *open-set* world.

So we measure three things on new scans of known objects:

| | what answers | what we expect |
|---|---|---|
| **A** | PointLLM alone (*"What is this?"*) | still names chairs, tables, … (nothing changed inside it) |
| **B** | our head alone | forced to call a chair one of 7 local classes: always wrong |
| **C** | **head + gate** (new): a check *"is this one of our local objects at all?"*; if not, PointLLM answers | as good as A on known objects, and as good as B on our local scans |

C is what the demo should run. If C keeps PointLLM's skill on known objects **and** keeps the head's 27/30 on local scans,
the answer to "did fine-tuning cost us anything?" is **no**.

### Parts
| part | what | where |
|---|---|---|
| A | setup: code, inputs | CPU |
| B | the new scans: list, look, build point clouds | CPU |
| C | fingerprints of the new scans | **GPU** |
| D | head + gate: the fine-tuned side | CPU |
| E | PointLLM alone, in grey and in colour | **GPU** |
| F | the combined system, the verdict, save | CPU |
""")

# =====================================================================================================  settings
md(r"""
## ⚙️ Settings
Everything you're expected to change is in this one cell. The defaults are what we planned to run.
""")

code(r'''
# ---- Inputs (all found automatically under /kaggle/input when left "")
KNOWN_DIR = ""                  # folder with one subfolder per class: known/chair/Chair_01_cleaned.ply, ...
HEADS_FILE = ""                 # notebook 07's heads.pt. Not found -> retrain the heads on CPU (~1 min, same recipe)
FINGERPRINTS_DIR = ""           # notebook 06's fingerprints.npz + cloud_info.csv (dataset localpoint3d-fingerprints-run1)

# ---- Point clouds (same as notebook 06)
VIEWS = 10                      # clouds per scan; the head's answer is averaged over them
GROUPS = ["near", "far"]

# ---- PointLLM alone
PROMPT = "What is this?"
COLOURS = ["grey", "original"]  # ask in both: PointLLM was trained WITH colour, the head WITHOUT. Asking both keeps
                                # "grey hurts PointLLM" apart from "fine-tuning hurts". (Files without colour stay grey.)
ASK_SEEDS = [0, 1, 2]           # PointLLM is random even when greedy (the encoder's grouping); 3 seeds per question
ROUTER_COLOUR = "original"      # which PointLLM answer the combined system (C) uses

# ---- The gate ("is this one of our local objects?")
GATE_K = 5                      # distance = average over the 5 most similar training clouds
GATE_KEEP = 0.95                # line drawn so 95 % of our own synthetic validation clouds count as "ours"

# ---- Code and output
REPO_URL = "https://github.com/Md-Mosabbir/localpoint3d.git"
REPO_BRANCH = "main"            # the branch with src/open_set.py (use the pull request's branch until it is merged)
RUN_NAME = "known_objects"
RESULTS_DIR = "/kaggle/working/results"
''')

# =====================================================================================================  part A
md(r"""
---
# Part A · Setup

### A1 · Get our code and libraries
The repo goes to `/tmp/work`, not `/kaggle/working` (everything there is saved as output). Running this cell twice is
safe: it just fetches the branch again.
""")

code(r'''
import os
import sys

WORK = "/tmp/work"
REPO_DIR = f"{WORK}/localpoint3d"
os.makedirs(WORK, exist_ok=True)
if os.path.isdir(REPO_DIR):
    !git -C {REPO_DIR} fetch --depth 1 origin {REPO_BRANCH}
    !git -C {REPO_DIR} checkout FETCH_HEAD
else:
    !git clone --depth 1 --branch {REPO_BRANCH} {REPO_URL} {REPO_DIR}
sys.path.insert(0, f"{REPO_DIR}/src")
!pip install trimesh plyfile
''')

md(r"""
### A2 · Find the inputs
We search `/kaggle/input` for the files instead of guessing paths. If something is missing, the error says what to attach
(**Add Input** in the right-hand panel).

> 🧠 `heads.pt` is the *fine-tuned model*: notebook 07 saved it in its Kaggle output. Attach it with
> **Add Input → Notebooks → localpoint3d finetune checks**. If it isn't there, we retrain the heads from the saved
> fingerprints in about a minute on CPU, with the exact same settings. No GPU rerun of the fine-tuning is needed.
""")

code(r'''
import glob
import json
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display

import finetune_data as fd
import open_set as osr


def find_file(pattern, required=True, hint=""):
    hits = sorted(glob.glob(f"/kaggle/input/**/{pattern}", recursive=True))
    if not hits and required:
        raise FileNotFoundError(f"{pattern} not found under /kaggle/input. {hint}")
    return hits[-1] if hits else ""   # several runs attached -> the last one in name order (newest date)


KNOWN_DIR = KNOWN_DIR or osr.find_folder("known")
assert KNOWN_DIR, "No folder called 'known' under /kaggle/input: attach the scans dataset (kaggle/README.md, step 3)"
FINGERPRINTS_DIR = FINGERPRINTS_DIR or os.path.dirname(
    find_file("fingerprints.npz", hint="Add Input -> Your Datasets -> localpoint3d-fingerprints-run1"))
HEADS_FILE = HEADS_FILE or find_file("heads.pt", required=False)

RUN_DIR = f"{RESULTS_DIR}/{RUN_NAME}_{datetime.now():%Y-%m-%d_%H%M}"
FIG_DIR = f"{RUN_DIR}/figures"
os.makedirs(FIG_DIR, exist_ok=True)
print("known scans :", KNOWN_DIR)
print("fingerprints:", FINGERPRINTS_DIR)
print("heads.pt    :", HEADS_FILE or "not attached -> will retrain on CPU")
print("results     :", RUN_DIR)
''')

# =====================================================================================================  part B
md(r"""
---
# Part B · The new scans

### B1 · What did we scan?
The folder name is the class (`known/chair/...`). `data/known_objects.csv` lists, for each class, the words that count
as a correct PointLLM answer (`chair|armchair|seat`). A class missing from that file is only accepted by its own name.
""")

code(r'''
names = pd.read_csv(f"{REPO_DIR}/data/known_objects.csv").set_index("cls")
scans = osr.list_scans(KNOWN_DIR)
assert len(scans), f"no .ply/.obj/.glb files under {KNOWN_DIR}"
assert scans.scan.is_unique, "two files share a name: rename one (names must be unique, e.g. Chair_01_cleaned, Chair_02_cleaned)"
scans["accept"] = [osr.word_list(names.accept.get(c)) or [c.replace("_", " ")] for c in scans.cls]
print(f"{len(scans)} scans of {scans.cls.nunique()} classes")
display(scans.groupby("cls").agg(scans=("scan", "count"), files=("scan", lambda s: ", ".join(s))))
unknown_classes = sorted(set(scans.cls) - set(names.index))
if unknown_classes:
    print("⚠️ not in data/known_objects.csv (only their own name counts as correct):", unknown_classes)
''')

md(r"""
### B2 · Look before you run
One cloud per class, seen from the front (x across, y up). **Every object should stand upright.** If one lies on its
side, its file has a different "up" than we assumed (PLY = Z-up, OBJ = Y-up, from journal 02): re-export it as PLY
from Blender like the others.
""")

code(r'''
def front_view(ax, cloud, title):
    ax.scatter(cloud[:, 0], cloud[:, 1], s=0.2, c=cloud[:, 3:6].clip(0, 1))
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=8)


first = scans.groupby("cls").head(1)
cols = min(6, len(first))
fig, axes = plt.subplots(int(np.ceil(len(first) / cols)), cols, figsize=(2.4 * cols, 2.6 * np.ceil(len(first) / cols)),
                         squeeze=False)
for ax in axes.flat:
    ax.axis("off")
for ax, r in zip(axes.flat, first.itertuples()):
    cloud = fd.make_views(r.path, 1, 0, z_up=r.up == "z", augment=False, colour="original")[0]
    front_view(ax, cloud, f"{r.cls}\n{r.scan}")
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/input_check.png", dpi=130)
plt.show()
''')

md(r"""
### B3 · Build the point clouds
Exactly like the test scans in notebook 06: 8,192 surface points, turned upright, a random spin and small tilt per view,
unit sphere, **grey** (the head was trained on shape only).

> 🧠 `enumerate(..., start=...)` gives every scan its own seed, so the views differ between scans but are the same
> every time we run.
""")

code(r'''
import time

start = time.time()
clouds, rows = [], []
for i, r in enumerate(scans.itertuples()):
    views = fd.make_views(r.path, VIEWS, seed=1000 + i, z_up=r.up == "z", augment=True, colour="grey")
    clouds.append(views)
    rows += [{"scan": r.scan, "cls": r.cls, "view": v} for v in range(len(views))]
clouds = np.concatenate(clouds)
cloud_info = pd.DataFrame(rows)
CLOUDS_FILE = f"{WORK}/known_clouds.npz"
np.savez(CLOUDS_FILE, clouds=clouds)
print(f"{len(clouds)} clouds in {time.time() - start:.0f} s")
''')

# =====================================================================================================  part C
md(r"""
---
# Part C · Fingerprints of the new scans (GPU)

PointLLM's frozen encoder turns every cloud into 384 numbers, exactly as in notebook 06. PointLLM needs its own
Python 3.10 environment; installing takes a few minutes and the model download (~14 GB) a few more.

`"torch==2.0.1"` is repeated in every install on purpose: without it the second command quietly swaps in the newest torch.
""")

code(r'''
import subprocess

POINTLLM_DIR = f"{WORK}/PointLLM"
VENV = f"{WORK}/venv"
PY = f"{VENV}/bin/python"
if not os.path.isdir(POINTLLM_DIR):
    !git clone --depth 1 https://github.com/InternRobotics/PointLLM.git {POINTLLM_DIR}
!pip install uv
if not os.path.isdir(VENV):
    !uv venv --python 3.10 {VENV}
!cd {POINTLLM_DIR} && uv pip install --python {PY} "torch==2.0.1" "numpy<2"
!cd {POINTLLM_DIR} && uv pip install --python {PY} -e . "torch==2.0.1" "numpy<2"
!cd {POINTLLM_DIR} && uv pip install --python {PY} accelerate plyfile trimesh "torch==2.0.1" "numpy<2"
check = subprocess.run([PY, "-c", "import torch; print(torch.__version__, torch.cuda.is_available())"],
                       capture_output=True, text=True)
print(check.stdout, check.stderr[-1500:])
assert check.stdout.startswith("2.0.1") and "True" in check.stdout, "wrong torch or no GPU (Settings -> Accelerator -> GPU T4)"
''')

md(r"""
Run the encoder on every cloud. The log streams below while it works. When it's done, the GPU is free again for Part E.
""")

code(r'''
FP_FILE = f"{RUN_DIR}/known_fingerprints.npz"
env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}   # keep Kaggle's own packages out of the venv
env["POINTLLM_DIR"] = POINTLLM_DIR
proc = subprocess.Popen([PY, "-u", f"{REPO_DIR}/src/embed_clouds.py", CLOUDS_FILE, FP_FILE], cwd=POINTLLM_DIR, env=env,
                        text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
for line in proc.stdout:
    print(line, end="")
if proc.wait() != 0:
    raise RuntimeError("embed_clouds.py failed, read the log above")
known_x = np.load(FP_FILE)["vectors"]
cloud_info.to_csv(f"{RUN_DIR}/known_cloud_info.csv", index=False)
print("fingerprints:", known_x.shape)
''')

# =====================================================================================================  part D
md(r"""
---
# Part D · The fine-tuned side: head and gate (CPU)

### D1 · Load the fine-tuned heads (or rebuild them)
Notebook 06's saved fingerprints hold the synthetic training clouds **and** the 30 real local test scans, so we can
re-check the old result here without touching those scan files again.
""")

code(r'''
train_x = np.load(f"{FINGERPRINTS_DIR}/fingerprints.npz")["vectors"]
train_info = pd.read_csv(f"{FINGERPRINTS_DIR}/cloud_info.csv")
train_info = train_info[train_info.group.isin(GROUPS) & (train_info.cls != "matir_jug")]

if HEADS_FILE:
    heads = osr.load_heads(HEADS_FILE)
    print("loaded", HEADS_FILE)
else:
    heads = osr.train_heads(train_x, train_info, GROUPS)
    print("retrained the heads on CPU (no heads.pt attached)")
for g in GROUPS:
    print(f"{g}: {len(heads[g]['seeds'])} seeds, classes {heads[g]['classes']}")
''')

md(r"""
### D2 · Build the gate
For every fingerprint we measure how far it is from its 5 most similar **synthetic training** clouds (cosine distance
after standardising, the kNN method of Sun et al., 2022). We draw the line so 95 % of our own synthetic *validation*
clouds fall inside. Further away = *"not one of our local objects"*.

The gate also picks **which head** to use (near or far), by asking the nearest training clouds. In notebook 07 we told the
head the group; in the real world nobody tells us, so this is a fairer test.

> 🧠 Why not just use the head's own confidence? A softmax always adds up to 100 %, so the head can be *very* sure about
> a chair being a piri. Its confidence ("maximum softmax probability", MSP) is the classic baseline; we compare both.
""")

code(r'''
tr = train_info[train_info.split == "train"]
va = train_info[train_info.split == "val"]
gate = osr.fit_gate(train_x[tr.index], train_x[va.index], k=GATE_K, keep=GATE_KEEP)
print(f"gate line: distance {gate['threshold']:.4f} (keeps {GATE_KEEP:.0%} of synthetic validation clouds)")

local = train_info[train_info.split == "test"]
local_x = train_x[local.index]
local_scans = local.path.map(os.path.basename).to_numpy()
local_table = osr.judge_scans(local_x, local_scans, heads, gate, tr.group.values)
truth = local.assign(scan=local_scans).groupby("scan").agg(true=("cls", "first"), group=("group", "first"))
local_table = local_table.merge(truth, left_on="scan", right_index=True)
local_table["head_right"] = local_table.head_pick == local_table.true
print(f"head on the {len(local_table)} real local scans (group chosen by the gate): "
      f"{local_table.head_right.sum()}/{len(local_table)} right  (notebook 07, group given: 27/30)")
print(f"gate keeps {(local_table.gate_says == 'ours').sum()}/{len(local_table)} of them as 'ours'")
''')

md(r"""
### D3 · The head alone on known objects (measurement B)
The head *must* pick one of its 7 classes, so every answer is wrong. What matters is **how sure** it is while being wrong.
""")

code(r'''
known_table = osr.judge_scans(known_x, cloud_info.scan.to_numpy(), heads, gate, tr.group.values)
known_table = known_table.merge(scans[["scan", "cls", "accept"]], on="scan")
print(f"head alone on known objects: 0/{len(known_table)} right by construction (it only knows local classes)")
print(f"... and it is ≥50 % sure of its wrong answer on {(known_table.head_conf >= 0.5).sum()}/{len(known_table)} scans")
display(known_table[["cls", "scan", "head_top3", "gate_distance", "gate_says"]])
''')

md(r"""
### D4 · Does the gate tell known objects from our local ones?
**AUROC** = the chance that a random known object scores as "more foreign" than a random local scan. 1.0 = perfect
separation, 0.5 = a coin flip. We compare the gate's distance with the head's confidence (MSP).
""")

code(r'''
auroc_gate = osr.auroc(known_table.gate_distance, local_table.gate_distance)
auroc_msp = osr.auroc(-known_table.head_conf, -local_table.head_conf)   # low confidence = foreign
print(f"AUROC gate distance : {auroc_gate:.2f}")
print(f"AUROC head confidence (MSP): {auroc_msp:.2f}")
print(f"known objects sent to PointLLM: {(known_table.gate_says == 'not ours').sum()}/{len(known_table)}")

fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
bins = np.linspace(min(local_table.gate_distance.min(), known_table.gate_distance.min()),
                   max(local_table.gate_distance.max(), known_table.gate_distance.max()), 30)
axes[0].hist(local_table.gate_distance, bins, alpha=0.7, label="our local scans")
axes[0].hist(known_table.gate_distance, bins, alpha=0.7, label="known objects (chair, …)")
axes[0].axvline(gate["threshold"], color="k", ls="--", label="gate line")
axes[0].set(xlabel="distance to nearest training clouds", ylabel="scans", title=f"Gate (AUROC {auroc_gate:.2f})")
axes[0].legend(fontsize=8)
bins = np.linspace(0, 1, 21)
axes[1].hist(local_table.head_conf, bins, alpha=0.7, label="our local scans")
axes[1].hist(known_table.head_conf, bins, alpha=0.7, label="known objects")
axes[1].set(xlabel="head's confidence in its pick", title=f"Head confidence (AUROC {auroc_msp:.2f})")
axes[1].legend(fontsize=8)
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/gate_vs_confidence.png", dpi=150)
plt.show()
''')

# =====================================================================================================  part E
md(r"""
---
# Part E · PointLLM alone (measurement A, GPU)

Start PointLLM as a background program (as in notebook 08) and ask *"What is this?"* about every scan, in grey and in
colour, with 3 seeds. An answer counts as right if it contains one of the class's accepted words. Read a few answers
yourself too: the word check is strict ("a seat" for a sofa only counts if `seat` is listed).
""")

code(r'''
worker = subprocess.Popen([PY, "-u", f"{REPO_DIR}/src/pointllm_worker.py"], cwd=POINTLLM_DIR, env=env, text=True,
                          bufsize=1, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
for line in worker.stdout:
    if "@@READY@@" in line:
        print("✅ PointLLM ready")
        break
    if line.strip():
        print("  ", line.rstrip()[:200])


def ask(path, up, colour, seed):
    request = {"path": path, "prompt": PROMPT, "rotation": "-90 deg about X" if up == "z" else "None",
               "colour": colour, "floor": "kept", "specks": "kept", "seed": seed}
    worker.stdin.write(json.dumps(request) + "\n")
    worker.stdin.flush()
    for line in worker.stdout:
        if line.startswith("@@RESULT@@"):
            res = json.loads(line[len("@@RESULT@@"):])
            if "error" in res:
                raise RuntimeError(res["error"])
            return res
    raise RuntimeError("worker died")
''')

code(r'''
answers, start = [], time.time()
for i, r in enumerate(scans.itertuples(), 1):
    for colour in COLOURS:
        for seed in ASK_SEEDS:
            res = ask(r.path, r.up, colour, seed)
            answers.append({"cls": r.cls, "scan": r.scan, "colour": colour, "seed": seed, "answer": res["answer"],
                            "file_has_colour": res["has_color"], "right": osr.mentions(res["answer"], r.accept)})
    print(f"[{i}/{len(scans)}, {time.time() - start:.0f} s] {r.scan}: {answers[-1]['answer'][:90]!r}")
answers = pd.DataFrame(answers)
answers.to_csv(f"{RUN_DIR}/pointllm_answers.csv", index=False)
''')

md(r"""
### E2 · PointLLM per class, grey vs colour
Share of right answers (all scans × seeds of a class). If colour helps a lot, the grey number is the fairer comparison
with the head, and the colour number is what PointLLM can really do.
""")

code(r'''
per_class = answers.pivot_table(index="cls", columns="colour", values="right", aggfunc="mean").round(2)
per_class["scans"] = answers.groupby("cls").scan.nunique()
display(per_class)
overall = answers.groupby("colour").right.mean()
print("PointLLM alone, share of right answers:", {c: f"{v:.0%}" for c, v in overall.items()})
''')

# =====================================================================================================  part F
md(r"""
---
# Part F · The combined system (measurement C) and the verdict

Per scan: if the gate says *"ours"*, the head answers; otherwise PointLLM answers (in `ROUTER_COLOUR`).
- On **known objects**, C is right when PointLLM is right *and* the gate let it through to PointLLM.
- On **our local scans**, C is right when the gate keeps the scan *and* the head is right. (A local scan sent to PointLLM
  counts as wrong: PointLLM got 0/22 local objects in notebooks 03/04.)
""")

code(r'''
pointllm_right = (answers[answers.colour == ROUTER_COLOUR].groupby("scan").right.mean() >= 0.5)
known_table["pointllm_right"] = known_table.scan.map(pointllm_right)
known_table["system_right"] = (known_table.gate_says == "not ours") & known_table.pointllm_right
local_table["system_right"] = (local_table.gate_says == "ours") & local_table.head_right

result = pd.DataFrame({
    "A · PointLLM alone": [f"{known_table.pointllm_right.sum()}/{len(known_table)}", "not asked here (0/22 in notebooks 03/04)"],
    "B · head alone": [f"0/{len(known_table)}", f"{local_table.head_right.sum()}/{len(local_table)}"],
    "C · head + gate + PointLLM": [f"{known_table.system_right.sum()}/{len(known_table)}",
                                   f"{local_table.system_right.sum()}/{len(local_table)}"],
}, index=["known objects (new scans)", "our local scans (notebook 06 test)"])
display(result)
''')

md(r"""
### F2 · Chart for the report
""")

code(r'''
labels = ["A · PointLLM alone", "B · head alone", "C · head + gate"]
known_scores = [known_table.pointllm_right.mean(), 0, known_table.system_right.mean()]
local_scores = [0, local_table.head_right.mean(), local_table.system_right.mean()]   # A on local: 0/22 in notebooks 03/04
x = np.arange(len(labels))
fig, ax = plt.subplots(figsize=(7, 3.6))
ax.bar(x - 0.2, known_scores, 0.4, label=f"known objects ({len(known_table)} scans)")
ax.bar(x + 0.2, local_scores, 0.4, label=f"our local objects ({len(local_table)} scans)")
ax.set_xticks(x, labels)
ax.set_ylim(0, 1.05)
ax.set_ylabel("share recognised")
ax.set_title("Does the fine-tuned system still know everyday objects?")
ax.legend(fontsize=8)
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/known_vs_local.png", dpi=150)
plt.show()
''')

md(r"""
### F3 · Save
Everything goes to `RUN_DIR` (saved as the Kaggle run's output). Download it and copy the folder to
`results/known_objects/` in the repo.
""")

code(r'''
known_table.drop(columns=["accept"]).to_csv(f"{RUN_DIR}/known_per_scan.csv", index=False)
local_table.to_csv(f"{RUN_DIR}/local_per_scan.csv", index=False)
per_class.to_csv(f"{RUN_DIR}/pointllm_per_class.csv")
result.to_csv(f"{RUN_DIR}/summary_table.csv")
summary = {
    "known_scans": len(known_table), "known_classes": int(scans.cls.nunique()), "local_scans": len(local_table),
    "heads": HEADS_FILE or "retrained", "gate": {"k": GATE_K, "keep": GATE_KEEP, "threshold": gate["threshold"]},
    "auroc_gate": auroc_gate, "auroc_head_confidence": auroc_msp,
    "pointllm_right_share": overall.to_dict(), "router_colour": ROUTER_COLOUR,
    "known_right": {"pointllm": int(known_table.pointllm_right.sum()), "head": 0,
                    "system": int(known_table.system_right.sum())},
    "local_right": {"head": int(local_table.head_right.sum()), "system": int(local_table.system_right.sum())},
}
with open(f"{RUN_DIR}/summary.json", "w") as f:
    json.dump(summary, f, indent=2, default=float)
worker.stdin.close()
print(json.dumps(summary, indent=2, default=float))
print("Saved in", RUN_DIR)
''')


def to_cell(kind, text, number):
    lines = text.split("\n")
    source = [line + "\n" for line in lines[:-1]] + [lines[-1]]
    cell = {"cell_type": kind, "id": f"cell-{number:02d}", "metadata": {}, "source": source}
    if kind == "code":
        cell.update({"execution_count": None, "outputs": []})
    return cell


notebook = {"cells": [to_cell(k, t, i) for i, (k, t) in enumerate(CELLS)],
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                         "language_info": {"name": "python"}, "accelerator": "GPU"},
            "nbformat": 4, "nbformat_minor": 5}
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "09_known_objects.ipynb")
with open(out, "w") as f:
    json.dump(notebook, f, indent=1, ensure_ascii=False)
print(f"wrote {out} ({len(CELLS)} cells)")
