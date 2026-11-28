"""Writes notebooks/08_demo_cache.ipynb. Edit the cells here, then run:  python notebooks/make_08_demo_cache.py

Notebook 08 = one Kaggle GPU batch run that precomputes everything the demo app shows.
"""
import json
import os

CELLS = []


def md(text):
    CELLS.append(("markdown", text.strip("\n")))


def code(text):
    CELLS.append(("code", text.strip("\n")))


md(r"""
# 08 · Precompute the demo app's results (PointLLM + our recognition)

**Runs on Kaggle, GPU T4, internet on.** Inputs: `localpoint3d-dataset` (scans) and `localpoint3d-demo-inputs`
(`demo_fact_cards.csv` + our head's saved predictions for every real test scan, from notebook 06).

For every real test scan this saves:
1. **our recognition**: predicted class, confidence and top-3 (from notebook 06's trained head);
2. **PointLLM out of the box**: its answer to *"What is this?"* (the "before");
3. **PointLLM + our recognition**: we put our prediction and a short fact card into the prompt
   (retrieval-augmented prompting), then ask PointLLM to describe the object and say what it's used for.
   PointLLM still looks at the 3D points and writes the answer itself; we only tell it what the object is;
4. **a small point cloud** for the app's 3D viewer.

Everything goes into one file, `demo_cache.json`, which the demo app reads. The app replays these real results
instantly, so there are no GPU delays during the demo.
""")

md("## ⚙️ Settings")
code(r'''
QUESTION_BEFORE = "What is this?"
QUESTIONS_AFTER = {
    "describe": "Describe this 3D object in detail.",
    "use": "What is this object used for, and how would someone use it?",
}
UNSURE_BELOW = 0.5            # below this confidence the prompt says "probably X, possibly Y"
ROTATION = "-90 deg about X"  # our Blender-exported real scans are Z-up; PointLLM gets them Y-up (like training)
COLOUR = "grey"               # most real scans lost their colour; grey = shape only (same as notebooks 04/06)
SEED = 0
VIEWER_POINTS = 3000          # points per cloud in the app's 3D viewer (small = fast page)
SKIP_OBJECTS = ["hari"]       # hari is its own class (a plate) without training data: not in the library
REPO_URL = "https://github.com/Md-Mosabbir/localpoint3d.git"
OUT_DIR = "/kaggle/working/demo"
''')

md("## 1 · Setup: code, libraries, inputs")
code(r'''
import glob
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd

WORK = "/tmp/work"
REPO_DIR = f"{WORK}/localpoint3d"
os.makedirs(WORK, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)
if os.path.isdir(REPO_DIR):
    !git -C {REPO_DIR} pull
else:
    !git clone --depth 1 {REPO_URL} {REPO_DIR}
sys.path.insert(0, f"{REPO_DIR}/src")
!pip install trimesh plyfile


def find(pattern):
    hits = glob.glob(f"/kaggle/input/**/{pattern}", recursive=True)
    if not hits:
        raise FileNotFoundError(f"{pattern} not found under /kaggle/input: attach the dataset")
    return hits[0]


DATA_DIR = os.path.dirname(find("manifest.csv"))
cards = pd.read_csv(find("demo_fact_cards.csv")).set_index("cls")
pred = pd.read_csv(find("predictions.csv"))
manifest = pd.read_csv(f"{DATA_DIR}/manifest.csv")
print(len(pred), "predictions,", len(cards), "fact cards")
''')

md(r"""
## 2 · The library: one row per real test scan
Join each prediction to its file. `top_3` is stored as text like `"bodna 61%, patil 26%, muura 6%"`; we turn it into a
list.
""")
code(r'''
def parse_top3(text):
    out = []
    for part in text.split(", "):
        name, pct = part.rsplit(" ", 1)
        out.append({"cls": name, "p": float(pct.rstrip("%")) / 100})
    return out


real = manifest[manifest.source == "real"].copy()
real["scan"] = real.path.map(os.path.basename)
library = pred.merge(real[["scan", "path"]], on="scan", how="left")
library["object"] = library.scan.str.replace(r"_\d+_[Cc]leaned\.(ply|obj)$", "", regex=True).str.lower()
library = library[~library.object.isin(SKIP_OBJECTS) & library.path.notna()].reset_index(drop=True)
library["top3"] = library.top_3.map(parse_top3)
print(len(library), "scans in the library")
display(library[["group", "scan", "true", "predicted", "confidence"]])
''')

md(r"""
## 3 · Small point clouds for the 3D viewer
Same sampling and turn as the model's input (surface points, Z-up → Y-up), centred in the unit sphere, thinned to
`VIEWER_POINTS`. Colour is kept where the scan has it.
""")
code(r'''
import finetune_data as fd

viewer = {}
for r in library.itertuples():
    cloud = fd.make_views(f"{DATA_DIR}/{r.path}", 1, SEED, z_up=True, augment=False, colour="original")[0]
    keep = np.random.default_rng(SEED).choice(len(cloud), VIEWER_POINTS, replace=False)
    viewer[r.scan] = np.round(cloud[keep], 3).tolist()
print("viewer clouds:", len(viewer))
''')

md(r"""
## 4 · Start PointLLM (its own Python 3.10 environment, as in notebook 06)
`"torch==2.0.1"` is pinned in every install, because otherwise installing PointLLM swaps in the newest torch.
""")
code(r'''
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
assert check.stdout.split() == ["2.0.1", "True"] or check.stdout.startswith("2.0.1"), "wrong torch or no GPU"
''')

code(r'''
env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
env["POINTLLM_DIR"] = POINTLLM_DIR
worker = subprocess.Popen([PY, "-u", f"{REPO_DIR}/src/pointllm_worker.py"], cwd=POINTLLM_DIR, env=env, text=True,
                          bufsize=1, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
for line in worker.stdout:
    if "@@READY@@" in line:
        print("✅ PointLLM ready")
        break
    if line.strip():
        print("  ", line.rstrip()[:200])


def ask(path, prompt):
    request = {"path": path, "prompt": prompt, "rotation": ROTATION, "colour": COLOUR,
               "floor": "kept", "specks": "kept", "seed": SEED}
    worker.stdin.write(json.dumps(request) + "\n")
    worker.stdin.flush()
    for line in worker.stdout:
        if line.startswith("@@RESULT@@"):
            res = json.loads(line[len("@@RESULT@@"):])
            if "error" in res:
                raise RuntimeError(res["error"])
            return res["answer"]
    raise RuntimeError("worker died")
''')

md(r"""
## 5 · Ask PointLLM: before, and with our recognition injected
The injected context is plain English (the Bangla names stay in the app only):
*"Our 3D recognition model says this object is a thela gari. A hand cart: … It is used for: …"*
followed by the question.
""")
code(r'''
def context(r):
    first = r.top3[0]["cls"]
    card = cards.loc[first]
    if r.confidence >= UNSURE_BELOW:
        who = f"a {card['name']}"
    else:
        who = f"probably a {card['name']}, possibly a {cards.loc[r.top3[1]['cls'], 'name']}"
    return (f"Our 3D recognition model says this object is {who}. {card['what_it_is']} "
            f"It is used for: {card['used_for']}\n")


import time
answers, start = {}, time.time()
for i, r in enumerate(library.itertuples(), 1):
    path = f"{DATA_DIR}/{r.path}"
    a = {"before": ask(path, QUESTION_BEFORE)}
    for key, question in QUESTIONS_AFTER.items():
        a[key] = ask(path, context(r) + question)
    a["context"] = context(r)
    answers[r.scan] = a
    print(f"[{i}/{len(library)}, {time.time() - start:.0f} s] {r.scan}: before = {a['before'][:80]!r}")
    print(f"      describe = {a['describe'][:120]!r}")
''')

md("## 6 · Save `demo_cache.json`")
code(r'''
scans = []
for r in library.itertuples():
    scans.append({"id": r.scan.rsplit("_", 1)[0], "file": r.scan, "group": r.group, "true": r.true,
                  "predicted": r.predicted, "confidence": float(r.confidence), "top3": r.top3,
                  "correct": bool(r.correct), "answers": answers[r.scan], "points": viewer[r.scan]})
cache = {"made": time.strftime("%Y-%m-%d %H:%M"), "unsure_below": UNSURE_BELOW,
         "questions": {"before": QUESTION_BEFORE, **QUESTIONS_AFTER},
         "cards": cards.reset_index().to_dict(orient="records"), "scans": scans}
with open(f"{OUT_DIR}/demo_cache.json", "w") as f:
    json.dump(cache, f, ensure_ascii=False)
print(f"saved {OUT_DIR}/demo_cache.json with {len(scans)} scans ({os.path.getsize(f'{OUT_DIR}/demo_cache.json') / 1e6:.1f} MB)")
worker.stdin.close()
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
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "08_demo_cache.ipynb")
with open(out, "w") as f:
    json.dump(notebook, f, indent=1, ensure_ascii=False)
print(f"wrote {out} ({len(CELLS)} cells)")
