"""Writes notebooks/11_embedding_map.ipynb. Edit the cells here, then run:  python notebooks/make_11_embedding_map.py

Notebook 11 = the embedding map (src/embedding_map.py) on Google Colab, CPU only. Same result as running the script
on the laptop; this is for when the fingerprint files are on Google Drive.
"""
import json
import os

CELLS = []


def md(text):
    CELLS.append(("markdown", text.strip("\n")))


def code(text):
    CELLS.append(("code", text.strip("\n")))


md(r"""
# 11 · Embedding map: where do our scans sit in PointLLM's "shape space"?

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Md-Mosabbir/localpoint3d/blob/main/notebooks/11_embedding_map.ipynb)

**Runs on Colab with no GPU (Runtime → change runtime type → CPU is fine).** Takes a few minutes.

Every scan or mesh already has a **fingerprint**: 384 numbers from PointLLM's frozen 3D encoder (made on Kaggle in
notebooks 06, 09 and 10). This notebook draws all fingerprints as dots on one 2D map, so we can *see*:
1. **The real-vs-synthetic gap**: do our real phone scans of a class sit near the TripoSR clouds the head trained on?
2. **Where unseen objects land**: which of our classes does a wooden bench or a hari look like to the encoder?

> 🧠 **UMAP and t-SNE** squeeze 384 numbers down to 2 so we can plot them. Close dots = similar shapes, but the 2D
> picture stretches distances. So **every number in the tables is measured in the full 384 numbers**, never on the map.

Inputs: three Kaggle output folders, copied to Google Drive:
- `localpoint3d-fingerprints-run1` → `fingerprints.npz` + `cloud_info.csv` (synthetic training clouds + real local scans)
- notebook 09's run → `known_fingerprints.npz` + `known_cloud_info.csv` (everyday objects)
- notebook 10's run → `unseen_fingerprints.npz` + `unseen_cloud_info.csv` + `unseen_per_scan.csv` (unseen objects)
""")

md("## ⚙️ Settings")
code(r'''
# The Drive folder that holds the three folders above (anywhere inside it; zips are unpacked automatically)
INPUT_DIR = "/content/drive/MyDrive/CSE299/Result"
UNSEEN_CLASSES = ""        # "" = every unseen class in the file; or e.g. "wooden_benched,hari,boti"
SEED = 0                   # same seed = same map every time
REPO_URL = "https://github.com/Md-Mosabbir/localpoint3d.git"
OUT_DIR = "/content/embedding_map"
''')

md(r"""
## 1 · Connect Google Drive
Colab asks for permission once. After that `/content/drive/MyDrive` is your Drive.
""")
code(r'''
from google.colab import drive
drive.mount("/content/drive")
''')

md(r"""
## 2 · Get our code and the libraries
Clones the repo (or updates it if this cell ran before) and installs UMAP and adjustText (moves labels apart so they don't overlap).
""")
code(r'''
import os
import subprocess

if os.path.isdir("/content/localpoint3d"):
    print(subprocess.run(["git", "-C", "/content/localpoint3d", "pull"], capture_output=True, text=True).stdout)
else:
    subprocess.run(["git", "clone", REPO_URL, "/content/localpoint3d"], check=True)
!pip install umap-learn adjustText
''')

md(r"""
## 3 · Find the three fingerprint files on Drive
Searches `INPUT_DIR` for the files by name, so the exact folder names don't matter.
Zip files are unpacked first (into `/content/unzipped`, not on your Drive).

> 🧠 `glob("**/name", recursive=True)` finds a file in any subfolder.
""")
code(r'''
import glob
import zipfile

for z in glob.glob(f"{INPUT_DIR}/**/*.zip", recursive=True):
    target = "/content/unzipped/" + os.path.basename(z)[:-4]
    if not os.path.isdir(target):
        print("unzipping", z)
        zipfile.ZipFile(z).extractall(target)


def find(name):
    hits = sorted(glob.glob(f"{INPUT_DIR}/**/{name}", recursive=True) + glob.glob(f"/content/unzipped/**/{name}", recursive=True))
    if not hits:
        raise FileNotFoundError(f"no {name} under {INPUT_DIR}: copy the Kaggle output folder there")
    if len(hits) > 1:
        print(f"  {name}: {len(hits)} copies found, using the newest folder name: {hits[-1]}")
    return hits[-1]


FINGERPRINTS = find("fingerprints.npz")
KNOWN = find("known_fingerprints.npz")
UNSEEN = find("unseen_fingerprints.npz")
for label, path in [("fingerprints", FINGERPRINTS), ("known", KNOWN), ("unseen", UNSEEN)]:
    print(f"{label:13s} {path}")
''')

md(r"""
## 4 · Make the map and the tables
Runs `src/embedding_map.py`, the same script as on the laptop. It prints the headline numbers as it goes.
""")
code(r'''
cmd = ["python", "/content/localpoint3d/src/embedding_map.py", "--fingerprints", FINGERPRINTS, "--known", KNOWN,
       "--unseen", UNSEEN, "--seed", str(SEED), "--out", OUT_DIR]
if UNSEEN_CLASSES:
    cmd += ["--unseen-classes", UNSEEN_CLASSES]
result = subprocess.run(cmd, capture_output=True, text=True)
print(result.stdout)
print(result.stderr)
''')

md(r"""
## 5 · Look at the maps
**By group**: synthetic training clouds, real local scans, everyday objects and unseen objects (stars).
**By class**: the same dots coloured by object. Check that no labels sit on top of each other.
""")
code(r'''
from IPython.display import Image, display

for png in sorted(glob.glob(f"{OUT_DIR}/figures/*.png")):
    print(os.path.basename(png))
    display(Image(png, width=900))
''')

md(r"""
## 6 · The numbers
- `class_gap.csv`: per class, how far real scans sit from the synthetic clouds, compared with how far the synthetic clouds sit from each other.
- `unseen_nearest_by_class.csv`: which local class each unseen class is closest to.
- `summary.json`: the headline numbers.
""")
code(r'''
import json
import pandas as pd

display(pd.read_csv(f"{OUT_DIR}/class_gap.csv"))
display(pd.read_csv(f"{OUT_DIR}/unseen_nearest_by_class.csv"))
print(json.dumps(json.load(open(f"{OUT_DIR}/summary.json")), indent=1))
''')

md(r"""
## 7 · Save the results
Copies everything to `MyDrive/CSE299/Result/embedding_map/` and downloads a zip. To put it in git, unzip it into
`results/embedding_map/` in the repo and commit the CSV, JSON and PNG files.
""")
code(r'''
import shutil

shutil.copytree(OUT_DIR, f"{INPUT_DIR}/embedding_map", dirs_exist_ok=True)
shutil.make_archive("/content/embedding_map", "zip", OUT_DIR)
from google.colab import files
files.download("/content/embedding_map.zip")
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
                         "language_info": {"name": "python"}},
            "nbformat": 4, "nbformat_minor": 5}
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "11_embedding_map.ipynb")
with open(out, "w") as f:
    json.dump(notebook, f, indent=1, ensure_ascii=False)
print(f"wrote {out} ({len(CELLS)} cells)")
