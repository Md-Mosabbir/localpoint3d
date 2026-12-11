"""Writes notebooks/10_unseen_objects.ipynb. Edit the cells here, then run:  python notebooks/make_10_unseen_objects.py

Notebook 10 = objects nobody taught the system (a boti, a hand fan): what does it say, does it know it doesn't know,
and which parts of a scan does the head look at (saliency)?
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
# 10 · Unseen objects, and *where* the model looks

**Runs on Kaggle: GPU T4, internet on.** About 1–1.5 hours. Step-by-step run guide: `kaggle/README.md`.

### The questions
1. **Unseen objects.** Give the system something that is in *neither* PointLLM's training data *nor* ours: a **boti**
   (curved cutting blade on a wooden base), a hand fan, a tiffin carrier. What does it say?
   - **PointLLM alone** can't know the word *boti*. Does it at least describe the **shape** ("a curved metal blade")?
   - **Our head** must pick one of 7 local classes. Is it *sure* while being wrong?
   - **The gate** from notebook 09: does it say *"this isn't one of ours"*? That's the right answer for an unseen object.
2. **Where does the head look?** For a few scans (a CNG, a rickshaw, a boti) we cut out one region at a time and measure
   how much the head's confidence drops. Regions whose removal hurts most are what the decision rests on. This is
   **occlusion saliency** (Zeiler & Fergus, 2014, for images; for point clouds see Zheng et al., ICCV 2019).
3. **Point-drop test.** Then we remove the *most important* regions first and compare with removing *random* regions.
   If the confidence falls much faster, the saliency map really found what matters.

### Parts
| part | what | where |
|---|---|---|
| A | setup | CPU |
| B | the unseen scans + clouds for the saliency test | CPU |
| C | fingerprints | **GPU** |
| D | head + gate on unseen objects | CPU |
| E | saliency map + point-drop test | **GPU** (one more short encoder run) |
| F | PointLLM's own words | **GPU** |
| G | side-by-side figures, save | CPU |
""")

# =====================================================================================================  settings
md(r"""
## ⚙️ Settings
""")

code(r'''
# ---- Inputs (found automatically under /kaggle/input when left "")
UNSEEN_DIR = ""                 # folder with one subfolder per object: unseen/boti/Boti_01_cleaned.ply, ...
HEADS_FILE = ""                 # notebook 07's heads.pt; not found -> retrain on CPU (~1 min)
FINGERPRINTS_DIR = ""           # localpoint3d-fingerprints-run1
DATASET_DIR = ""                # localpoint3d-dataset (for our real local scans)
ADD_DATASET_UNSEEN = True       # also test the dataset's real scans of classes the head never learned (hari, matir_jug, …)

# ---- Point clouds and gate (same as notebooks 06 and 09)
VIEWS = 10
GROUPS = ["near", "far"]
GATE_K = 5
GATE_KEEP = 0.95

# ---- PointLLM's own words
PROMPTS = {"what": "What is this?",
           "describe": "Describe this 3D object in detail.",
           "use": "What is this object used for?"}
COLOUR = "original"             # PointLLM was trained with colour; files without colour are grey anyway
ASK_SEEDS = [0, 1]

# ---- Saliency (where does the head look?)
RUN_SALIENCY = True
SALIENCY_LOCAL = ["cng", "rickshaw", "thela_gari"]   # one real scan of each of these local classes (if it exists)
SALIENCY_UNSEEN = ["boti"]      # plus the first scan of each of these unseen objects
N_REGIONS = 16                  # cut each cloud into this many pieces
REPEATS = 3                     # the encoder is a little random; every cloud is embedded 3 times and averaged
DROP_STEPS = 4                  # point-drop test: remove the 1, 2, 3, 4 most important regions
RANDOM_ORDERS = 3               # ... and compare with 3 random orders

# ---- Code and output
REPO_URL = "https://github.com/Md-Mosabbir/localpoint3d.git"
REPO_BRANCH = "main"            # use the pull request's branch until it is merged
RUN_NAME = "unseen_objects"
RESULTS_DIR = "/kaggle/working/results"
''')

# =====================================================================================================  part A
md(r"""
---
# Part A · Setup
Same as notebook 09: our code into `/tmp/work`, then find the attached inputs.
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

code(r'''
import glob
import json
import subprocess
import time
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
    return hits[-1] if hits else ""


UNSEEN_DIR = UNSEEN_DIR or osr.find_folder("unseen")
FINGERPRINTS_DIR = FINGERPRINTS_DIR or os.path.dirname(
    find_file("fingerprints.npz", hint="Add Input -> Your Datasets -> localpoint3d-fingerprints-run1"))
DATASET_DIR = DATASET_DIR or os.path.dirname(
    find_file("manifest.csv", hint="Add Input -> Your Datasets -> localpoint3d-dataset"))
HEADS_FILE = HEADS_FILE or find_file("heads.pt", required=False)
RUN_DIR = f"{RESULTS_DIR}/{RUN_NAME}_{datetime.now():%Y-%m-%d_%H%M}"
FIG_DIR = f"{RUN_DIR}/figures"
os.makedirs(FIG_DIR, exist_ok=True)
print("unseen scans:", UNSEEN_DIR or "none attached (only the dataset's untrained classes will be tested)")
print("dataset     :", DATASET_DIR)
print("heads.pt    :", HEADS_FILE or "not attached -> will retrain on CPU")
print("results     :", RUN_DIR)
''')

md(r"""
### A2 · The fine-tuned heads
Loaded from `heads.pt`, or rebuilt from the saved fingerprints with notebook 07's exact recipe. We need the class lists
now, to know which dataset classes the head never learned.
""")

code(r'''
train_x = np.load(f"{FINGERPRINTS_DIR}/fingerprints.npz")["vectors"]
train_info = pd.read_csv(f"{FINGERPRINTS_DIR}/cloud_info.csv")
train_info = train_info[train_info.group.isin(GROUPS) & (train_info.cls != "matir_jug")]
heads = osr.load_heads(HEADS_FILE) if HEADS_FILE else osr.train_heads(train_x, train_info, GROUPS)
TRAINED = sorted(c for g in GROUPS for c in heads[g]["classes"])
print("the head knows:", TRAINED)
''')

# =====================================================================================================  part B
md(r"""
---
# Part B · The scans

### B1 · Unseen objects
From the `unseen/` folder (one subfolder per object) and, if `ADD_DATASET_UNSEEN`, the dataset's real scans of classes
the head never learned. `data/unseen_objects.csv` gives each object's English name, the words that count as *naming* it,
and the words that count as describing its *shape*.
""")

code(r'''
info_csv = pd.read_csv(f"{REPO_DIR}/data/unseen_objects.csv").set_index("cls")
scans = osr.list_scans(UNSEEN_DIR) if UNSEEN_DIR else osr.list_scans("/nonexistent")
scans["source"] = "new scan"
manifest = pd.read_csv(f"{DATASET_DIR}/manifest.csv")
if ADD_DATASET_UNSEEN:
    extra = manifest[(manifest.source == "real") & ~manifest.cls.isin(TRAINED)]
    scans = pd.concat([scans, pd.DataFrame({"cls": extra.cls, "scan": extra.path.map(os.path.basename),
                                            "path": DATASET_DIR + "/" + extra.path, "up": "z",
                                            "source": "dataset"})], ignore_index=True)
assert len(scans), "no unseen scans: attach the scans dataset with an unseen/ folder (kaggle/README.md)"
assert scans.scan.is_unique, "two files share a name: rename one"
scans["name"] = [info_csv.name.get(c, c.replace("_", " ")) for c in scans.cls]
scans["accept"] = [osr.word_list(info_csv.accept.get(c)) or [c.replace("_", " ")] for c in scans.cls]
scans["shape_words"] = [osr.word_list(info_csv.shape_words.get(c)) for c in scans.cls]
display(scans.groupby(["source", "cls"]).scan.count().rename("scans"))
''')

md(r"""
### B2 · Look before you run
Every object should stand upright (PLY = Z-up, OBJ = Y-up).
""")

code(r'''
def show(ax, cloud, title, colour=None, view="front", cmap=None, vmax=None):
    a, b = (0, 1) if view == "front" else (2, 1)            # front: x across, y up; side: z across, y up
    c = cloud[:, 3:6].clip(0, 1) if colour is None else colour
    ax.scatter(cloud[:, a], cloud[:, b], s=0.3, c=c, cmap=cmap, vmin=None if vmax is None else -vmax, vmax=vmax)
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
    show(ax, fd.make_views(r.path, 1, 0, z_up=r.up == "z", augment=False, colour="original")[0], f"{r.cls}\n{r.scan}")
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/input_check.png", dpi=130)
plt.show()
''')

md(r"""
### B3 · Clouds for the head (10 views per scan, grey, as in notebook 06)
""")

code(r'''
clouds, rows = [], []
for i, r in enumerate(scans.itertuples()):
    views = fd.make_views(r.path, VIEWS, seed=2000 + i, z_up=r.up == "z", augment=True, colour="grey")
    clouds.append(views)
    rows += [{"scan": r.scan, "part": "unseen", "view": v} for v in range(len(views))]
''')

md(r"""
### B4 · Clouds for the saliency map
For each chosen scan: one upright cloud, cut into `N_REGIONS` compact pieces (spread-out centres, then a few k-means steps,
`src/open_set.py`). Then one copy of the cloud **without** each piece. The gap is filled by repeating the remaining
points, because the encoder always wants 8,192.

> 🧠 Every cloud goes in `REPEATS` times. PointLLM's encoder picks its patch centres at random, so two runs on the same
> cloud differ a little; averaging 3 runs keeps that noise from looking like "importance".
""")

code(r'''
saliency_scans = []
if RUN_SALIENCY:
    local_real = manifest[(manifest.source == "real") & (manifest.split == "test")]
    for cls in SALIENCY_LOCAL:
        hit = local_real[local_real.cls == cls]
        if len(hit):
            saliency_scans.append({"scan": os.path.basename(hit.path.iloc[0]), "cls": cls, "kind": "local",
                                   "path": f"{DATASET_DIR}/{hit.path.iloc[0]}", "up": "z"})
        else:
            print(f"no real test scan of {cls}: skipped")
    for cls in SALIENCY_UNSEEN:
        hit = scans[scans.cls == cls]
        if len(hit):
            saliency_scans.append({"scan": hit.scan.iloc[0], "cls": cls, "kind": "unseen", "path": hit.path.iloc[0],
                                   "up": hit.up.iloc[0]})
        else:
            print(f"no scan of {cls}: skipped")

saliency = {}   # scan -> {"cloud", "labels"}
for s in saliency_scans:
    base = fd.make_views(s["path"], 1, 0, z_up=s["up"] == "z", augment=False, colour="grey")[0]
    cut, labels = osr.occlusion_clouds(base, N_REGIONS)
    saliency[s["scan"]] = {"cloud": base, "labels": labels, **s}
    for rep in range(REPEATS):
        clouds.append(np.concatenate([base[None], cut]))
        rows += [{"scan": s["scan"], "part": "saliency", "view": rep, "region": r} for r in range(-1, N_REGIONS)]
        # region -1 = the whole cloud
clouds = np.concatenate(clouds)
cloud_info = pd.DataFrame(rows)
CLOUDS_FILE = f"{WORK}/unseen_clouds.npz"
np.savez(CLOUDS_FILE, clouds=clouds)
print(f"{len(clouds)} clouds: {(cloud_info.part == 'unseen').sum()} for the head, "
      f"{(cloud_info.part == 'saliency').sum()} for {len(saliency)} saliency maps")
''')

# =====================================================================================================  part C
md(r"""
---
# Part C · Fingerprints (GPU)
Install PointLLM's environment (same cells as notebooks 06/09), then run the frozen encoder on every cloud.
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
assert check.stdout.startswith("2.0.1") and "True" in check.stdout, "wrong torch or no GPU (Settings -> Accelerator -> GPU T4)"
''')

code(r'''
env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
env["POINTLLM_DIR"] = POINTLLM_DIR


def embed(clouds_file, out_file):
    """Run src/embed_clouds.py in PointLLM's environment; returns the (n, 384) fingerprints."""
    proc = subprocess.Popen([PY, "-u", f"{REPO_DIR}/src/embed_clouds.py", clouds_file, out_file], cwd=POINTLLM_DIR,
                            env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    for line in proc.stdout:
        print(line, end="")
    if proc.wait() != 0:
        raise RuntimeError("embed_clouds.py failed, read the log above")
    return np.load(out_file)["vectors"]


x = embed(CLOUDS_FILE, f"{RUN_DIR}/unseen_fingerprints.npz")
cloud_info.to_csv(f"{RUN_DIR}/unseen_cloud_info.csv", index=False)
print("fingerprints:", x.shape)
''')

# =====================================================================================================  part D
md(r"""
---
# Part D · Head and gate on unseen objects

For every unseen scan: the head's forced pick (and how sure it is), the gate's verdict, and the **nearest training
cloud**: which synthetic mesh does this scan look most like to the encoder? That's an explanation anyone can read:
*"it looks most like this kula"*.

The ideal answer for an unseen object is **gate says "not ours"**.
""")

code(r'''
tr = train_info[train_info.split == "train"]
va = train_info[train_info.split == "val"]
gate = osr.fit_gate(train_x[tr.index], train_x[va.index], k=GATE_K, keep=GATE_KEEP)

u = cloud_info.part == "unseen"
unseen_table = osr.judge_scans(x[u.to_numpy()], cloud_info[u].scan.to_numpy(), heads, gate, tr.group.values)
nearest = osr.nearest_training(gate, x[u.to_numpy()], None, k=1)[:, 0]
tr_rows = tr.reset_index(drop=True)
near_df = pd.DataFrame({"scan": cloud_info[u].scan.to_numpy(), "near_cls": tr_rows.cls.to_numpy()[nearest],
                        "near_mesh": tr_rows.path.map(os.path.basename).to_numpy()[nearest]})
look_alike = near_df.groupby("scan").agg(looks_most_like=("near_cls", lambda s: s.mode()[0]),
                                         example_mesh=("near_mesh", lambda s: s.mode()[0]))
unseen_table = unseen_table.merge(look_alike, left_on="scan", right_index=True).merge(
    scans[["scan", "cls", "name", "source"]], on="scan")

local = train_info[train_info.split == "test"]
local_table = osr.judge_scans(train_x[local.index], local.path.map(os.path.basename).to_numpy(), heads, gate,
                              tr.group.values)
auroc_gate = osr.auroc(unseen_table.gate_distance, local_table.gate_distance)
auroc_msp = osr.auroc(-unseen_table.head_conf, -local_table.head_conf)
print(f"gate says 'not ours' for {(unseen_table.gate_says == 'not ours').sum()}/{len(unseen_table)} unseen scans "
      f"(and for {(local_table.gate_says == 'not ours').sum()}/{len(local_table)} of our local scans)")
print(f"AUROC unseen vs local: gate distance {auroc_gate:.2f}, head confidence {auroc_msp:.2f}")
print(f"head ≥50 % sure of a wrong local class on {(unseen_table.head_conf >= 0.5).sum()}/{len(unseen_table)} unseen scans")
display(unseen_table[["cls", "scan", "head_top3", "gate_says", "gate_distance", "looks_most_like"]])
''')

# =====================================================================================================  part E
md(r"""
---
# Part E · Where does the head look? (saliency)

**Importance of a region** = the head's probability for its chosen class on the whole cloud, minus the same probability
with that region cut out (each averaged over `REPEATS` encoder runs). Positive (red) = cutting it out hurts the decision,
so the decision rests on it. Negative (blue) = the object looks *more* like that class without it.

> 🧠 This needs no access to the model's insides, only its answers. It's slow (one encoder run per region), which is
> why we do it for a handful of scans.
""")

code(r'''
sal_rows = cloud_info[cloud_info.part == "saliency"]
importance = {}
for scan, s in saliency.items():
    part = sal_rows[sal_rows.scan == scan]
    xs = x[part.index.to_numpy()]
    whole = part.region.to_numpy() == -1
    group = pd.Series(osr.choose_group(gate, xs[whole], tr.group.values, k=GATE_K)).mode()[0]
    p = osr.head_probs(heads[group], xs)
    target = int(p[whole].mean(axis=0).argmax())
    base_p = p[whole, target].mean()
    drops = np.array([base_p - p[part.region.to_numpy() == r, target].mean() for r in range(N_REGIONS)])
    s.update(group=group, target=heads[group]["classes"][target], target_index=target, base_p=base_p, drops=drops)
    importance[scan] = drops
    print(f"{scan}: head says {s['target']} ({base_p:.0%}); most important region cuts it by {drops.max():.0%}")
''')

md(r"""
### E2 · Point-drop test: does the saliency map find what matters?
Remove the 1, 2, … most important regions together and watch the head's probability. Do the same with regions in random
order. If the map is right, the *important-first* line falls much faster than the random ones.
This second, small encoder run takes a few minutes (most of it is loading the model again).
""")

code(r'''
drop_clouds, drop_rows = [], []
rng = np.random.default_rng(0)
for scan, s in saliency.items():
    orders = {"important first": list(np.argsort(-s["drops"]))}
    for k in range(RANDOM_ORDERS):
        orders[f"random {k + 1}"] = list(rng.permutation(N_REGIONS))
    for name, order in orders.items():
        for n in range(1, DROP_STEPS + 1):
            cloud = osr.without_regions(s["cloud"], s["labels"], order[:n])
            for rep in range(REPEATS):
                drop_clouds.append(cloud)
                drop_rows.append({"scan": scan, "order": name, "removed": n, "repeat": rep})
drop_info = pd.DataFrame(drop_rows)
if len(drop_clouds):
    DROP_FILE = f"{WORK}/drop_clouds.npz"
    np.savez(DROP_FILE, clouds=np.stack(drop_clouds))
    drop_x = embed(DROP_FILE, f"{RUN_DIR}/drop_fingerprints.npz")
    probs = []
    for i, r in enumerate(drop_info.itertuples()):
        s = saliency[r.scan]
        probs.append(osr.head_probs(heads[s["group"]], drop_x[i:i + 1])[0, s["target_index"]])
    drop_info["p"] = probs
    curves = drop_info.groupby(["scan", "order", "removed"]).p.mean().reset_index()
    curves.to_csv(f"{RUN_DIR}/point_drop_curves.csv", index=False)
''')

# =====================================================================================================  part F
md(r"""
---
# Part F · PointLLM's own words (GPU)

For every unseen scan (and the saliency scans): three questions, `ASK_SEEDS` seeds. We score each answer automatically:
- **named** = contains one of the object's accepted words (*boti, blade, knife*);
- **shape** = doesn't name it but uses one of its shape words (*curved, hook*): PointLLM saw the shape, it just lacks the word.

Read the answers too: the word lists are a quick first pass, not a judge.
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


def ask(path, up, prompt, seed):
    request = {"path": path, "prompt": prompt, "rotation": "-90 deg about X" if up == "z" else "None",
               "colour": COLOUR, "floor": "kept", "specks": "kept", "seed": seed}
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

code(r'''
to_ask = scans[["scan", "cls", "path", "up", "accept", "shape_words"]].to_dict(orient="records")
for s in saliency.values():
    if s["kind"] == "local":
        to_ask.append({"scan": s["scan"], "cls": s["cls"], "path": s["path"], "up": s["up"],
                       "accept": [s["cls"].replace("_", " ")], "shape_words": []})
answers, start = [], time.time()
for i, r in enumerate(to_ask, 1):
    for key, prompt in PROMPTS.items():
        for seed in ASK_SEEDS:
            a = ask(r["path"], r["up"], prompt, seed)
            named = osr.mentions(a, r["accept"])
            answers.append({"cls": r["cls"], "scan": r["scan"], "question": key, "seed": seed, "answer": a,
                            "verdict": "named" if named else ("shape" if osr.mentions(a, r["shape_words"]) else "wrong")})
    print(f"[{i}/{len(to_ask)}, {time.time() - start:.0f} s] {r['scan']}: {answers[-len(PROMPTS) * len(ASK_SEEDS)]['answer'][:90]!r}")
answers = pd.DataFrame(answers)
answers.to_csv(f"{RUN_DIR}/pointllm_answers.csv", index=False)
worker.stdin.close()

verdicts = answers[answers.scan.isin(scans.scan)].pivot_table(index="cls", columns="verdict", values="answer",
                                                              aggfunc="count", fill_value=0)
display(verdicts)
''')

# =====================================================================================================  part G
md(r"""
---
# Part G · Figures for the demo and the report

### G1 · Saliency maps, with what each model says
Left to right: the scan in its own colours, the importance map from the front and from the side, the point-drop curves.
The title puts **PointLLM out of the box** next to **our fine-tuned head**.
""")

code(r'''
def first_answer(scan):
    a = answers[(answers.scan == scan) & (answers.question == "what") & (answers.seed == ASK_SEEDS[0])]
    return a.answer.iloc[0][:60] if len(a) else "?"


for scan, s in saliency.items():
    point_value = s["drops"][s["labels"]]
    vmax = max(abs(s["drops"]).max(), 1e-6)
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.8))
    colour_cloud = fd.make_views(s["path"], 1, 0, z_up=s["up"] == "z", augment=False, colour="original")[0]
    show(axes[0], colour_cloud, f"{s['cls']} ({s['kind']})")
    show(axes[1], s["cloud"], "importance, front", colour=point_value, cmap="coolwarm", vmax=vmax)
    show(axes[2], s["cloud"], "importance, side", colour=point_value, view="side", cmap="coolwarm", vmax=vmax)
    if len(drop_clouds):
        c = curves[curves.scan == scan]
        for name, line in c.groupby("order"):
            axes[3].plot([0] + list(line.removed), [s["base_p"]] + list(line.p),
                         lw=2.5 if name == "important first" else 1, color="C3" if name == "important first" else "grey",
                         label=name if name == "important first" or name == "random 1" else None)
        axes[3].set(xlabel="regions removed", ylabel=f"P({s['target']})", ylim=(0, 1), title="point-drop test")
        axes[3].legend(fontsize=8)
    fig.suptitle(f"PointLLM alone: \"{first_answer(scan)}\"   |   our head: {s['target']} ({s['base_p']:.0%})",
                 fontsize=10)
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/saliency_{os.path.splitext(scan)[0]}.png", dpi=150)
    plt.show()
''')

md(r"""
### G2 · Save
Download the run's output and copy the folder to `results/unseen_objects/` in the repo.
""")

code(r'''
unseen_table.to_csv(f"{RUN_DIR}/unseen_per_scan.csv", index=False)
verdicts.to_csv(f"{RUN_DIR}/pointllm_verdicts.csv")
pd.DataFrame([{"scan": k, "head_class": v["target"], "base_p": v["base_p"], **{f"region_{i}": d for i, d in
               enumerate(v["drops"])}} for k, v in saliency.items()]).to_csv(f"{RUN_DIR}/saliency_drops.csv", index=False)
summary = {
    "unseen_scans": len(unseen_table), "objects": sorted(unseen_table.cls.unique()),
    "heads": HEADS_FILE or "retrained", "gate": {"k": GATE_K, "keep": GATE_KEEP, "threshold": gate["threshold"]},
    "gate_rejects_unseen": int((unseen_table.gate_says == "not ours").sum()),
    "gate_rejects_local": int((local_table.gate_says == "not ours").sum()), "local_scans": len(local_table),
    "auroc_gate": auroc_gate, "auroc_head_confidence": auroc_msp,
    "head_confident_wrong": int((unseen_table.head_conf >= 0.5).sum()),
    "pointllm_verdicts": answers[answers.scan.isin(scans.scan)].verdict.value_counts().to_dict(),
    "saliency": {k: {"head_class": v["target"], "base_p": float(v["base_p"])} for k, v in saliency.items()},
}
with open(f"{RUN_DIR}/summary.json", "w") as f:
    json.dump(summary, f, indent=2, default=float)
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
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "10_unseen_objects.ipynb")
with open(out, "w") as f:
    json.dump(notebook, f, indent=1, ensure_ascii=False)
print(f"wrote {out} ({len(CELLS)} cells)")
