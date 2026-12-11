# Kaggle runs

One folder per notebook we run on Kaggle from the terminal. `kernel-metadata.json` says which
dataset to attach, GPU T4, internet on, private.

```bash
cp notebooks/06_finetune_head.ipynb kaggle/06_finetune_head/      # Kaggle wants the notebook next to the metadata
kaggle kernels push -p kaggle/06_finetune_head                     # upload + run on Kaggle's GPU
kaggle kernels status mosabbir76/localpoint3d-finetune-head         # running / complete / error
kaggle kernels output mosabbir76/localpoint3d-finetune-head -p results/kaggle_finetune_head   # download results
```
The notebook clones this repo from GitHub, so **push code changes to GitHub before `kernels push`**.
Token: `~/.kaggle/access_token` (never in the repo).

---

# Run guide: notebooks 09 (known objects) and 10 (unseen objects)

For whoever runs them. You don't need to read the code. Each notebook takes about 1 hour on a Kaggle T4, unattended.

**Both notebooks can run tonight with scans we already have** (step 1, option A). New scans make the results stronger
(option B), so do A first, then B while A is running.

## 1 · The scans

### Option A: no new scanning (start here)
- **09 known objects**: the **17 cleaned everyday scans** in Drive `MyDrive/Models/cleared_test_data/` (chairs, cups,
  keyboards, tables, stools, …). Sort them into one folder per class (step 2): `Chair_*` → `chair/`,
  `Plastic_Stool_*` → `stool/`, `Wooden_Benched_*` → `bench/`, `Phone_Stand_*` → `phone_stand/`, and so on.
- **10 unseen objects**: nothing to do. It already tests the dataset's real scans of classes the head never learned
  (hari, matir cup, …) and makes the saliency maps from our real CNG / rickshaw / thela gari scans.

### Option B: new scans (better)
| what | classes | how many |
|---|---|---|
| **known** (PointLLM already knows these) | pick at least 4 from `data/known_objects.csv`: chair, table, cup, keyboard, bottle, laptop, monitor, sofa, bench, lamp, stool, bowl, bucket, plant | **3 different physical objects per class** (3 different chairs, not 3 takes of one chair). 1 take each. |
| **unseen** (nobody taught the system) | **boti** first, then any of: haat pakha (hand fan), hamandista (mortar & pestle), tiffin carrier, ektara, matir chula, kalshi (`data/unseen_objects.csv`) | **2–3 objects each**, 1 take each |

A class name not in those two CSV files still works; then only its own name counts as a correct PointLLM answer.

**Scaniverse**: same as `data/README.md`. **Mesh** export (not Gaussian splat), crop the scan in the app, one slow full
loop around the object, shade not harsh sun. Put a boti flat on the floor with the blade upright.

**Clean** in Blender exactly as before: delete floor and background, export **PLY**, keep the default axes (Z-up).
The notebooks turn PLY Z-up → Y-up and treat OBJ as Y-up. A wrongly turned scan shows up lying on its side in the
notebook's "Look before you run" picture.

**Names**: `<Object>_<take>_cleaned.ply`, every file name different: `Chair_01_cleaned.ply`, `Chair_02_cleaned.ply`,
`Boti_01_cleaned.ply`. Different physical objects just get the next number.

## 2 · Folder layout (the folder name is the class)

```
localpoint3d-new-scans/
├── known/
│   ├── chair/     Chair_01_cleaned.ply  Chair_02_cleaned.ply  …
│   ├── cup/       Cup_01_cleaned.ply …
│   └── keyboard/  …
└── unseen/
    ├── boti/        Boti_01_cleaned.ply  Boti_02_cleaned.ply
    └── haat_pakha/  Haat_Pakha_01_cleaned.ply
```
Folder names in lower case with `_` (they must match the `cls` column of the CSVs). Option A only: `unseen/` can be
missing. Keep a copy on Drive in `MyDrive/Models/new_scans/` (scans never go into git).

## 3 · Upload as a Kaggle dataset

1. Zip the `localpoint3d-new-scans` folder on your computer.
2. kaggle.com → **Create → New Dataset** → drop the zip → title **`localpoint3d-new-scans`** → **Private** → Create.
   Kaggle unzips it. Adding more scans later: open the dataset → **New Version** → upload the new zip.
   (Terminal alternative: `kaggle datasets init -p <folder>`, edit the title/id, `kaggle datasets create -p <folder> --dir-mode zip`.)
3. **Which account?** The other inputs are private to `mosabbir76`. Easiest: run everything **logged in as mosabbir76**.
   Otherwise Mosabbir shares each input with you: dataset page → **Settings → Sharing** → add your Kaggle username
   (for `localpoint3d-dataset`, `localpoint3d-fingerprints-run1`, the new scans), and the notebook
   *localpoint3d finetune checks* the same way.

## 4 · Run in the browser (simplest)

1. kaggle.com → **Create → New Notebook** → **File → Import Notebook** → GitHub → `Md-Mosabbir/localpoint3d` →
   `notebooks/09_known_objects.ipynb` (later the same with `10_unseen_objects.ipynb`).
2. Right panel → **Session options**: Accelerator **GPU T4 x2**, **Internet on**.
3. **Add Input**:
   - Your Datasets → `localpoint3d-fingerprints-run1` and `localpoint3d-new-scans` (and for 10 also `localpoint3d-dataset`)
   - Notebooks → **localpoint3d finetune checks** → its output has `heads.pt` (the fine-tuned model). If you can't find
     it, run anyway: the notebook rebuilds the heads in about a minute.
4. Only if the pull request isn't merged yet: in the `⚙️ Settings` cell set `REPO_BRANCH = "final-tests"`.
5. **Save Version → Save & Run All (Commit)**. This runs in the background (you can close the tab) and keeps the output.
   Don't use the interactive session for the real run: its output is lost when the session stops.
6. When it's done: open the version → **Output** → download `results/…`. Put the folder in the repo under
   `results/known_objects/` or `results/unseen_objects/` (only CSV, JSON and PNG; no `.npz`).

If Kaggle lets you start two GPU runs at once, start 09 and 10 together; if not, 09 first.

## 4b · Or from the terminal
```bash
cp notebooks/09_known_objects.ipynb kaggle/09_known_objects/
kaggle kernels push -p kaggle/09_known_objects
kaggle kernels status mosabbir76/localpoint3d-known-objects
kaggle kernels output mosabbir76/localpoint3d-known-objects -p results/kaggle_known_objects
```
Same with `10_unseen_objects` / `localpoint3d-unseen-objects`. The metadata attaches all inputs, including
notebook 07's output (`kernel_sources`).

## 5 · Short on time? Cut in this order
1. Notebook 10: `DROP_STEPS = 0` (no point-drop test, saves one model load, ~10 min).
2. `ASK_SEEDS = [0]` in both (PointLLM answers once instead of 2–3 times).
3. Notebook 09: `COLOURS = ["original"]`.
4. Notebook 10: `RUN_SALIENCY = False`.

## 6 · What can go wrong
| message | fix |
|---|---|
| `No folder called 'known'` | the scans dataset isn't attached, or the zip has an extra folder level without `known/` inside (any depth works, but the name must be exactly `known`) |
| `fingerprints.npz not found` | attach `localpoint3d-fingerprints-run1` |
| `wrong torch or no GPU` | Session options → Accelerator → GPU |
| a scan lies on its side in the first picture | re-export it from Blender as PLY like the others |
| `two files share a name` | rename one file (names must differ even across folders) |
