# CLAUDE.md

## Project

Junior design project (team of 3: Shahedul Islam Shikder, Fahim Muntasir, Md Mosabbir).
Question: can 3D models trained on ModelNet40 / ShapeNet / Objaverse recognise **Bangladeshi objects** (rickshaw, thelagari, CNG, …)?
Pipeline: iPhone scan (**Scaniverse**, Mesh export as PLY/OBJ, *not* Gaussian splats) → point cloud → model (PointLLM now; ModelNet40/ShapeNet classifiers later).

## Deadline: final demo on Tuesday Dec 15, 2026 (was Sun Dec 13; team told Claude on 2026-12-13)

Monday Dec 14 and Tuesday Dec 15 are extra work days; the Dec 11–13 plan below still applies, the remaining steps just get more time.

Updated 2026-12-11 night (demo date corrected: Sun Dec 13, not Dec 12). The team works Friday night, Saturday and
Sunday before the demo; Claude Code does the heavy lifting, the team plans and runs Kaggle (each run 1–2 h in the
background). Only what fits; cut from the bottom.

Friday night (Dec 11), in order:
1. ✅ Merge the `final-tests` PR (notebooks 09 + 10). Runs go under the `mosabbir76` account. From 2026-12-12 the team pushes straight to `main` (no PRs).
2. ✅ Both option A runs done on Kaggle (09 `known_objects_2026-12-11_1806`, 10 `unseen_objects_2026-12-11_1819`).
3. While they run: scan the first unseen objects (boti first, 2–3 different ones) and start cleaning them in Blender.

Saturday (Dec 12):
4. ✅ Option A results in `results/known_objects/`, `results/unseen_objects/`, gate re-checked in `results/gate_recalibration/`, journal 08 entries, slide figures + summary in `presentation/` (`results_09_10.md`, `figures/slide_*.png`).
   What they showed: hari was counted both as "local" (labelled patil in the fingerprints dataset) and as unseen; real local scans as gate references fix the local side (system 11 → 22 of 30) but unseen look-alikes slip through (bench → thela gari 0/3 rejected, hari 4/13); saliency only ran on a rickshaw (hood matters most, small effect) and a thela gari the head gets wrong; no real CNG scan exists.
5. Finish the new scans, in this order, because the gate needs more kinds of "not ours", not more of the same:
   a. **boti** (2–3 different ones), then 2–3 more unseen classes from `data/unseen_objects.csv`, preferring **look-alikes of our classes** (flat or platform-shaped things, like the bench that fooled the gate).
   b. known objects: **new** everyday classes (bucket, bowl, stool, bench, …, ≥4 × 3 different objects); chair/cup/keyboard/table we already have.
   c. a real **van** or second **rickshaw** scan for saliency if time allows (there is no real CNG scan).
   Clean in Blender (delete stray specks too: the old keyboard/table scans had far-away points), add to `localpoint3d-new-scans` as a new version.
6. Before the **second Kaggle run** (09 + 10, option B): in notebooks 09/10 leave hari out of the local set (2-line change in the generators), and in 10 set `SALIENCY_LOCAL = ["rickshaw", "van"]`, `SALIENCY_UNSEEN = ["boti"]`, `RANDOM_ORDERS = 5`.
   Then re-run `src/gate_recalibration.py` with the new unseen scans as a third group: some unseen classes draw the line, the others only test it.
7. ✅ Slide figures drafted from option A (`presentation/figures/`): gate trade-off, unseen-object table, rickshaw saliency, point-drop.

Sunday (Dec 13) before the demo:
8. Copy the second run's results into `results/`, add them to the journal entry, swap the new figures into the slides.
9. Add the gate's answer to the web app only if there is time.

Cut first if time runs out: point-drop test (`DROP_STEPS = 0`) → extra seeds → colour comparison → saliency → new scans (option A results are enough to show).

Earlier tasks, in order:
1. Scaniverse LiDAR vs photogrammetry: are the point clouds similar? (notebook 02, journal 01)
2. Does PointLLM recognise our scans? Chair first, then local objects (notebook 01, journal 02)
3. Local objects (bodna, piri, …) as **near-OOD**: grey multiple choice + blind baselines + OOD check (notebook 03, journal 05).
4. **Far-OOD** (tubewell, sheel pata, rickshaw) vs near-OOD vs everyday: fingerprint distance, multiple choice, all-labels confusion matrix, confidence, and an auto-written report.md + report.pdf per run (notebook 04, journal 05). CLIP with the same options file comes later as notebook 05.

## The user is learning

The user wants to **learn Python and the ML/3D concepts as they go**. So:
- Explain *why*, not just *what*, briefly. Introduce new concepts in one or two sentences, with no lectures.
- In notebooks, add a short `> 🧠` note when a cell uses a Python/tool concept a beginner may not know.
- Prefer readable code over clever code. Small named functions, plain numpy where reasonable.

## Notebook conventions

- Notebooks 01–04 run on **Google Colab** (*Open in Colab* badge). From notebook 06 on, GPU work runs on **Kaggle** (2×T4, ~30 GB RAM, *Open in Kaggle* badge; pushed from the terminal with `kaggle kernels push`, see `kaggle/README.md`). Every notebook works top to bottom on a fresh runtime. Kaggle saves `/kaggle/working` as output: put venvs, clones and big temp files in `/tmp/work`.
- **One step per cell.** Each code cell has a markdown cell before it saying what it does and why. Descriptive but not wordy.
- Settings the user is expected to change go in **one settings cell** near the top. Notebook 01: the `⚙️ Settings` cell right after the intro holds SCANS_DIR, RUN_NAME, ONLY_SCANS, ROTATION/COLOUR/FLOOR/SEED and the batch `..._TO_TRY` lists. Don't define settings anywhere else.
- **Don't hide output**: no `pip -q` / quiet flags. The user wants to see what installs do.
- Setup cells must be safe to run twice in one Colab session (e.g. skip creating `/content/venv` if it exists).
- Reusable code goes in `src/`, and notebooks import it after cloning the repo. Exception: maths we want to *learn from* (e.g. ICP, metrics in notebook 02) stays visible in notebook cells.
- PointLLM needs Python 3.10 + torch 2.0.1, so it runs in a `uv` venv at `/content/venv` as a background worker (`src/pointllm_worker.py`, JSON lines over stdin/stdout). Don't import torch/pointllm in Colab's own kernel.
- Keep `pointllm_helpers.preprocess`/`preview` free of torch so they work on CPU.
- Greying out (colour test) happens in memory: `preprocess(..., colour="grey")`. Don't write grey copies of scans to Drive.
- Floor removal: `preprocess(..., floor="removed")` → `src/cleanup.py` (RANSAC, horizontal planes only, 1 cm threshold, up-axis guessed from file type). Off by default.
- Notebook 03 settings cell holds LOCAL_DIR, EVERYDAY_DIR, COLOUR, OPTIONS_FILE, SEEDS, BLIND_INPUTS, SCORE_BY, CIRCULAR_EVAL, CAPTION_WORDS. MCQ answers are scored by log-likelihood (`pointllm_helpers.score_answers`, worker task "score"), not generated. Compare by plain `log_prob` (per-char normalisation favoured the longest option, 2026-10-31); analysis lives in `src/mcq_analysis.py`; keep options 1–2 words. OOD fingerprints = mean of Point-BERT's 513 tokens (`embed`, task "embed"). Blind inputs: worker path `"fake:sphere"` / `"fake:noise"`.
- Notebook 04 settings: EVERYDAY_DIR / NEAR_DIR / FAR_DIR, GROUP_OVERRIDES (object -> group, wins over the folder; a file name found in two folders is used once, far first), SEEDS, CONFUSION_SEEDS. Each run writes one folder `RESULTS_DIR/<RUN_NAME>_<date>/` with report.md, report.pdf, figures/, tables/.
- Notebook 06 (`notebooks/06_finetune_head.ipynb`, generated by `notebooks/make_06_finetune_head.py`: edit the generator, not the .ipynb): frozen PointLLM encoder → fingerprints (`src/embed_clouds.py`, runs in the venv) → small PyTorch head per group (near/far, 7 classes each, matir_jug excluded) → loss curves + real-scan test. Part D explains every PyTorch step (Dataset, DataLoader, model, loss, optimizer, loop) in the markdown above each cell, because the user wants to understand the loop. `REUSE_DIR` re-trains from saved fingerprints on CPU (`"auto"` = find them in an attached Kaggle dataset). Notebook 07 (`make_07_finetune_checks.py`, Kaggle CPU) = baselines (kNN, simple shape numbers, majority), per-object Wilson ranges, per-class metrics, calibration; saves `heads.pt`. The user does NOT want training or heavy jobs on the laptop: run them on Kaggle (CPU kernels skip the GPU queue).
- Notebooks 09 (`make_09_known_objects.py`) and 10 (`make_10_unseen_objects.py`), Kaggle GPU: open-set tests of notebook 07's heads. Shared code in `src/open_set.py` (load/retrain heads, kNN gate, group choice, AUROC, answer-word matching, occlusion saliency). Settings `REPO_BRANCH` (clone a branch), `KNOWN_DIR`/`UNSEEN_DIR` (folders named `known`/`unseen` found automatically, one subfolder per class), `HEADS_FILE` ("" = find heads.pt, else retrain). Encoder runs (`embed_clouds.py`) and the PointLLM worker run one after the other, never together (one T4 can't hold two 7B models). Accepted answer words: `data/known_objects.csv`, `data/unseen_objects.csv`.
- **Hari is counted twice in notebooks 09/10**: `localpoint3d-fingerprints-run1` (28 Nov) labels the 13 hari scans patil, so they sit in the "local" test set, while notebook 10 also tests hari as unseen. Per the team decision hari is unscored/unseen: leave it out of "local" (30 scans).
- **Gate recalibration** (`src/gate_recalibration.py`, laptop CPU, no torch; journal 08, 2026-12-12; hari left out by default, `--unseen` adds a held-out test): the notebook-09 gate (kNN-5 to synthetic training clouds, line from synthetic validation) keeps only 11 of 30 real local scans. Cross-validated on 30 local + 17 everyday (5-fold × 20 repeats), **adding the real local scans to the gate's reference set** (never a scan as its own reference) gives AUROC 0.96 vs 0.82, system 22/30 local (best possible 24) + 10/17 everyday (old: 11 + 10). But on 28 held-out unseen scans it rejects 14 (old gate 19, because the old gate rejects nearly everything): look-alikes slip in (wooden bench → thela gari). Only redrawing the line, MSP, 1-NN or Mahalanobis don't fix the local side. Notebooks 09/10 and the web app still use the old gate. Inputs: notebook 09's `known_fingerprints.npz`, notebook 10's `unseen_fingerprints.npz`, `localpoint3d-fingerprints-run1` (local copies outside the repo, never committed).
- **Embedding map** (`src/embedding_map.py`, laptop CPU, no torch; same three `.npz` inputs as the gate recalibration): UMAP + t-SNE (same seed) of one fingerprint per scan/mesh, by group and by class, unseen objects as stars; numbers in `results/embedding_map/` are measured in the full 384-number space, never in 2D (real↔synthetic gap per class, nearest local class per unseen scan). Hari = unseen; matir_jug synthetic left out. Run command in `results/README.md`; Colab version = notebook 11 (`make_11_embedding_map.py`, CPU, finds the `.npz` files on Drive). First real run 2026-12-13 (journal 08): real↔synthetic same class 0.78 vs synthetic↔synthetic 0.59, 20/30 real scans nearest an own-class mesh; unseen objects as close to training as real local scans (median 0.54 vs 0.51). Kaggle outputs can be fetched from this cloud session with the team's API token (kernels/output, datasets/download).
- Slide figures for 09/10: `src/slides_open_set.py` → `presentation/figures/slide_*.png` (16:9, white, large text), summary in `presentation/results_09_10.md`. Notebook 10's automatic PointLLM verdict only matches names: "use" answers always count as wrong.
- Speck removal: `preprocess(..., specks="removed")` → `cleanup.remove_specks` (10 cm voxels, connected pieces < 1 % of points dropped). Needed because unit-sphere scaling uses the farthest point: one speck metres away shrinks the object to a dot. Notebook 01 setting `SPECKS` (default "removed").

## Presentation

For the demo / final presentation (slide text, speech, headline numbers, what the app does), read `presentation/README.md` first. PointLLM's per-scan demo answers are in `results/demo_answers/demo_answers.csv`.

## Repo layout

- `notebooks/`: Colab notebooks (`NN_name.ipynb`)
- `src/pc_io.py`: load PLY/OBJ/GLB/OFF → numpy xyz + rgb; scan-name parsing
- `src/pointllm_helpers.py`, `src/pointllm_worker.py`: PointLLM preprocessing + inference
- `src/charts.py`: presentation charts (fixed colour per answer type, colour-blind checked); notebook 03 saves PNGs to `RESULTS_DIR/figures_<run>/` and can export tables to Google Sheets
- `src/open_set.py`: notebooks 09/10 (heads, gate, saliency); `kaggle/README.md`: step-by-step run guide for teammates
- `data/mcq_options.csv`: answer options per object, shared by the PointLLM and CLIP MCQ notebooks
- `src/ood_analysis.py`: notebook 04 maths (kNN distance per group, all-labels predictions, confusion matrix, softmax confidence); `src/report_writer.py`: one content list -> report.md + report.pdf (reportlab)
- `journal/`: research log, one Markdown file per topic, dated entries. **Update it whenever we research or measure something.** Keep sources (links) separate from our own measurements.
- `data/README.md`: capture protocol + file naming `<object>_<method>_<take>.<ext>` (method = `lidar` | `photo`)
- `results/`: tables worth keeping, one folder per kind of test (`pointllm_open_questions/`, `pointllm_multiple_choice/`, `clip/`), indexed in `results/README.md`. No duplicates: raw Colab exports stay on Drive. Scans themselves are on Google Drive, never in git. **Real Drive layout (from the user's screenshots, 2026-11-08; never guess folder names, ask if unsure):** `MyDrive/Models/` holds `ply/`, `cleared_test_data/` (17 cleaned everyday scans), `cleaned_bd/` (Bangladeshi objects: `near_ood_set/`, `far-OOD Ply/` (note the space), `temp_ply/`, plus loose `.obj` files), `Mosabbir_new/`, `Scans in OBJ format/`. Local copies: `data/Models/`, `data/Models_Cleaned/`. Cleaned files are named `Chair_01_cleaned.ply` (parse_scan_name → version=cleaned, take 1).
- `web/`: the demo web app in Next.js (static export), live at https://localpoint3d.vercel.app. GitHub is connected to Vercel (Root Directory `web`): every push to main that changes `web/` redeploys. `public/demo_cache.json` (notebook 08, shrunk by `web/scripts/shrink_cache.py`) is gitignored; the build downloads it from Vercel Blob (`scripts/fetch-cache.mjs`, env `DEMO_CACHE_URL`). Updating results = re-upload to Blob (see `web/README.md`). `app/` = the plain-HTML version, kept as an offline backup.
- `archive/`: old notebooks, read-only reference

## Facts worth remembering

- **No local GPU.** The laptop is CPU-only. Anything needing a GPU (PointLLM, training classifiers) runs on Colab. Local work = loading/previewing scans, comparison maths, tests.
- PointLLM latest weights: `RunsenXu/PointLLM_7B_v1.2`. PointLLM-V2 (TPAMI 2025) weights **not released** (re-checked 2026-10-21: README TODO still open, no V2 model on Hugging Face; only V2 training annotations are out). Re-check before big runs.
- PointLLM input: 8192 points, xyz in unit sphere, rgb in [0, 1]. Free T4 works in float16.
- **PointLLM is random even with greedy decoding**: its PointBERT encoder starts farthest-point sampling at `torch.randint` (pointllm/model/pointbert/misc.py). `ask()` sets `torch.manual_seed(seed)`; use `SEEDS_TO_TRY = [0, 1, 2]` to measure stability. Runs before 2026-10-21 had no seed.
- Scaniverse **PLY point-cloud** exports are **Z-up** and in metres (checked on all 17 scans, 2026-10-18; floor lies in the x-y plane). We first assumed Y-up (ARKit convention), which was wrong for these files. Scaniverse **OBJ** exports are **Y-up** (floor in the x-z plane, seen in Colab previews 2026-10-21). So PLY and OBJ reach PointLLM in different orientations unless rotated. `-90 deg about X` turns Z-up into Y-up.
- **Google Images cannot be downloaded by a script** (icrawler's Google crawler returns 0 files, checked 2026-11-16); don't try to get around the block. Shahedul's RGB2Point notebook (`notebooks/rgb2point.ipynb`, web photos → 1,024-point clouds, journal 06) uses Bing + DuckDuckGo + own images instead. Web images have unverified licences: never commit them. Pictures are collected on the laptop with `src/web_images.py` (phrases in `data/web_image_queries.csv`, output `data/web_images/<object>/`, gitignored) and the notebook's Part B reads them from Drive.
- **RGB2Point's released checkpoint only knows chairs, airplanes and cars**: our objects come out with a chair-like profile, not their real shape. Their clouds still carry an object fingerprint (nearest cloud = same object 70 %, guessing 11 %, 2026-11-17, journal 06), so they are image-recognition traces, not 3D data. TripoSR crashed the laptop (CPU only): GPU/Colab only. On Colab T4 (`notebooks/triposr.ipynb`, 2026-11-21) it turned 675 web photos into 8,192-point coloured clouds that do look like the objects, but that run had `REMOVE_BACKGROUND = False`, so backgrounds, hands and second objects were rebuilt too (journal 06); re-run with background removal before using the clouds.
- **Fine-tuning dataset** (2026-11-28): `src/build_dataset.py` sorts the Drive downloads (`data/triposr/`, `data/real_scans_raw/`) into `data/dataset/{synthetic,real}/<group>/<class>/` + `manifest.csv` (only files with "cleaned" in the name; duplicates and .obj doubles dropped; synthetic 80/20 train/val; real = test, never training; it stops if a real scan matches a synthetic file). Uploaded as private Kaggle dataset `mosabbir76/localpoint3d-dataset`. **Every real scan file is a different physical object** (team, 2026-11-28: no repeat takes), so per-scan = per-object. `hari` is its own class (a plate) with no synthetic data, so hari scans are unmatched/not scored (`CLASS_ALIASES` empty; the head calls them kula/patil). Scans cleaned on 2026-11-28 are in `data/real_scans_new/` (rickshaw 4, van 5, thela gari 1, matir jug 1, hari 13, matir cup 10). All 601 synthetic + real files are **Blender-cleaned meshes**, not 8,192-point clouds: `src/finetune_data.py` samples the surface. **TripoSR meshes are Y-up, the Blender-exported real scans Z-up** (rotate real by −90° about X). Most real meshes lost their colour in Blender → train in grey. `src/check_clouds.py` = header/stray-point/duplicate check for a folder.
- **Far-OOD web photos** (2026-11-27, journal 06): `src/web_images.py` (Bing, DuckDuckGo, Wikimedia, Openverse; licence in manifest.csv; `reject`/`restore` log reasons) + `src/photo_filter.py` (CLIP decoys + rembg one-object check) → 323 kept photos in `data/web_images_far_ood/` (gitignored), zips per class in its `zips/`. CLIP confuses leguna/CNG/rickshaw-van, so look at what it drops ("rescue pool") before trusting it.
- Google Colab CLI (`uv tool install google-colab-cli`, `colab run --gpu T4 …`) exists but isn't set up. It needs the user to log in once.

## Style

- README stays short and simple. Detail goes in `journal/`.
- Don't commit scans, model weights or large outputs.
