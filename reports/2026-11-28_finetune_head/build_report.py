"""Builds report.md + report.pdf for the 2026-11-28 fine-tuning runs from the tables in results/finetune_head/.

    python reports/2026-11-28_finetune_head/build_report.py
"""
import os
import sys

import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(REPO, "src"))
from report_writer import Report  # noqa: E402

RES = os.path.join(REPO, "results", "finetune_head")
pred = {lr: pd.read_csv(f"{RES}/head_test_predictions_lr{lr}_2026-11-28.csv") for lr in ["1e-3", "1e-4"]}
conv = {lr: pd.read_csv(f"{RES}/head_convergence_lr{lr}_2026-11-28.csv") for lr in ["1e-3", "1e-4"]}
hist = pd.read_csv(f"{RES}/head_history_lr1e-4_2026-11-28.csv")
manifest = pd.read_csv(os.path.join(REPO, "data", "dataset", "manifest.csv"))
use = manifest[manifest.group.isin(["near", "far"]) & manifest.split.isin(["train", "val", "test"])
               & (manifest.cls != "matir_jug")]


def score(lr, group):
    p = pred[lr][pred[lr].group == group]
    return f"{int(p.correct.sum())}/{len(p)}"


rep = Report("Fine-tuning a classifier head: can PointLLM's 3D encoder learn Bangladeshi objects?",
             subtitle="LocalPoint3D · runs of 28 Nov 2026 · notebook 06 · journal 07")

# ------------------------------------------------------------------ 1
rep.heading("1. Summary")
rep.bullets([
    "**Question:** after training only on synthetic 3D models made from web photos, does a model recognise our "
    "**real** iPhone scans of Bangladeshi objects? And does it learn near-OOD objects faster than far-OOD ones?",
    f"**Real scans, before → after:** near-OOD 0/14 → **{score('1e-3', 'near')}** (lr 1e-3) / "
    f"**{score('1e-4', 'near')}** (lr 1e-4); far-OOD 0/8 → **{score('1e-3', 'far')}** / **{score('1e-4', 'far')}**. "
    "'Before' = PointLLM out of the box, multiple choice (notebooks 03/04). Guessing among 7 classes ≈ 14 %.",
    "The right class was in the **top 3 for all 20 real scans** in both runs.",
    "**Near vs far convergence** (lr 1e-4): near reaches 90 % of its validation-loss drop in **4 epochs**, far in "
    "**5** (same in all 3 seeds). But near levels off much **worse**: lowest val loss ≈ 0.5 vs 0.25, val accuracy "
    "≈ 88 % vs 96 %.",
    "**Main interpretation:** the far-OOD classes look nothing like each other (tubewell, rickshaw, cart, leaf), so "
    "they are easy to separate. Most near-OOD classes are round pots and vessels that look like **each other**. "
    "'Near' = close to known objects, and also close to one another.",
    "**Update (section 12):** with newly cleaned scans the test set grew to **30 different objects**: far-OOD "
    "**16/17** (new: rickshaw 4/4, van 4/5), near-OOD **11/13**, **27/30 overall** (95 % range 74–97 %). Simple "
    "shape numbers reach only 16/30. Hari plates are their own class without training data, so they are not scored.",
    "**Caveats:** only the head was trained (the encoder is frozen); far still lacks real CNG and leguna; near "
    "has only 13 test objects.",
])

# ------------------------------------------------------------------ 2
rep.heading("2. Why this experiment")
rep.text("In notebooks 03 and 04, PointLLM 7B v1.2 recognised 18 of 20 everyday objects in multiple choice but "
         "**0 of 22** Bangladeshi objects. The next goal set for the project: fine-tune on synthetic data, keep our "
         "own scans out of training, and compare the loss curves of near-OOD and far-OOD objects (expected: near "
         "converges faster).")
rep.text("**Why only a head?** Fully fine-tuning PointLLM means training all ~7 billion weights, which needs "
         "≈ 85+ GB of GPU memory (weights 14 GB + gradients 14 GB + Adam optimizer state ≈ 56 GB). Kaggle's free T4 "
         "has 16 GB. So we freeze PointLLM's 3D encoder (Point-BERT) and train a small classifier on what it "
         "outputs. This is the classic first step of transfer learning. LoRA, which trains small add-on matrices "
         "inside PointLLM, is planned for the next two weeks.")

# ------------------------------------------------------------------ 3
rep.heading("3. Data")
rep.text("**Training data = synthetic.** Web photos (Bing, DuckDuckGo) → TripoSR (single photo → 3D mesh) → meshes "
         "cleaned by hand in Blender (backgrounds and floor removed). All 2,250 near-OOD photos are web photos; "
         "none are our own photos of the scanned objects. **Test data = real.** Our own Scaniverse iPhone scans, "
         "cleaned in Blender. Today's newly captured scans are not cleaned yet and are not included.")
rep.text("`src/build_dataset.py` sorted the Drive downloads into `data/dataset/` with one `manifest.csv`. Only "
         "files with 'cleaned' in the name count. 17 exact copies and 10 .obj doubles of .ply scans were dropped. "
         "Synthetic files are split 80/20 into train/val per class with a fixed seed. matir_jug was left out "
         "because it has no real scan to test on, which leaves 7 classes in each group.")
counts = pd.crosstab([use.group, use.cls], use.split).reset_index()
counts.columns = ["group", "class", "real test scans", "train meshes", "val meshes"]
counts = counts[["group", "class", "train meshes", "val meshes", "real test scans"]]
rep.table(counts)
rep.text("Each training mesh comes from one web photo, so one photo never sits in both train and val.")

# ------------------------------------------------------------------ 4
rep.heading("4. Method")
rep.heading("4.1 From mesh to fingerprint", level=2)
rep.bullets([
    "**Point clouds** (`src/finetune_data.py`): 8,192 random points on each mesh surface (bigger triangles get "
    "more points), centred and scaled into the unit sphere, which is PointLLM's input format.",
    "**Orientation:** TripoSR meshes stand on the y-axis and our Blender-exported scans on the z-axis, which we saw "
    "in side-by-side renders. Real scans are turned −90° about x so both stand upright (Figure 1).",
    "**Colour → grey for everything.** Most real meshes lost their colour (texture) in the Blender export while "
    "all synthetic ones kept it, so colour would have let the model tell synthetic from real.",
    "**Augmentation:** each mesh gives several views, each a new random point sample plus a random turn about "
    "the vertical axis and up to 10° tilt. 10 views per train mesh, 2 per val mesh, 10 per real test scan "
    "(4,748 clouds in total).",
    "**Fingerprint** (`src/embed_clouds.py`, GPU): PointLLM 7B v1.2's Point-BERT encoder, frozen, turns a cloud "
    "into 513 tokens × 384 numbers; their mean is one 384-number fingerprint.",
])
rep.figure("figures/input_check.png", "Figure 1. What the model gets: synthetic (left, two views) and real (right) "
           "clouds, front view. Both stand upright after the z-up → y-up turn. The synthetic piri is a poor, "
           "box-like TripoSR shape; the real piri is a low bench with legs.")
rep.heading("4.2 The classifier head (PyTorch)", level=2)
rep.bullets([
    "Fingerprints are standardised with the **training set's** mean and standard deviation, then applied to "
    "val/test too.",
    "Network: Linear 384→256 → ReLU → Dropout 0.3 → Linear 256→7 (logits), about 100 k trainable weights.",
    "Loss: cross-entropy with **class weights** total / (classes × count), so tubewell (79 meshes) doesn't drown "
    "out thela gari (9).",
    "Optimizer: AdamW, weight decay 1e-4, batch 64, 60 epochs, seeds 0, 1, 2. One head per group.",
    "**Model selection:** keep the epoch with the lowest validation loss. The test set is never used to choose "
    "anything.",
    "**Test:** for each real scan, average the predicted probabilities over its 10 views (test-time augmentation) "
    "and over the 3 seeds (ensemble).",
])
rep.heading("4.3 Runs", level=2)
rep.table(pd.DataFrame([
    {"run": "1", "learning rate": "1e-3", "where": "Kaggle, GPU T4 (fingerprints computed and saved)"},
    {"run": "2", "learning rate": "1e-4", "where": "Kaggle, CPU only, re-using run 1's fingerprints"},
]))
rep.text("Everything else is identical. Run 2 was needed because at 1e-3 both groups learned everything inside "
         "the first epoch, so the convergence comparison couldn't be read.")

# ------------------------------------------------------------------ 5
rep.heading("5. Results")
rep.heading("5.1 Real scans: before vs after", level=2)
rep.table(pd.DataFrame([
    {"group": g, "real scans": len(pred["1e-4"][pred["1e-4"].group == g]),
     "before (PointLLM MCQ)": b, "after, lr 1e-3": score("1e-3", g), "after, lr 1e-4": score("1e-4", g),
     "top-3 (both runs)": f"{int(pred['1e-4'][pred['1e-4'].group == g].in_top_3.sum())}/"
                          f"{len(pred['1e-4'][pred['1e-4'].group == g])}"}
    for g, b in [("near", "0/14"), ("far", "0/8")]]))
rep.figure("figures/before_after.png", "Figure 2. Real scans recognised (top-1), before vs after (lr 1e-4).")
rep.text("Per scan (probabilities averaged over 10 views and 3 seeds):")
a, b = pred["1e-3"], pred["1e-4"]
per_scan = pd.DataFrame({
    "group": b.group, "scan": b.scan.str.replace("_cleaned.ply", "", regex=False), "true": b.true,
    "lr 1e-3": [f"{p} ({c:.0%})" + ("" if ok else " ✗") for p, c, ok in zip(a.predicted, a.confidence, a.correct)],
    "lr 1e-4": [f"{p} ({c:.0%})" + ("" if ok else " ✗") for p, c, ok in zip(b.predicted, b.confidence, b.correct)],
})
rep.table(per_scan)
rep.bullets([
    "**Piri_2 → rehal** in both runs (63–71 %). A piri (low stool) and a rehal (folding book stand) are both "
    "small, low, wooden objects. The synthetic piri meshes are also the weakest (Figure 1).",
    "**Rehal_1 → hurricane_lamp** at lr 1e-4, but with only 35 % confidence: the model was unsure.",
    "Every scan that was missed still had the right class in its top 3.",
])

rep.heading("5.2 Loss curves: near vs far", level=2)
rep.figure("figures/loss_curves_lr1e-4.png", "Figure 3. Run 2 (lr 1e-4). Solid = validation (synthetic, never "
           "trained on), dashed = training. Line = mean of 3 seeds, band = min–max.")
best = {g: hist[hist.group == g].groupby("epoch").val_loss.mean() for g in ["near", "far"]}
rep.bullets([
    "Both start at ≈ 1.95 = ln 7, i.e. guessing among 7 classes, so the start is the same for both groups.",
    "For the first ~3 epochs the curves fall almost together. Then near levels off at about epoch 4 near 0.5, "
    "while far keeps improving to about 0.25.",
    f"The mean validation loss is lowest at epoch {best['near'].idxmin()} for near ({best['near'].min():.2f}) and "
    f"epoch {best['far'].idxmin()} for far ({best['far'].min():.2f}). Afterwards it slowly rises "
    f"(epoch 60: {best['near'].iloc[-1]:.2f} / {best['far'].iloc[-1]:.2f}) while training loss reaches 0. "
    "That's overfitting: the model memorises the training views. The kept checkpoint is the lowest point.",
])
rows = []
for lr in ["1e-3", "1e-4"]:
    for g in ["near", "far"]:
        c = conv[lr][conv[lr].group == g]
        rows.append({"learning rate": lr, "group": g,
                     "epochs to 90 % of the drop": "/".join(str(v) for v in c["epochs_to_90%"]),
                     "lowest val loss": f"{c.lowest_val_loss.min():.2f}–{c.lowest_val_loss.max():.2f}",
                     "best val accuracy": f"{c.best_val_acc.min():.0%}–{c.best_val_acc.max():.0%}"})
rep.text("**Convergence**, defined as the first epoch where validation loss has done 90 % of its total drop "
         "(per seed 0/1/2):")
rep.table(pd.DataFrame(rows))
rep.figure("figures/loss_curves_lr1e-3.png", "Figure 4. Run 1 (lr 1e-3): everything happens in epoch 1 "
           "(≈ 68 training steps), so 'who converges faster' can't be seen at this learning rate.")

rep.heading("5.3 Which classes get confused (synthetic validation)", level=2)
rep.figure("figures/confusion_val.png", "Figure 5. Confusion matrices on the synthetic validation set (lr 1e-4, "
           "seed 0). Rows = true class, columns = prediction; the diagonal is correct.")
rep.bullets([
    "**Near:** hurricane lamp is confused with muura (5) and kula (2). Piri is spread over muura, piri and rehal "
    "(only 2 of 6 right). Muura → patil twice. These are the round or low objects.",
    "**Far:** almost clean. The mistakes go to **van**: rickshaw → van (2), thela gari → van (2). All of these "
    "are wheeled carts. We saw the same vehicle confusion with CLIP when filtering the photos.",
])

# ------------------------------------------------------------------ 6
rep.heading("6. What this means")
rep.bullets([
    "**Synthetic training transfers to real scans.** A head trained only on TripoSR models of strangers' web "
    "photos recognises 18–19 of our 20 real scans, compared with 0/22 for PointLLM out of the box. The frozen "
    "Point-BERT fingerprints already carry enough shape information; PointLLM's language part simply never "
    "learned names for these objects.",
    "**The near-vs-far hypothesis holds only narrowly.** Near reaches its plateau about one epoch earlier, but "
    "partly because it has less to gain. The plateau is at a clearly worse loss and accuracy.",
    "**The stronger finding:** difficulty depends on how alike the classes are **to each other**, not only on how "
    "far they are from what the model knows. Near-OOD vessels form a tight cluster; far-OOD objects are spread "
    "out.",
])

# ------------------------------------------------------------------ 7
rep.heading("7. Checks against cheating (data leakage)")
rep.bullets([
    "Train and val contain only synthetic files, test only real ones. The notebook asserts this and stops "
    "otherwise.",
    "No file appears on both sides: md5 fingerprints are compared in `build_dataset.py` and again in the notebook.",
    "No own photos of the scanned objects went into TripoSR. All near-OOD photo sources are Bing or DuckDuckGo "
    "(manifest column `image_source`).",
    "Model selection uses validation (synthetic) only; the test set is evaluated once at the end.",
    "Standardisation statistics come from the training set only.",
])

# ------------------------------------------------------------------ 8
rep.heading("8. Limitations")
rep.bullets([
    "**Small test set:** 13 near and 7 far scans. One scan moves near by about 8 points and far by about 14.",
    "**Takes, not objects:** files are named `<object>_<take>`, so Thela_Gari_1–5 are probably five scans of the "
    "same cart, Piri_1–4 of one or two stools. The number of different physical objects tested is smaller than "
    "20 (to confirm with the team).",
    "**Far test covers 3 of 7 classes** (thela gari, tubewell, sheel pata). No cleaned real rickshaw, CNG, leguna "
    "or van yet.",
    "**Few unique source photos** for some classes: thela gari 11, piri 13, van 14. Views are augmented copies, "
    "not new objects.",
    "**Synthetic quality varies:** TripoSR guesses the hidden back of each object; some meshes (piri) are rough "
    "blobs.",
    "**Frozen encoder:** only a small head learned. This shows the encoder's fingerprints separate these "
    "classes, not that PointLLM itself can now name them in a conversation. That needs LoRA.",
    "**Two learning rates were tried after seeing run 1.** The test score was not used to choose; the change was "
    "made because the curves were unreadable.",
])

# ------------------------------------------------------------------ 9
rep.heading("9. Problems along the way (and fixes)")
rep.bullets([
    "**Orientation mismatch** (y-up vs z-up) found before training by rendering both; fixed in `finetune_data.py`.",
    "**Silent torch upgrade:** installing PointLLM replaced torch 2.0.1 with torch 2.14 (CUDA 13), because "
    "PointLLM doesn't pin torch. Fixed by naming `torch==2.0.1` in every install, plus a check cell that stops "
    "the run if the version or GPU is wrong.",
    "**Kaggle GPU queue:** background runs waited 15+ minutes; the interactive session (Edit → Run All) got a GPU. "
    "Re-training then ran CPU-only from saved fingerprints, which needs no GPU queue.",
    "**Learning rate 1e-3 too fast** to see convergence; 1e-4 spreads it over about 5 epochs.",
])

# ------------------------------------------------------------------ 10
rep.heading("10. Next steps")
rep.bullets([
    "Clean the scans captured on 28 Nov and add them to the test set, especially a rickshaw, CNG, leguna, van "
    "and the matir jug.",
    "Record which scans are different physical objects, and report accuracy per object as well as per scan.",
    "Next two weeks: LoRA inside PointLLM (so it can name the objects in text), partial unfreezing of "
    "Point-BERT, and a PointNet++/DGCNN baseline.",
    "Optional: Blender-generated variations as a second synthetic source; compare TripoSR-only vs Blender-only "
    "vs both on the real scans.",
])

# ------------------------------------------------------------------ 11
rep.heading("11. Reproduce")
rep.bullets([
    "Dataset: `python src/build_dataset.py` → upload `data/dataset/` as Kaggle dataset `localpoint3d-dataset`.",
    "GPU run: `notebooks/06_finetune_head.ipynb` on Kaggle (GPU T4, internet on, dataset attached), or "
    "`kaggle kernels push -p kaggle/06_finetune_head`.",
    "CPU re-run from saved fingerprints: `python kaggle/cpu_copy.py LEARNING_RATE=1e-4` then "
    "`kaggle kernels push -p kaggle/06_finetune_head_cpu`.",
    "Tables: `results/finetune_head/`. This report: `python reports/2026-11-28_finetune_head/build_report.py`.",
])

# ------------------------------------------------------------------ 12 (update, later on 28 Nov)
CHK = os.path.join(REPO, "results", "finetune_checks")
pred43 = pd.read_csv(f"{RES}/head_test_predictions_lr1e-4_43scans_2026-11-28.csv")
side43 = pd.read_csv(f"{CHK}/real_per_scan_methods_43scans_2026-11-28.csv")
side43["hari"] = side43.scan.str.startswith("Hari")


def wilson(k, n, z=1.96):
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * (p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5 / (1 + z * z / n)
    return f"{k}/{n} ({max(0, c - h):.0%}–{min(1, c + h):.0%})"


side43 = side43[~side43.hari]   # hari is its own class (a plate): not scored
subsets = {"far (17 objects, 5 classes)": side43.group == "far",
           "near (13 objects, 7 classes)": side43.group == "near",
           "all (30 objects)": side43.group.isin(["near", "far"])}
rows = []
for method in ["fingerprint+head", "kNN", "6 shape numbers"]:
    row = {"method": {"fingerprint+head": "fingerprint + head (ours)", "kNN": "fingerprint + kNN, no training",
                      "6 shape numbers": "6 shape numbers + head"}[method]}
    for name, mask in subsets.items():
        part = side43[mask]
        row[name] = wilson(int((part[method] == part.true).sum()), len(part))
    rows.append(row)

rep.heading("12. Update: newly cleaned real scans (test set 20 → 30 objects)")
rep.text("Later on 28 Nov the team cleaned and uploaded new scans: rickshaw 4, van 5, thela gari 1 and hari 13, all "
         "used as test. Matir jug 1 was not used because the class is excluded; matir cup 10 were not used because "
         "there is no class; one empty file was skipped. **Hari is its own class** (a plate) with no synthetic training "
         "data, so the 13 hari scans are not scored. For a short while they were counted as patil; see the last bullet. The team confirmed that **every scan is a different physical "
         "object**, which resolves the 'takes vs objects' caveat in section 8: per scan = per object. Training data and the train/val split are unchanged (checked file by file), so the "
         "synthetic validation results and the convergence numbers are identical to run 2.")
rep.table(pd.DataFrame(rows))
rep.text("Real scans, top-1, with 95 % Wilson ranges. For reference, always answering the most common training class "
         "gets far 1/17 and near 2/13; always answering the most common *test* class (only possible by peeking) gets "
         "far 6/17.")
rep.figure("figures/baselines_real_43scans.png", "Figure 6. Our model vs simpler baselines. Note: this chart was "
           "made while the 13 hari scans still counted as patil, so its near bars include them; the table above "
           "is without hari. Far bars are unaffected.")
miss = pred43[~pred43.correct & ~pred43.scan.str.startswith("Hari")]
hari_calls = pred43[pred43.scan.str.startswith("Hari")].predicted.value_counts()
rep.bullets([
    "**Far-OOD: 16/17, and the new classes work.** Rickshaw 4/4 at 94–97 % confidence, van 4/5. The far test now "
    "covers 5 of 7 classes (no real CNG or leguna yet). Our model's 95 % range (73–99 %) no longer overlaps the "
    "dumb baseline's (26–69 %), so for far-OOD the encoder's advantage over simple shape numbers is now clear.",
    "**Near-OOD: 11/13**, the same answers as before (training unchanged). **All 30: 27/30** (74–97 %) vs "
    "16/30 (36–70 %) for the dumb baseline. All 30 have the right class in the top 3. Mean confidence is 76 % "
    "when right and 47 % when wrong, so low confidence flags the likely mistakes.",
    "Misses outside hari: " + "; ".join(f"{r.scan.replace('_cleaned.ply', '').replace('_Cleaned.ply', '')} → {r.predicted} "
                                         f"({r.confidence:.0%})" for r in miss.itertuples()) + ".",
    "**Hari (not scored):** a hari is a plate (≈ 30 cm wide, 5 cm tall). Forced to pick among the 7 near classes, "
    "the head calls " + ", ".join(f"{n} {c}" for c, n in hari_calls.items()) + "; kNN calls 12/13 kula. A kula is "
    "also a flat round tray, so the model picks the most plate-like class it knows. To recognise hari properly it "
    "needs its own synthetic training class.",
    "Calibration on real scans: still under-confident (ECE 0.17 near, 0.23 far). It gets them right with modest "
    "confidence.",
])

rep.save(HERE)
print("wrote", os.path.join(HERE, "report.md"), "and report.pdf")
