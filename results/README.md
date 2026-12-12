# Results

Every table we keep. Scans are on Google Drive, never here. Each folder's numbers are explained in the report linked next to it.

## `pointllm_open_questions/`: PointLLM answers in its own words

One row per answer, with a `correct` column scored by hand.

| File | What | Report |
|---|---|---|
| `pointllm_2026-10-18_baseline.csv` | 17 raw everyday scans, 3 questions (51 answers) | [18 Oct](../reports/2026-10-18_pointllm_baseline.md) |
| `original_grey_floor_kept.csv` | raw scans, colour vs grey, floor kept | [21 Oct](../reports/2026-10-21_colour_and_floor_test.md) |
| `original_grey_floor_removed.csv` | the same with automatic floor removal | [21 Oct](../reports/2026-10-21_colour_and_floor_test.md) |
| `pointllm_cleaned_2026-10-23.csv` | 17 hand-cleaned everyday scans, colour and grey, 3 seeds (306 answers) | [23 Oct](../reports/2026-10-23_cleaned_scans.md) |
| `pointllm_local_objects_2026-10-25.csv` | 10 Bangladeshi scans, colour and grey, 3 seeds (180 answers) | [25 Oct](../reports/2026-10-25_local_objects.md) |

## `pointllm_multiple_choice/`: PointLLM picks one of 4 answers (notebook 03)

These were scored by likelihood, in grey, with blind inputs (ball, noise, other object). Report: [1 Nov](../reports/2026-11-01_near_ood_mcq.md).

| File | What |
|---|---|
| `pointllm_mcq_near_ood_2026-10-31.csv` | **raw scores**, run 1 (long correct answers): one row per input × seed × answer |
| `pointllm_mcq_near_ood_short_options_2026-10-31.csv` | **raw scores**, run 2 (short correct answers) |
| `pointllm_mcq_near_ood_2026-10-31_summary.csv` | % correct for real scans and blind inputs, with p-values (run 2 was identical, so only this one is kept) |
| `pointllm_mcq_near_ood_2026-10-31_per_scan.csv` | each scan's pick, how many seeds agreed, and what the blind inputs got (identical in run 2) |
| `…_calibrated.csv` (one per run) | each answer's score compared with the ball/noise average. These differ between the runs |
| `pointllm_mcq_near_ood_2026-10-31_ood.csv` | shape-fingerprint distance of every scan to the everyday scans (the same for both runs) |
| `pointllm_mcq_near_ood_2026-10-31_training_words.csv` | how often each word appears in PointLLM's training captions |

The summary, per-scan and calibrated tables can be re-made from the raw scores: `python reports/build/mcq_reanalyse.py <raw csv> data/mcq_options.csv <out prefix>`. Run 1 needs the options it used (git history of `data/mcq_options.csv`, commit 0330aa5).

## `pointllm_far_ood/`: everyday vs near-OOD vs far-OOD (notebook 04)

Report with all charts: [7 Nov](../reports/2026-11-07_far_ood/report.md) ([PDF](../reports/2026-11-07_far_ood/report.pdf)). Reading: [journal 05](../journal/05_near_ood_mcq.md).

Run `far_ood_2026-11-07_1947`. Thela gari was counted as far-OOD in this run; journal 05 has the numbers regrouped with it as near-OOD.

| File | What |
|---|---|
| `mcq_scores.csv` | **raw scores**, multiple choice: one row per input × seed × option (3 seeds, ball and noise included) |
| `mcq_summary.csv`, `mcq_per_scan.csv` | % correct per group with p-values; each scan's pick and seed agreement |
| `all_labels_scores.csv` | **raw scores**, every scan × all 39 labels (seed 0), plain and calibrated |
| `all_labels_predictions_plain.csv` / `_calibrated.csv` | best label and top 3 per scan |
| `all_labels_accuracy.csv` | top-1 / top-3 per group |
| `confusion_matrix_plain.csv` / `_calibrated.csv` | true object × predicted label (show the plain one) |
| `confidence.csv`, `confidence_by_group.csv` | share of the best label per scan (low = unsure) |
| `ood_distance.csv`, `ood_distance_by_group.csv` | fingerprint distance to the 3 nearest everyday scans |
| `training_words.csv` | training-caption counts for the object names |

## `clip/`: MetaCLIP on pictures rendered from the scans (Shahedul, 1 Nov)

| File | Original name | What |
|---|---|---|
| `metaclip_4_labels_3_runs.xlsx` | MetaCLIP results 3 | 4 English labels per object, 3 runs with shuffled order |
| `metaclip_4_labels_3_runs_chart.jpg` | 3 Run results combined bar sheet | chart of the file above |
| `metaclip_5_labels_with_description.xlsx` | English Named Bangla Object results | + a descriptive label ("folding book rest", …) |
| `metaclip_plus_local_name_latin.xlsx` | Bangla Named in english results | + the local name in English letters ("bodna") |
| `metaclip_plus_local_name_bangla_script.xlsx` | Bangla Letters used results | + the local name in Bangla script |

Reading: [journal 04](../journal/04_clip_zero_shot.md).

## `rgb2point/`: can RGB2Point turn web photos of our objects into point clouds? (journal 06)

| File | What |
|---|---|
| `chamfer_within_vs_between_2026-11-17.csv` | first test, 20 photos per object: average Chamfer within vs between objects |
| `within_vs_between_all_2026-11-17.csv` | the same on up to 40 photos per object, plus chair/airplane control |
| `two_class_1nn_2026-11-17.csv` | every pair of objects: how often the nearest cloud is the same object |
| `nine_class_1nn_confusion_2026-11-17.csv` | all 9 objects at once: true object × object of nearest cloud |
| `shortcut_checks_2026-11-17.csv` | near-copy photos and plain-thumbnail checks |
| `summary_2026-11-17.csv` | headline numbers. Report: [17 Nov](../reports/2026-11-17_rgb2point_web_images/report.md) |

## `triposr/`: TripoSR web photos → meshes → 8,192-point clouds (journal 06)

| File | What |
|---|---|
| `triposr_batch_per_image_2026-11-21.csv` | one row per photo, parsed from the notebook's batch log: time, mesh size, watertight, mean colour, point spacing, status |
| `triposr_batch_per_object_2026-11-21.csv` | the same per object. Report: [21 Nov](../reports/2026-11-21_triposr_web_images/report.md) |

## `finetune_head/`: classifier head on frozen PointLLM fingerprints (notebook 06, journal 07)

| File | What |
|---|---|
| `head_history_lr{1e-3,1e-4}_2026-11-28.csv` | train/val loss and accuracy per epoch, per group (near/far) and seed |
| `head_convergence_lr*_2026-11-28.csv` | epochs to 90 % of the val-loss drop, lowest val loss, best val accuracy |
| `head_test_predictions_lr*_2026-11-28.csv` | one row per real test scan: true, predicted, confidence, top-3 |
| `head_summary_lr*_2026-11-28.json` | settings + headline numbers |
| `loss_curves_lr1e-4_2026-11-28.png`, `before_after_lr1e-4_2026-11-28.png` | the two presentation charts |
| `confusion_val_lr1e-3_2026-11-28.png`, `before_after_lr1e-3_2026-11-28.png` | the same charts for the lr 1e-3 run (validation confusion matrix, before/after) |
| `loss_curves_lr1e-4_43scans_2026-11-28.png` | loss curves of the 43-scan re-run |
| `cloud_info_43scans_2026-11-28.csv` | every input cloud of that run: file, group, class, split, synthetic/real, view number |
| `head_*_lr1e-4_43scans_2026-11-28.*` | the same run repeated after adding 23 newly cleaned real scans (test set 20 → 43; training unchanged) |

## `finetune_checks/`: honesty checks for the fine-tuned head (notebook 07, journal 07)

| File | What |
|---|---|
| `real_baselines_2026-11-28.csv` | real-scan top-1 per method (fingerprint head, kNN, shape histograms, 6 shape numbers, majority), per scan and per object, with 95 % Wilson ranges |
| `real_per_scan_methods_2026-11-28.csv` | each real scan's answer from the head, kNN and the 6-number baseline |
| `val_overall_metrics_2026-11-28.csv`, `val_per_class_metrics_2026-11-28.csv` | synthetic validation: accuracy, balanced accuracy, macro-F1; precision/recall/F1 per class |
| `calibration_ece_2026-11-28.csv` | expected calibration error, validation and real test |
| `baselines_real_2026-11-28.png`, `calibration_2026-11-28.png` | the two charts |
| `checks_summary_2026-11-28.json`, `checks_summary_43scans_2026-11-28.json` | settings + headline numbers of each checks run |
| `*_43scans_2026-11-28.*` | the same checks on the 43-scan test set (rickshaw, van, hari added) |

The trained heads (`heads.pt`) stay out of git (weights): Kaggle run output and `results/kaggle_finetune_checks/`.

## `known_objects/`: does the fine-tuned system still know chairs? (notebook 09, journal 08)

Run `known_objects_2026-12-11_1806`: the 17 cleaned everyday scans (chair 8, cup 4, keyboard 3, table 2) + the 43 real local scans.

| File | What |
|---|---|
| `summary_table.csv`, `summary.json` | headline table (PointLLM alone / head alone / head + gate), gate threshold, AUROCs |
| `known_per_scan.csv` | each everyday scan: head's forced pick and top 3, gate distance and verdict, PointLLM right or not |
| `local_per_scan.csv` | the same for the 43 local scans (head right, system right) |
| `pointllm_answers.csv`, `pointllm_per_class.csv` | PointLLM's answers (colour and grey, 2 seeds) and % right per class |
| `known_cloud_info.csv` | every input cloud of the run |
| `figures/known_vs_local.png` | the slide chart: share recognised, known vs local, for A / B / C |
| `figures/gate_vs_confidence.png` | gate distance vs head confidence, both groups |
| `figures/input_check.png` | "look before you run" picture of the scans |

The fingerprints (`known_fingerprints.npz`) stay on Kaggle. Note: the 43 local scans include 13 hari scans that the
fingerprints dataset labels **patil**; the team counts hari as its own, unscored class. Without them: 30 local scans,
head 24/30, gate keeps 11, system 11/30 (journal 08).

## `unseen_objects/`: objects nobody taught the system + saliency (notebook 10, journal 08)

Run `unseen_objects_2026-12-11_1819` (option A: no new scans). Unseen = the dataset's real scans of classes the head
never learned (hari 13, matir cup 11, wooden bench 3, matir jug 1) plus the 17 everyday scans again. Saliency ran on
one rickshaw and one thela gari (no real CNG scan exists).

| File | What |
|---|---|
| `unseen_per_scan.csv` | each unseen scan: head's forced pick + top 3, gate distance and verdict (old gate), nearest training mesh |
| `pointllm_answers.csv` | PointLLM's answers (what / describe / use, 2 seeds) with an automatic named / shape / wrong verdict |
| `pointllm_verdicts.csv` | verdict counts per class. The verdict only matches object names, so "use" answers always count as wrong and "bench" was missed for the wooden bench |
| `saliency_drops.csv` | per saliency scan: head's class and confidence, confidence drop when each of 16 regions is cut out |
| `point_drop_curves.csv` | confidence after removing 1–4 regions, important-first vs 3 random orders |
| `summary.json` | settings and headline counts (its AUROCs count the 13 hari scans on both sides; see journal 08) |
| `unseen_cloud_info.csv` | every input cloud of the run |
| `figures/saliency_*.png` | scan, importance map front + side, point-drop curve |
| `figures/input_check.png` | "look before you run" picture |

Not committed: `unseen_fingerprints.npz` (848 KB) and `drop_fingerprints.npz` (148 KB), the encoder outputs. They are
in the Kaggle run's output and in the team's local `Result/` folder.

Slide versions of the strongest figures: `presentation/figures/slide_*.png` (made by `src/slides_open_set.py` from the
files above).

## `gate_recalibration/`: the "is it ours?" gate, recalibrated on real scans (journal 08, 12 Dec)

Made on CPU by `src/gate_recalibration.py` from notebook 09's tables + fingerprints (the `.npz` files stay out of git).
5-fold cross-validation over 47 real scans (30 local, 17 everyday; hari left out of "ours"), repeated 20 times, then a
held-out test on notebook 10's 28 unseen scans.

| File | What |
|---|---|
| `summary.csv` | per score and group: AUROC, scans routed right, full system right (median, lowest and highest repeat), per-fold range |
| `notebook09_line.csv` | the same counts for notebook 09's original line (set on synthetic data) |
| `folds.csv` | every fold of every repeat: the line drawn and the counts |
| `scores_per_scan.csv` | each scan's value for the four scores that need no fitting |
| `kept_per_scan.csv`, `kept_per_object.csv` | how often each scan / object was judged "ours" out of fold |
| `unseen_heldout_per_scan.csv`, `unseen_heldout_by_object.csv` | held-out unseen scans rejected by each gate (lines drawn on all 47 calibration scans) |
| `settings.json` | folds, repeats, k, old line, chosen score, final lines |
| `figures/gate_roc.png` | ROC curves of the old score, head confidence and the chosen score |
| `figures/system_before_after.png` | full-system accuracy per group, old line vs recalibrated, with the "best possible" line |

## `embedding_map/`: map of the shape fingerprints (CPU, 12 Dec)

Made on the laptop by `src/embedding_map.py` (no GPU, no torch, a minute or two) from the same three inputs as the gate
recalibration. The `.npz` files stay out of git; give their folders on the command line:

```bash
uv run --no-project --with numpy,pandas,matplotlib,scikit-learn,umap-learn,adjustText python src/embedding_map.py \
    --fingerprints <localpoint3d-fingerprints-run1 folder> \
    --known <notebook 09 run folder with known_fingerprints.npz> \
    --unseen <notebook 10 run folder with unseen_fingerprints.npz>
```
Output goes to `results/embedding_map/` (change with `--out`). Hari counts as unseen, never local; matir_jug's synthetic
meshes are left out (the head never learned it). `--unseen-classes wooden_benched,hari` keeps only some unseen classes.
One point per scan or mesh (its views averaged). UMAP and t-SNE use the same seed and only draw the picture: **every
number is measured in the full 384-number fingerprint** (standardised, cosine distance), never on the 2D map.

| File | What |
|---|---|
| `class_gap.csv` | per local class: mean distance synthetic↔synthetic, real↔synthetic (same class, other classes), real↔real, ratio, and how many real scans have a synthetic mesh of their own class as nearest |
| `group_distances.csv` | per group (synthetic, local, everyday, unseen): distance to the nearest synthetic training mesh |
| `unseen_nearest.csv`, `unseen_nearest_by_class.csv` | each unseen scan's nearest local class by class centre (synthetic, real) and by its 5 nearest neighbours, next to notebook 10's head pick |
| `map_points.csv` | 2D positions (UMAP and t-SNE) of every point, to redraw the maps |
| `summary.json` | counts and the headline numbers above |
| `figures/{umap,tsne}_by_{group,class}.png` | the four maps |
| `figures/slide_embedding_map.png`, `figures/slide_real_vs_synthetic.png` | 16:9 slide versions (warm white, large text) |

## Adding new results

- Put new files in the matching folder (or a new one) and add a row here.
- Name files `<model>_<test>_<date>.csv`, no spaces.
- Raw CSVs straight from Colab can stay on Drive; keep only what a report uses.

## `demo_answers/`: what the demo app shows (notebook 08)

`demo_answers.csv`: one row per real scan (Scan 01–30 as numbered in the app): our prediction, confidence, top 3, and PointLLM's answers alone and with our recognition. Text only; the point clouds stay out of git.
