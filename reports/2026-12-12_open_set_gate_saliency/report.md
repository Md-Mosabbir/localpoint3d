# Is it one of ours? Known objects, unseen objects and where the head looks

LocalPoint3D · runs of 11–12 Dec 2026 · notebooks 09 + 10, src/gate_recalibration.py · journal 08

## 1. Summary

- **Question:** our fine-tuned system recognises Bangladeshi objects (27/30 real scans, notebooks 06/07). What does it do with objects it was **not** trained on: everyday objects PointLLM already knows, and objects nobody trained on?
- **Nothing was forgotten.** PointLLM was never changed and still names **10/17** everyday scans. Our head alone would call every one of them a local object (a chair → rickshaw, 71 % sure), so the system needs a gate that asks "is it one of ours?" first.
- **The old gate is safe but far too strict:** it rejects all 17 everyday scans, but also 19 of our 30 local scans, so the system names only **11/30** local scans (the head alone gets 24/30).
- **Fix, on CPU, cross-validated:** use our real local scans as extra references. AUROC **0.96** (old 0.82); system right on **22/30** local scans (20–22, best possible 24) and still **10/17** everyday.
- **But unseen look-alikes slip through:** on 28 held-out unseen scans the new gate rejects **14/28** (old 19/28, only because the old one rejects nearly everything). A wooden bench is let in 3/3 times and called thela gari; hari plates get in 9/13 times and are called kula/patil.
- **PointLLM's own words are often right when the label is missing:** matir cup = "a cup" 20/22, bench = "a bench" 8/12, hari = "a flat, circular disc" (shape words 12/26).
- **Where the head looks (rickshaw):** the hood/canopy matters most, but cutting it out only lowers confidence by 7 points; the head never changes its answer. Removing the important regions first hurts more than random order, a little (0.96 → 0.83 vs random 0.86–0.93 after 4 of 16 regions). Only 2 scans.
- **Correction made today:** the 13 hari scans had been counted as "local" (labelled patil) *and* as unseen. All numbers here leave hari out of "local" (30 scans).

## 2. What we did today, and why

Until now every test asked only "does the head name our objects?". A real user will also point the phone at a chair or at a Bangladeshi object we never trained on. Today's three steps test that (option A: existing scans only, no new scanning):

| step | what | where | question |
|---|---|---|---|
| 1 | notebook 09: known objects | Kaggle GPU T4, run known_objects_2026-12-11_1806 | does the system still recognise everyday objects? |
| 2 | gate recalibration | laptop CPU, src/gate_recalibration.py | can the "is it ours?" line be drawn better on real scans? |
| 3 | notebook 10: unseen objects + saliency | Kaggle GPU T4, run unseen_objects_2026-12-11_1819 | what happens to objects nobody trained on, and where does the head look? |

![Figure 1. The system. A scan becomes a fingerprint; the gate sends it to our head (local names) or to PointLLM (everything else). Today's work is all about the yellow box.](figures/pipeline.png)

*Figure 1. The system. A scan becomes a fingerprint; the gate sends it to our head (local names) or to PointLLM (everything else). Today's work is all about the yellow box.*

## 3. Data

| group | scans | classes | used for |
|---|---|---|---|
| everyday (known) | 17 | chair 8, cup 4, keyboard 3, table 2 | 09; draws the gate line ("not ours" side) |
| local (ours) | 30 | the 14 trained classes (near 13, far 17 scans) | 09; draws the gate line ("ours" side); new gate references |
| unseen | 28 | hari 13, matir cup 11, wooden bench 3, matir jug 1 | 10; held-out test of the gate, never used to draw it |
| saliency | 2 | rickshaw 1, thela gari 1 (from local) | 10; occlusion saliency + point-drop |

- All are real Scaniverse iPhone scans, cleaned in Blender, and every scan is a different physical object, so per scan = per object.
- **Hari:** the fingerprints dataset of 28 Nov still labels the 13 hari scans *patil*, so notebooks 09/10 counted them as local, while notebook 10 also tests them as unseen. The team counts hari as its own class without training data (`src/build_dataset.py`), so here hari is unseen only. Notebook 09's own report says 43 local scans; that number includes hari.
- No real CNG scan exists and no boti has been scanned yet, so neither appears today.

![Figure 2. Notebook 09's input check (everyday scans as the model sees them). The keyboard and table show stray points far from the object; because scaling uses the farthest point, they shrink the object, so the everyday results may be a little pessimistic.](figures/input_check_everyday.png)

*Figure 2. Notebook 09's input check (everyday scans as the model sees them). The keyboard and table show stray points far from the object; because scaling uses the farthest point, they shrink the object, so the everyday results may be a little pessimistic.*

## 4. Notebook 09: known objects

|  | A · PointLLM alone | B · head alone | C · head + gate + PointLLM |
|---|---|---|---|
| everyday objects (17 scans) | 10/17 | 0/17 | 10/17 |
| our local scans (30) | 0/22 in notebooks 03/04 | 24/30 | 11/30 |

- **PointLLM still knows everyday objects:** cup 4/4, chair 5/8, table 1/2, keyboard 0/3. It was never changed, so nothing could be forgotten. Colour helps: 65 % of its answers right in colour vs 41 % in grey.
- **The head alone is useless on a chair**, as expected: it only knows its 14 classes. Chair_01 → rickshaw (71 %), keyboards → rehal (up to 78 %). High confidence does not mean "one of ours".
- **The old gate rejects all 17 everyday scans** (line 0.442; the nearest everyday scan sits at 0.483), so the system keeps PointLLM's 10/17.
- **Cost:** the same gate rejects 19 of our 30 local scans. Real scans sit farther from the synthetic training clouds than those clouds sit from each other, so a line drawn on synthetic data is too strict for real ones.

## 5. Recalibrating the gate (CPU, cross-validated)

`src/gate_recalibration.py` re-uses notebook 09's saved fingerprints (no GPU, no new runs). It compares five gate scores on the 47 real scans (30 local + 17 everyday) with **5-fold cross-validation repeated 20 times**: a scan is only ever judged by a line (and references) drawn without it. Sanity check: the recomputed notebook 09 distances match its table exactly.

![Figure 3. The check. Local + everyday scans are split into 5 folds; each fold is scored by a gate built on the other 4. The 28 unseen scans stay out until the very end.](figures/gate_cv.png)

*Figure 3. The check. Local + everyday scans are split into 5 folds; each fold is scored by a gate built on the other 4. The 28 unseen scans stay out until the very end.*

| gate score | AUROC | local kept (of 30) | everyday rejected (of 17) | system right, local | system right, everyday |
|---|---|---|---|---|---|
| notebook 09 as run (line 0.442) | 0.82 | 11 | 17 | 11 | 10 |
| same score, line redrawn on real scans | 0.82 | 21 (16–26) | 9 (7–11) | 17.5 (13–20) | 5 (3–7) |
| nearest synthetic neighbour (1-NN) | 0.83 | 29 (24–29) | 9 (9–10) | 23 (19–23) | 5 (5–6) |
| Mahalanobis to class centres | 0.83 | 24.5 (20–29) | 9.5 (9–11) | 21 (18–24) | 3.5 (3–5) |
| head confidence (MSP) | 0.82 | 23 (16–25) | 11 (10–13) | 20 (14–22) | 6.5 (6–8) |
| **real local scans as extra references** | 0.963 (0.945–0.967) | 27 (24–27) | 17 (15–17) | 22 (20–22) | 10 (9–10) |
| best possible (head / PointLLM right) |  |  |  | 24 | 10 |

Median over 20 repeats (lowest–highest). AUROC = chance that a random local scan gets a lower "not ours" score than a random everyday scan (0.5 = useless, 1 = perfect).

![Figure 4. ROC curves (out-of-fold scores). Only the real-reference score bends towards the top-left corner.](figures/gate_roc.png)

*Figure 4. ROC curves (out-of-fold scores). Only the real-reference score bends towards the top-left corner.*

- **Only redrawing the line doesn't help.** With any synthetic-only score, local and everyday scans overlap, so a better line just trades one for the other (e.g. 17.5 local + 5 everyday right instead of 11 + 10).
- **What works is adding our real local scans to the gate's references.** A new real scan of a class we know lands near our other real scans of that class, even if it sits far from the synthetic clouds.
- The gain comes from classes with several real scans (thela gari kept 0.32 → 1.00 of the time, van 0.68 → 1.00). Hurricane lamp and sheel pata have one real scan each, so they have no real neighbour and are still rejected.
- Per fold (≈ 6 local + 3–4 everyday scans) the system gets 50–100 % of local scans right (10th–90th percentile, median 67 %): single folds are too small to quote alone. Final line on all 47 scans: 0.428.

## 6. Notebook 10: unseen objects

![Figure 5. The trade-off in one picture. The new gate doubles the local scans answered right and keeps everyday at 10/17, but flags fewer unseen scans as "not ours".](figures/gate_tradeoff.png)

*Figure 5. The trade-off in one picture. The new gate doubles the local scans answered right and keeps everyday at 10/17, but flags fewer unseen scans as "not ours".*

![Figure 6. Per unseen object. The matir cup is caught by both gates; the wooden bench and the jug are never caught by the new one.](figures/unseen_rejected.png)

*Figure 6. Per unseen object. The matir cup is caught by both gates; the wooden bench and the jug are never caught by the new one.*

![Figure 7. Per unseen object: PointLLM's words, the head's forced pick and both gates.](figures/unseen_table.png)

*Figure 7. Per unseen object: PointLLM's words, the head's forced pick and both gates.*

- **The head always forces an unseen object into one of its classes** (28/28, by design) and is at least 50 % sure on 17/28. The picks follow shape: hari (a plate) → kula 7, patil 4, sheel pata 2; wooden bench (a platform on legs) → thela gari 3/3; matir jug → bodna (96 %).
- **The old gate's 19/28 is not a strength**: it also rejects 19 of our own 30 scans. As a ranking (AUROC, unseen vs our local scans) the new score is clearly better: **0.80** vs 0.55 (old) and 0.72 (head confidence).
- Per object (new score, AUROC vs local): matir cup 0.93, hari 0.85, matir jug 0.57, **wooden bench 0.23**. The bench looks *more* like our thela gari scans than our own scans look like their classes, so no line can catch it without also rejecting our scans.
- **PointLLM, asked directly, is often sensible:** matir cup "a cup shaped like a mug" (20/22) "used for drinking" (16/22); bench "a bench" (8/12 what + describe answers) "used for seating" (6/6); hari "a flat, circular disc" (shape 12/26, named 1/26). It fails on the jug ("a cartoon-style ornament").
- Notebook 10's automatic verdict only matches names, so it scores every "use" answer and the bench's "bench" as wrong (its word list had only "wooden benched"). The counts above were read by hand.

## 7. Where does the head look? Saliency and point-drop

**Occlusion saliency:** the scan is cut into 16 regions; each region is removed in turn and we measure how much the head's confidence in its answer drops. Red = removing it hurts (the head relies on it). **Point-drop test** (Zheng et al. 2019): remove regions one by one, most important first, and compare with random orders. If the map is meaningful, important-first should hurt more.

![Figure 8. Rickshaw (head: rickshaw, 0.96). 15 of 16 regions lower the confidence; the largest drop is the hood/canopy (−0.074).](figures/saliency_rickshaw.png)

*Figure 8. Rickshaw (head: rickshaw, 0.96). 15 of 16 regions lower the confidence; the largest drop is the hood/canopy (−0.074).*

![Figure 9. Point-drop: confidence as regions are removed, important first vs 3 random orders.](figures/point_drop.png)

*Figure 9. Point-drop: confidence as regions are removed, important first vs 3 random orders.*

- **Rickshaw:** the head relies on real parts (hood/canopy most, not scan edges or specks), but the biggest single region only lowers the confidence by 7 points. It spreads its evidence over the whole shape.
- **Thela gari:** the head says **rehal** (0.88), which is wrong. Only 5 of 16 regions lower it (largest −0.020); cutting most regions *raises* it. This map explains a wrong answer and is at noise level, so we don't show it as "where it looks". In the side view the platform is tilted, which may be why a slanted book stand wins.
- **Point-drop:** important-first is below all random orders at steps 1–4 (rickshaw) and 2–4 (thela gari). After 4 of 16 regions: rickshaw 0.96 → 0.83 (random 0.86–0.93), thela gari 0.88 → 0.82 (random 0.845–0.906). The direction matches Zheng et al.; the size is small and 2 scans × 3 random orders is far too few for a test. The head never changes its answer.
- No CNG saliency: there is no real CNG scan.

![Figure 10. Thela gari (head: rehal, wrong). Notebook 10's own figure, kept here for honesty; not for the slides.](figures/saliency_thela_gari.png)

*Figure 10. Thela gari (head: rehal, wrong). Notebook 10's own figure, kept here for honesty; not for the slides.*

## 8. What this means

- **Fine-tuning added local objects without breaking everyday ones**, because PointLLM itself was never changed and the gate keeps everyday objects away from the head.
- **The gate is the weak link, and it is fixable.** The old one was drawn on synthetic data and turned away most of our real scans. Using real scans as references lifts the system from 11/30 to 22/30 local, close to the head's own 24/30, with no new GPU run.
- **A gate is only as good as its "not ours" examples.** We drew the line with 4 everyday classes (chair, cup, keyboard, table). It now rejects those, but unseen objects that look like a local class (bench ≈ thela gari, plate ≈ kula) still get in. More kinds of "not ours" scans, especially look-alikes, matter more than more scans of the same kind.
- **PointLLM is a useful fallback:** when it lacks the name it often still gives the right kind of object or shape.

## 9. Limitations

- Small sets: 30 local, 17 everyday (4 classes, one scanning session), 28 unseen (4 classes; one jug, three benches), 2 saliency scans.
- The new gate's score was chosen as the best of five on the same 47 scans. Its lead (0.96 vs ≤ 0.835) is far bigger than the repeat-to-repeat spread, so it is unlikely to be luck, but the exact 0.96 is optimistic. The 14/28 on unseen objects is the clean test.
- The real-reference gate only helps classes with real scans; a new local class needs a few real scans before the gate trusts it.
- Notebooks 09/10 and the web app still use the **old** gate. The new one exists only in `src/gate_recalibration.py`.
- Stray points in some everyday scans (keyboard, table) may lower PointLLM's everyday score.
- Unseen fingerprints come from notebook 10's encoder run, the calibration ones from notebooks 06/09; the encoder is a little random (farthest-point sampling starts at a random point).

## 10. Problems along the way (and fixes)

- **Hari counted twice** (local as patil, and unseen). Found when the unseen results came in; the gate was re-run without hari, and the earlier journal entry is marked superseded (its 43-scan numbers mix in hari).
- **Name-only auto-scoring** in notebook 10 counts sensible answers as wrong ("bench", every "use" answer). Read by hand here; adding "bench" to `data/unseen_objects.csv` would fix the bench.
- **Kaggle account:** the private datasets belong to mosabbir76, so both GPU runs were made from that account.

## 11. Next steps (before the demo on Sun 13 Dec)

- Scan **boti** (2–3 different ones) and 2–3 more unseen classes, preferring look-alikes of our classes (flat or platform-shaped things, like the bench); then a few new everyday classes (bucket, bowl, stool, …).
- Notebooks 09/10 option B: leave hari out of "local" (2-line change in the generators); saliency on rickshaw + van (local) and boti (unseen), 5 random orders.
- Re-run `src/gate_recalibration.py` with the new unseen scans as a third group: some unseen classes help draw the line, the others only test it.
- If time: put the new gate's answer into the web app.

## 12. Reproduce

- Notebooks: `notebooks/make_09_known_objects.py`, `notebooks/make_10_unseen_objects.py` → Kaggle GPU (see `kaggle/README.md`). Outputs: `results/known_objects/`, `results/unseen_objects/` (the `.npz` fingerprints stay out of git).
- Gate: `uv run --no-project --with numpy,pandas,matplotlib,scikit-learn python src/gate_recalibration.py --fingerprints <fingerprints-run1> --known <notebook 09 folder> --unseen <notebook 10 folder>` → `results/gate_recalibration/`.
- Slide figures: `src/slides_open_set.py` → `presentation/figures/`. This report: `uv run --no-project --with numpy,pandas,matplotlib,reportlab python reports/2026-12-12_open_set_gate_saliency/build_report.py`.
