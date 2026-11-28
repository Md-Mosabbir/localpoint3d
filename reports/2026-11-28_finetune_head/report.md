# Fine-tuning a classifier head: can PointLLM's 3D encoder learn Bangladeshi objects?

LocalPoint3D · runs of 28 Nov 2026 · notebook 06 · journal 07

## 1. Summary

- **Question:** after training only on synthetic 3D models made from web photos, does a model recognise our **real** iPhone scans of Bangladeshi objects? And does it learn near-OOD objects faster than far-OOD ones?
- **Real scans, before → after:** near-OOD 0/14 → **12/13** (lr 1e-3) / **11/13** (lr 1e-4); far-OOD 0/8 → **7/7** / **7/7**. 'Before' = PointLLM out of the box, multiple choice (notebooks 03/04). Guessing among 7 classes ≈ 14 %.
- The right class was in the **top 3 for all 20 real scans** in both runs.
- **Near vs far convergence** (lr 1e-4): near reaches 90 % of its validation-loss drop in **4 epochs**, far in **5** (same in all 3 seeds). But near levels off much **worse**: lowest val loss ≈ 0.5 vs 0.25, val accuracy ≈ 88 % vs 96 %.
- **Main interpretation:** the far-OOD classes look nothing like each other (tubewell, rickshaw, cart, leaf), so they are easy to separate. Most near-OOD classes are round pots and vessels that look like **each other**. 'Near' = close to known objects, and also close to one another.
- **Update (section 12):** with newly cleaned scans the test set grew to **30 different objects**: far-OOD **16/17** (new: rickshaw 4/4, van 4/5), near-OOD **11/13**, **27/30 overall** (95 % range 74–97 %). Simple shape numbers reach only 16/30. Hari plates are their own class without training data, so they are not scored.
- **Caveats:** only the head was trained (the encoder is frozen); far still lacks real CNG and leguna; near has only 13 test objects.

## 2. Why this experiment

In notebooks 03 and 04, PointLLM 7B v1.2 recognised 18 of 20 everyday objects in multiple choice but **0 of 22** Bangladeshi objects. The next goal set for the project: fine-tune on synthetic data, keep our own scans out of training, and compare the loss curves of near-OOD and far-OOD objects (expected: near converges faster).

**Why only a head?** Fully fine-tuning PointLLM means training all ~7 billion weights, which needs ≈ 85+ GB of GPU memory (weights 14 GB + gradients 14 GB + Adam optimizer state ≈ 56 GB). Kaggle's free T4 has 16 GB. So we freeze PointLLM's 3D encoder (Point-BERT) and train a small classifier on what it outputs. This is the classic first step of transfer learning. LoRA, which trains small add-on matrices inside PointLLM, is planned for the next two weeks.

## 3. Data

**Training data = synthetic.** Web photos (Bing, DuckDuckGo) → TripoSR (single photo → 3D mesh) → meshes cleaned by hand in Blender (backgrounds and floor removed). All 2,250 near-OOD photos are web photos; none are our own photos of the scanned objects. **Test data = real.** Our own Scaniverse iPhone scans, cleaned in Blender. Today's newly captured scans are not cleaned yet and are not included.

`src/build_dataset.py` sorted the Drive downloads into `data/dataset/` with one `manifest.csv`. Only files with 'cleaned' in the name count. 17 exact copies and 10 .obj doubles of .ply scans were dropped. Synthetic files are split 80/20 into train/val per class with a fixed seed. matir_jug was left out because it has no real scan to test on, which leaves 7 classes in each group.

| group | class | train meshes | val meshes | real test scans |
|---|---|---|---|---|
| far | cng | 41 | 10 | 0 |
| far | leguna | 21 | 5 | 0 |
| far | rickshaw | 27 | 7 | 4 |
| far | sheel_pata | 18 | 5 | 1 |
| far | thela_gari | 9 | 2 | 6 |
| far | tubewell | 79 | 20 | 1 |
| far | van | 11 | 3 | 5 |
| near | bodna | 53 | 13 | 2 |
| near | hurricane_lamp | 36 | 9 | 1 |
| near | kula | 22 | 5 | 2 |
| near | muura | 48 | 12 | 1 |
| near | patil | 16 | 4 | 2 |
| near | piri | 10 | 3 | 4 |
| near | rehal | 42 | 11 | 1 |

Each training mesh comes from one web photo, so one photo never sits in both train and val.

## 4. Method

### 4.1 From mesh to fingerprint

- **Point clouds** (`src/finetune_data.py`): 8,192 random points on each mesh surface (bigger triangles get more points), centred and scaled into the unit sphere, which is PointLLM's input format.
- **Orientation:** TripoSR meshes stand on the y-axis and our Blender-exported scans on the z-axis, which we saw in side-by-side renders. Real scans are turned −90° about x so both stand upright (Figure 1).
- **Colour → grey for everything.** Most real meshes lost their colour (texture) in the Blender export while all synthetic ones kept it, so colour would have let the model tell synthetic from real.
- **Augmentation:** each mesh gives several views, each a new random point sample plus a random turn about the vertical axis and up to 10° tilt. 10 views per train mesh, 2 per val mesh, 10 per real test scan (4,748 clouds in total).
- **Fingerprint** (`src/embed_clouds.py`, GPU): PointLLM 7B v1.2's Point-BERT encoder, frozen, turns a cloud into 513 tokens × 384 numbers; their mean is one 384-number fingerprint.

![Figure 1. What the model gets: synthetic (left, two views) and real (right) clouds, front view. Both stand upright after the z-up → y-up turn. The synthetic piri is a poor, box-like TripoSR shape; the real piri is a low bench with legs.](figures/input_check.png)

*Figure 1. What the model gets: synthetic (left, two views) and real (right) clouds, front view. Both stand upright after the z-up → y-up turn. The synthetic piri is a poor, box-like TripoSR shape; the real piri is a low bench with legs.*

### 4.2 The classifier head (PyTorch)

- Fingerprints are standardised with the **training set's** mean and standard deviation, then applied to val/test too.
- Network: Linear 384→256 → ReLU → Dropout 0.3 → Linear 256→7 (logits), about 100 k trainable weights.
- Loss: cross-entropy with **class weights** total / (classes × count), so tubewell (79 meshes) doesn't drown out thela gari (9).
- Optimizer: AdamW, weight decay 1e-4, batch 64, 60 epochs, seeds 0, 1, 2. One head per group.
- **Model selection:** keep the epoch with the lowest validation loss. The test set is never used to choose anything.
- **Test:** for each real scan, average the predicted probabilities over its 10 views (test-time augmentation) and over the 3 seeds (ensemble).

### 4.3 Runs

| run | learning rate | where |
|---|---|---|
| 1 | 1e-3 | Kaggle, GPU T4 (fingerprints computed and saved) |
| 2 | 1e-4 | Kaggle, CPU only, re-using run 1's fingerprints |

Everything else is identical. Run 2 was needed because at 1e-3 both groups learned everything inside the first epoch, so the convergence comparison couldn't be read.

## 5. Results

### 5.1 Real scans: before vs after

| group | real scans | before (PointLLM MCQ) | after, lr 1e-3 | after, lr 1e-4 | top-3 (both runs) |
|---|---|---|---|---|---|
| near | 13 | 0/14 | 12/13 | 11/13 | 13/13 |
| far | 7 | 0/8 | 7/7 | 7/7 | 7/7 |

![Figure 2. Real scans recognised (top-1), before vs after (lr 1e-4).](figures/before_after.png)

*Figure 2. Real scans recognised (top-1), before vs after (lr 1e-4).*

Per scan (probabilities averaged over 10 views and 3 seeds):

| group | scan | true | lr 1e-3 | lr 1e-4 |
|---|---|---|---|---|
| near | Bodna_1 | bodna | bodna (57%) | bodna (61%) |
| near | Bodna_2 | bodna | bodna (61%) | bodna (67%) |
| near | Hurricane_Lamp_1 | hurricane_lamp | hurricane_lamp (92%) | hurricane_lamp (77%) |
| near | Kula_1 | kula | kula (99%) | kula (95%) |
| near | Kula_2 | kula | kula (99%) | kula (93%) |
| near | Muura_1 | muura | muura (84%) | muura (60%) |
| near | Patil_1 | patil | patil (99%) | patil (94%) |
| near | Patil_2 | patil | patil (100%) | patil (97%) |
| near | Piri_1 | piri | piri (74%) | piri (64%) |
| near | Piri_2 | piri | rehal (71%) ✗ | rehal (63%) ✗ |
| near | Piri_3 | piri | piri (72%) | piri (64%) |
| near | Piri_4 | piri | piri (100%) | piri (98%) |
| near | Rehal_1 | rehal | rehal (42%) | hurricane_lamp (35%) ✗ |
| far | Sheel_Pata_1 | sheel_pata | sheel_pata (91%) | sheel_pata (87%) |
| far | Thela_Gari_1 | thela_gari | thela_gari (89%) | thela_gari (84%) |
| far | Thela_Gari_2 | thela_gari | thela_gari (78%) | thela_gari (67%) |
| far | Thela_Gari_3 | thela_gari | thela_gari (74%) | thela_gari (67%) |
| far | Thela_Gari_4 | thela_gari | thela_gari (80%) | thela_gari (71%) |
| far | Thela_Gari_5 | thela_gari | thela_gari (59%) | thela_gari (51%) |
| far | Tubewell_1 | tubewell | tubewell (99%) | tubewell (98%) |

- **Piri_2 → rehal** in both runs (63–71 %). A piri (low stool) and a rehal (folding book stand) are both small, low, wooden objects. The synthetic piri meshes are also the weakest (Figure 1).
- **Rehal_1 → hurricane_lamp** at lr 1e-4, but with only 35 % confidence: the model was unsure.
- Every scan that was missed still had the right class in its top 3.

### 5.2 Loss curves: near vs far

![Figure 3. Run 2 (lr 1e-4). Solid = validation (synthetic, never trained on), dashed = training. Line = mean of 3 seeds, band = min–max.](figures/loss_curves_lr1e-4.png)

*Figure 3. Run 2 (lr 1e-4). Solid = validation (synthetic, never trained on), dashed = training. Line = mean of 3 seeds, band = min–max.*

- Both start at ≈ 1.95 = ln 7, i.e. guessing among 7 classes, so the start is the same for both groups.
- For the first ~3 epochs the curves fall almost together. Then near levels off at about epoch 4 near 0.5, while far keeps improving to about 0.25.
- The mean validation loss is lowest at epoch 9 for near (0.52) and epoch 17 for far (0.26). Afterwards it slowly rises (epoch 60: 0.73 / 0.32) while training loss reaches 0. That's overfitting: the model memorises the training views. The kept checkpoint is the lowest point.

**Convergence**, defined as the first epoch where validation loss has done 90 % of its total drop (per seed 0/1/2):

| learning rate | group | epochs to 90 % of the drop | lowest val loss | best val accuracy |
|---|---|---|---|---|
| 1e-3 | near | 1/1/1 | 0.52–0.57 | 87%–88% |
| 1e-3 | far | 1/1/1 | 0.20–0.22 | 95%–97% |
| 1e-4 | near | 4/4/4 | 0.49–0.54 | 89%–89% |
| 1e-4 | far | 5/5/5 | 0.24–0.27 | 96%–97% |

![Figure 4. Run 1 (lr 1e-3): everything happens in epoch 1 (≈ 68 training steps), so 'who converges faster' can't be seen at this learning rate.](figures/loss_curves_lr1e-3.png)

*Figure 4. Run 1 (lr 1e-3): everything happens in epoch 1 (≈ 68 training steps), so 'who converges faster' can't be seen at this learning rate.*

### 5.3 Which classes get confused (synthetic validation)

![Figure 5. Confusion matrices on the synthetic validation set (lr 1e-4, seed 0). Rows = true class, columns = prediction; the diagonal is correct.](figures/confusion_val.png)

*Figure 5. Confusion matrices on the synthetic validation set (lr 1e-4, seed 0). Rows = true class, columns = prediction; the diagonal is correct.*

- **Near:** hurricane lamp is confused with muura (5) and kula (2). Piri is spread over muura, piri and rehal (only 2 of 6 right). Muura → patil twice. These are the round or low objects.
- **Far:** almost clean. The mistakes go to **van**: rickshaw → van (2), thela gari → van (2). All of these are wheeled carts. We saw the same vehicle confusion with CLIP when filtering the photos.

## 6. What this means

- **Synthetic training transfers to real scans.** A head trained only on TripoSR models of strangers' web photos recognises 18–19 of our 20 real scans, compared with 0/22 for PointLLM out of the box. The frozen Point-BERT fingerprints already carry enough shape information; PointLLM's language part simply never learned names for these objects.
- **The near-vs-far hypothesis holds only narrowly.** Near reaches its plateau about one epoch earlier, but partly because it has less to gain. The plateau is at a clearly worse loss and accuracy.
- **The stronger finding:** difficulty depends on how alike the classes are **to each other**, not only on how far they are from what the model knows. Near-OOD vessels form a tight cluster; far-OOD objects are spread out.

## 7. Checks against cheating (data leakage)

- Train and val contain only synthetic files, test only real ones. The notebook asserts this and stops otherwise.
- No file appears on both sides: md5 fingerprints are compared in `build_dataset.py` and again in the notebook.
- No own photos of the scanned objects went into TripoSR. All near-OOD photo sources are Bing or DuckDuckGo (manifest column `image_source`).
- Model selection uses validation (synthetic) only; the test set is evaluated once at the end.
- Standardisation statistics come from the training set only.

## 8. Limitations

- **Small test set:** 13 near and 7 far scans. One scan moves near by about 8 points and far by about 14.
- **Takes, not objects:** files are named `<object>_<take>`, so Thela_Gari_1–5 are probably five scans of the same cart, Piri_1–4 of one or two stools. The number of different physical objects tested is smaller than 20 (to confirm with the team).
- **Far test covers 3 of 7 classes** (thela gari, tubewell, sheel pata). No cleaned real rickshaw, CNG, leguna or van yet.
- **Few unique source photos** for some classes: thela gari 11, piri 13, van 14. Views are augmented copies, not new objects.
- **Synthetic quality varies:** TripoSR guesses the hidden back of each object; some meshes (piri) are rough blobs.
- **Frozen encoder:** only a small head learned. This shows the encoder's fingerprints separate these classes, not that PointLLM itself can now name them in a conversation. That needs LoRA.
- **Two learning rates were tried after seeing run 1.** The test score was not used to choose; the change was made because the curves were unreadable.

## 9. Problems along the way (and fixes)

- **Orientation mismatch** (y-up vs z-up) found before training by rendering both; fixed in `finetune_data.py`.
- **Silent torch upgrade:** installing PointLLM replaced torch 2.0.1 with torch 2.14 (CUDA 13), because PointLLM doesn't pin torch. Fixed by naming `torch==2.0.1` in every install, plus a check cell that stops the run if the version or GPU is wrong.
- **Kaggle GPU queue:** background runs waited 15+ minutes; the interactive session (Edit → Run All) got a GPU. Re-training then ran CPU-only from saved fingerprints, which needs no GPU queue.
- **Learning rate 1e-3 too fast** to see convergence; 1e-4 spreads it over about 5 epochs.

## 10. Next steps

- Clean the scans captured on 28 Nov and add them to the test set, especially a rickshaw, CNG, leguna, van and the matir jug.
- Record which scans are different physical objects, and report accuracy per object as well as per scan.
- Next two weeks: LoRA inside PointLLM (so it can name the objects in text), partial unfreezing of Point-BERT, and a PointNet++/DGCNN baseline.
- Optional: Blender-generated variations as a second synthetic source; compare TripoSR-only vs Blender-only vs both on the real scans.

## 11. Reproduce

- Dataset: `python src/build_dataset.py` → upload `data/dataset/` as Kaggle dataset `localpoint3d-dataset`.
- GPU run: `notebooks/06_finetune_head.ipynb` on Kaggle (GPU T4, internet on, dataset attached), or `kaggle kernels push -p kaggle/06_finetune_head`.
- CPU re-run from saved fingerprints: `python kaggle/cpu_copy.py LEARNING_RATE=1e-4` then `kaggle kernels push -p kaggle/06_finetune_head_cpu`.
- Tables: `results/finetune_head/`. This report: `python reports/2026-11-28_finetune_head/build_report.py`.

## 12. Update: newly cleaned real scans (test set 20 → 30 objects)

Later on 28 Nov the team cleaned and uploaded new scans: rickshaw 4, van 5, thela gari 1 and hari 13, all used as test. Matir jug 1 was not used because the class is excluded; matir cup 10 were not used because there is no class; one empty file was skipped. **Hari is its own class** (a plate) with no synthetic training data, so the 13 hari scans are not scored. For a short while they were counted as patil; see the last bullet. The team confirmed that **every scan is a different physical object**, which resolves the 'takes vs objects' caveat in section 8: per scan = per object. Training data and the train/val split are unchanged (checked file by file), so the synthetic validation results and the convergence numbers are identical to run 2.

| method | far (17 objects, 5 classes) | near (13 objects, 7 classes) | all (30 objects) |
|---|---|---|---|
| fingerprint + head (ours) | 16/17 (73%–99%) | 11/13 (58%–96%) | 27/30 (74%–97%) |
| fingerprint + kNN, no training | 15/17 (66%–97%) | 11/13 (58%–96%) | 26/30 (70%–95%) |
| 6 shape numbers + head | 8/17 (26%–69%) | 8/13 (36%–82%) | 16/30 (36%–70%) |

Real scans, top-1, with 95 % Wilson ranges. For reference, always answering the most common training class gets far 1/17 and near 2/13; always answering the most common *test* class (only possible by peeking) gets far 6/17.

![Figure 6. Our model vs simpler baselines. Note: this chart was made while the 13 hari scans still counted as patil, so its near bars include them; the table above is without hari. Far bars are unaffected.](figures/baselines_real_43scans.png)

*Figure 6. Our model vs simpler baselines. Note: this chart was made while the 13 hari scans still counted as patil, so its near bars include them; the table above is without hari. Far bars are unaffected.*

- **Far-OOD: 16/17, and the new classes work.** Rickshaw 4/4 at 94–97 % confidence, van 4/5. The far test now covers 5 of 7 classes (no real CNG or leguna yet). Our model's 95 % range (73–99 %) no longer overlaps the dumb baseline's (26–69 %), so for far-OOD the encoder's advantage over simple shape numbers is now clear.
- **Near-OOD: 11/13**, the same answers as before (training unchanged). **All 30: 27/30** (74–97 %) vs 16/30 (36–70 %) for the dumb baseline. All 30 have the right class in the top 3. Mean confidence is 76 % when right and 47 % when wrong, so low confidence flags the likely mistakes.
- Misses outside hari: Piri_2 → rehal (63%); Rehal_1 → hurricane_lamp (35%); Van_002 → rickshaw (42%).
- **Hari (not scored):** a hari is a plate (≈ 30 cm wide, 5 cm tall). Forced to pick among the 7 near classes, the head calls 8 kula, 5 patil; kNN calls 12/13 kula. A kula is also a flat round tray, so the model picks the most plate-like class it knows. To recognise hari properly it needs its own synthetic training class.
- Calibration on real scans: still under-confident (ECE 0.17 near, 0.23 far). It gets them right with modest confidence.
