# Presentation brief: start here

Everything needed to talk about LocalPoint3D (for teammates, and for a Claude session opened on this repo).
Demo: **Sun 29 Nov 2026** (one slide, then the app, 8 min, 2+ presenters). Final presentation: **Sun 6 Dec 2026**.

## The project in four lines
- **Question:** can 3D AI models recognise Bangladeshi objects (tubewell, rickshaw, thela gari, kula, …)?
- **Bias found:** PointLLM recognised **18/20 everyday objects** (chairs, cups) but **0/22 Bangladeshi objects**. It maps them onto familiar Western things (tubewell → "a toy gun").
- **Fix:** keep PointLLM's 3D encoder (Point-BERT) frozen, train a small classifier head on top. Training data = **3D models made from web photos** (TripoSR, Blender-cleaned), never our own scans.
- **Result:** **27/30 real scanned objects** named correctly (far 16/17, near 11/13; 95 % range 74–97 %). Each real scan is a different physical object.

## Numbers worth knowing
| What | Number | Source |
|---|---|---|
| PointLLM alone, everyday scans (multiple choice) | 18/20 | [journal/05_near_ood_mcq.md](../journal/05_near_ood_mcq.md), [reports/2026-11-07_far_ood/](../reports/2026-11-07_far_ood/) |
| PointLLM alone, Bangladeshi (same test) | 0/22 (0/14 near, 0/8 far) | same |
| LocalPoint3D head, real scans | 27/30 | [reports/2026-11-28_finetune_head/report.md](../reports/2026-11-28_finetune_head/report.md) |
| Baseline: kNN on the same fingerprints | 26/30 | same report, [results/finetune_checks/](../results/finetune_checks/) |
| Baseline: 6 simple shape numbers | 16/30 | same |
| Guessing among 7 classes | ~14 % | |
| Mean confidence when right / wrong | 0.76 / 0.47 (so low confidence is a real warning) | same |
| Classes | 14: near = bodna, hurricane_lamp, kula, muura, patil, piri, rehal; far = cng, leguna, rickshaw, sheel_pata, thela_gari, tubewell, van | [journal/07_finetune_head.md](../journal/07_finetune_head.md) |

Left out on purpose: **hari** (13 scans; a plate, its own class with no synthetic training data, so not scored) and **matir_jug** (no real scan). CNG and leguna have no real scans yet.

## Where everything is
- **Research log:** [journal/](../journal/) (one file per topic; 07 = fine-tuning). Sources are kept separate from our measurements.
- **Reports:** [reports/](../reports/), newest: [2026-11-28_finetune_head](../reports/2026-11-28_finetune_head/report.md).
- **Tables:** [results/README.md](../results/README.md). The PointLLM answers per demo scan (alone vs with our recognition): [results/demo_answers/demo_answers.csv](../results/demo_answers/demo_answers.csv).
- **Notebooks:** [notebooks/](../notebooks/): 06 trains the head (Kaggle GPU), 07 checks it (baselines, calibration), 08 makes the demo answers.
- **Demo app:** https://localpoint3d.vercel.app (source [web/](../web/), offline backup [app/](../app/)).
- **Slide:** https://claude.ai/artifact/LNr4TJntesx9V74big5Qe2 (private to Mosabbir's account; its text is in [slide.md](slide.md)).
- **Speech:** [demo_script.md](demo_script.md).
- **Fact cards** shown in the app: [data/demo_fact_cards.csv](../data/demo_fact_cards.csv) (teammates: please check these).

## How the demo app works (be honest about this)
- The results were **computed beforehand** by the real pipeline on a Kaggle GPU (notebook 08) and the app replays them. Running PointLLM live needs a GPU with ~30 GB RAM.
- "Recognise" = our head's prediction. The chat answers are **PointLLM's own text**, generated after we told it our recognition plus a fact card (retrieval-augmented prompting). "What does PointLLM say on its own?" is its answer with no help.
- The chat answers three cached questions; typed questions are matched to the closest one.
- Some PointLLM descriptions contain small hallucinations (it is a 7B model describing a grey point cloud).

## Planned for the final (6 Dec)
- LoRA fine-tuning inside PointLLM, so it learns the names itself and can chat freely.
- Real CNG and leguna scans; robustness tests (noise, missing parts, rotation).
- Possibly a live CPU encoder-only path for new uploads.
