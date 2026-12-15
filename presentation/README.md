# Presentation brief: start here

Everything needed to talk about LocalPoint3D (for teammates, and for a Claude session opened on this repo).
Demo: **Sun 29 Nov 2026** (one slide, then the app, 8 min, 2+ presenters). Final presentation: **Sun 6 Dec 2026**.

## Final Zoom presentation (15 Dec 2026, 8 minutes, three speakers)
- **Deck:** [LocalPoint3D_zoom_presentation.pptx](LocalPoint3D_zoom_presentation.pptx) (11 slides, speaker notes hold each speaker's lines and times); preview: [LocalPoint3D_zoom_presentation_preview.pdf](LocalPoint3D_zoom_presentation_preview.pdf) (rendered without PowerPoint).
- **Script:** [script/LocalPoint3D_zoom_script.pdf](script/LocalPoint3D_zoom_script.pdf) (one colour per speaker) and [script/LocalPoint3D_zoom_script.txt](script/LocalPoint3D_zoom_script.txt), about 990 words, planned 7:25. Mosabbir slides 1–3 + 11, Fahim 4–6, Shahedul 7–10.
- **Rebuild:** edit the words in [zoom_deck/script_data.js](zoom_deck/script_data.js), then `python3 presentation/zoom_deck/make_assets.py`, `node presentation/zoom_deck/build_deck.js`, `node presentation/zoom_deck/write_script.js` and `python3 presentation/zoom_deck/write_script_pdf.py` (the PDF needs node + reportlab; the deck needs pptxgenjs, react-icons, react, react-dom, sharp on NODE_PATH).
- Unseen-object numbers are from 12 Dec (14/28); the Dec 14 scans are not in the repo yet.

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
- **Reports:** [reports/](../reports/), newest: [2026-12-12_open_set_gate_saliency](../reports/2026-12-12_open_set_gate_saliency/report.md) (notebooks 09 + 10, gate recalibration, saliency); before that [2026-11-28_finetune_head](../reports/2026-11-28_finetune_head/report.md).
- **Tables:** [results/README.md](../results/README.md). The PointLLM answers per demo scan (alone vs with our recognition): [results/demo_answers/demo_answers.csv](../results/demo_answers/demo_answers.csv).
- **Notebooks:** [notebooks/](../notebooks/): 06 trains the head (Kaggle GPU), 07 checks it (baselines, calibration), 08 makes the demo answers.
- **Demo app:** https://localpoint3d.vercel.app (source [web/](../web/), offline backup [app/](../app/)).
- **Slide:** https://claude.ai/artifact/LNr4TJntesx9V74big5Qe2 (private to Mosabbir's account; its text is in [slide.md](slide.md)).
- **Speech:** [demo_script.md](demo_script.md).
- **Notebooks 09 + 10 (known / unseen objects, the gate, saliency):** [results_09_10.md](results_09_10.md), slide figures in [figures/](figures/).
- **Fact cards** shown in the app: [data/demo_fact_cards.csv](../data/demo_fact_cards.csv) (teammates: please check these).

## The demo site
- **Link:** https://localpoint3d.vercel.app (works on laptop and phone). Offline backup: `cd app && python3 -m http.server 8000`.
- **What a visitor does:**
  1. Pick a scan in the library (numbered, not named) or drag it onto the viewer.
  2. Rotate it in 3D (Ctrl + scroll or pinch to zoom).
  3. Press **Recognise this object**: four pipeline steps run with a rainbow ring around the viewer.
  4. Read the **What is it?** tab: name in English and Bangla, confidence, fact card, top 3, true label.
  5. Ask in the **AI chat** tab: describe it, what it is used for, what PointLLM says on its own.
  6. Scroll to **Why this app exists**: PointLLM alone vs with LocalPoint3D for that scan.
- **Built with:** Next.js 14 (static export) + React, three.js for the point cloud, plain CSS. No server and no GPU at view time.
- **Design:** the team's Figma file (dark graphite, scanner lime), polished with the unslop checklist: lime only for the main button, the selection and the confidence bar; numbers in JetBrains Mono like instrument readouts.
- **Deploy:** GitHub is connected to Vercel, so every push to `main` that changes `web/` goes live. The results file is not in git; the build downloads it from Vercel Blob. Details in [web/README.md](../web/README.md).

## How the demo app works (be honest about this)
- The results were **computed beforehand** by the real pipeline on a Kaggle GPU (notebook 08) and the app replays them. Running PointLLM live needs a GPU with ~30 GB RAM.
- "Recognise" = our head's prediction. The chat answers are **PointLLM's own text**, generated after we told it our recognition plus a fact card (retrieval-augmented prompting). "What does PointLLM say on its own?" is its answer with no help.
- The chat answers three cached questions; typed questions are matched to the closest one.
- Some PointLLM descriptions contain small hallucinations (it is a 7B model describing a grey point cloud).

## Planned for the final (6 Dec)
- LoRA fine-tuning inside PointLLM, so it learns the names itself and can chat freely.
- Real CNG and leguna scans; robustness tests (noise, missing parts, rotation).
- Possibly a live CPU encoder-only path for new uploads.
