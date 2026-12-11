# Research journal

Our notebook of what we looked up, tried and found. **One file per topic**, newest notes at the bottom of each file, always with a date.

| # | Topic | Status |
|---|---|---|
| 01 | [Scaniverse: LiDAR vs photogrammetry](01_scaniverse_lidar_vs_photogrammetry.md) | literature done, our own measurements pending |
| 02 | [PointLLM](02_pointllm.md) | baseline 9/17; failures mostly from scans with too much scene |
| 03 | [Running things on Google Colab](03_colab.md) | manual Colab works, Colab CLI not set up yet |
| 04 | [CLIP-style zero-shot](04_clip_zero_shot.md) | one test on a cup; label wording dominated the result |
| 05 | [Local objects: near-OOD + MCQ](05_near_ood_mcq.md) | first grey MCQ run: everyday 15/17, local 0/14 (picks the nearest familiar object); re-run with short options next |
| 06 | [RGB2Point: web images → point clouds](06_rgb2point_web_images.md) | pictures collected on the laptop (about 1 in 3 usable); RGB2Point gives the same chair-like cloud for every object, so its clouds are not usable; TripoSR (Colab) gives object-like clouds but kept the photo backgrounds |
| 07 | [Fine-tuning a classifier head](07_finetune_head.md) | synthetic-only training on 30 real objects: 27/30 (far 16/17, near 11/13); before 0/22; simple shape numbers 16/30 |
| 08 | [Known objects, unseen objects, saliency, next fine-tuning](08_known_unseen_and_next_steps.md) | notebooks 09/10 written and dry-run on CPU; Kaggle runs pending; LoRA options researched |

## How to add an entry

- New topic → new file `NN_short_name.md`, add it to the table above.
- Same topic → add a dated section at the bottom of the existing file:

```markdown
## 2026-10-20 · <who> · <what we did>
What we tried, what happened (numbers!), what it means, what's next.
Link the notebook / CSV in results/ that produced it.
```

- Separate **what a source says** (with a link) from **what we measured ourselves**.
