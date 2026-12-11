# Notebooks 09 + 10: results for the slides (12 Dec 2026)

What the fine-tuned system does with objects it was **not** trained on. Details and caveats: [journal 08](../journal/08_known_unseen_and_next_steps.md).
"Local" = our 30 real scans of the 14 trained classes (hari left out, as in the 27/30 headline). All numbers are counts of
real scans; each scan is a different physical object.

## The system
`scan → PointLLM's frozen encoder → fingerprint → gate: "is it one of ours?" → yes: our head names it / no: PointLLM answers`

## Headline numbers
| question | answer | source |
|---|---|---|
| Did fine-tuning make PointLLM forget everyday objects? | No. PointLLM was never changed; it names 10/17 everyday scans (cups 4/4, chairs 5/8, keyboards 0/3) | 09 |
| What does our head alone say to a chair? | Always one of its 7 local classes: chair → rickshaw (71 %), keyboard → rehal (78 %) | 09 |
| Does the old gate protect everyday objects? | Yes: rejects 17/17 everyday scans, so the system keeps PointLLM's 10/17 | 09 |
| What does that cost? | It also rejects 19 of our 30 local scans: system right on 11/30 (head alone 24/30) | 09 + journal |
| New gate (real local scans as references), cross-validated | keeps 27/30 local (24–27), rejects 17/17 everyday (15–17); system right 22/30 local (best possible 24), 10/17 everyday | gate recalibration |
| Unseen objects (hari, matir cup, bench, jug), never used to draw either line | old gate rejects 19/28, new gate 14/28. Ranking: new score AUROC 0.80 vs old 0.55 | 10 + gate recalibration |
| Does the head force unseen objects into a local class? | Yes, 28/28, and ≥ 50 % sure on 17/28 (plate → kula/patil, bench → thela gari 3/3) | 10 |
| Does PointLLM describe unseen objects sensibly? | Often: matir cup "a cup" 20/22, bench "a bench" 8/12, hari "flat circular disc" (shape) 12/26; fails on the jug ("ornament") | 10 |
| Where does the head look on a rickshaw? | The hood/canopy matters most, but the biggest single region only lowers confidence by 7 points | 10 |
| Does cutting the "important" regions first hurt more than random? | Yes, a little: rickshaw 0.96 → 0.83 vs random 0.86–0.93 after 4 of 16 regions; 2 scans only | 10 |

## Figures (16:9, white, large text)
| slide | file | says |
|---|---|---|
| 1 | [slide_gate_tradeoff.png](figures/slide_gate_tradeoff.png) | the new gate doubles the local scans answered right (11 → 22 of 30), keeps everyday at 10/17, but lets more unseen objects in |
| 2 | [slide_unseen_table.png](figures/slide_unseen_table.png) | per unseen object: PointLLM's words, the head's forced pick, both gates |
| 3 | [slide_saliency_rickshaw.png](figures/slide_saliency_rickshaw.png) | the head looks at the rickshaw's hood |
| 4 | [slide_point_drop.png](figures/slide_point_drop.png) | removing important regions first hurts more, but only a little |

Also usable: [known_vs_local.png](../results/known_objects/known_objects_2026-12-11_1806/figures/known_vs_local.png) (notebook 09; its local bar counts hari as patil, so prefer slide 1).
Rebuild: `uv run --no-project --with numpy,pandas,matplotlib,pillow python src/slides_open_set.py`.

## Say carefully
- The thela gari saliency map explains a **wrong** answer (rehal) and is at noise level: don't show it as "where it looks".
- No CNG saliency: there is no real CNG scan. No boti yet: it is Saturday's scan.
- The new gate's 22/30 is cross-validated on the same 47 scans it was tuned on; the 14/28 unseen result is the clean test.
