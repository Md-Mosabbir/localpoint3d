"""Builds report.md + report.pdf for 12 Dec 2026: notebook 09 (known objects), the gate recalibration and
notebook 10 (unseen objects + saliency). Reads only tables already in results/; draws two diagrams and one chart,
and copies the other figures into figures/.

    uv run --no-project --with numpy,pandas,matplotlib,reportlab python reports/2026-12-12_open_set_gate_saliency/build_report.py
"""
import json
import os
import shutil
import sys

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figures")
os.makedirs(FIG, exist_ok=True)
sys.path.insert(0, os.path.join(REPO, "src"))
from report_writer import Report  # noqa: E402

R09 = os.path.join(REPO, "results", "known_objects", "known_objects_2026-12-11_1806")
R10 = os.path.join(REPO, "results", "unseen_objects", "unseen_objects_2026-12-11_1819")
GATE = os.path.join(REPO, "results", "gate_recalibration")

summary = pd.read_csv(f"{GATE}/summary.csv")
unseen_by_obj = pd.read_csv(f"{GATE}/unseen_heldout_by_object.csv")
settings = json.load(open(f"{GATE}/settings.json"))
drops = pd.read_csv(f"{R10}/saliency_drops.csv")

# Same colours as src/charts.py
INK, INK_2, GRID, SURFACE, NEUTRAL = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb", "#b9b8b2"
BLUE, ORANGE, GREEN = "#2a78d6", "#eb6834", "#1baf7a"
LIGHT_BLUE, LIGHT_ORANGE, LIGHT_GREY = "#dceafa", "#fde4d8", "#efeeea"


# ------------------------------------------------------------------ diagrams
def box(ax, x, y, w, h, text, face, edge=INK_2, size=11, bold=False):
    """A rounded box with centred text; (x, y) is the lower-left corner."""
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                facecolor=face, edgecolor=edge, linewidth=1.4))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=INK,
            fontweight="bold" if bold else "normal", wrap=True)


def arrow(ax, start, end, label="", colour=INK_2):
    ax.annotate("", xy=end, xytext=start, arrowprops=dict(arrowstyle="-|>", color=colour, lw=1.6))
    if label:
        ax.text((start[0] + end[0]) / 2, (start[1] + end[1]) / 2 + 0.12, label, ha="center", va="bottom",
                fontsize=10.5, color=colour, fontweight="bold")


def pipeline_diagram(path):
    fig, ax = plt.subplots(figsize=(13, 5.9), facecolor=SURFACE)
    ax.set_xlim(0, 13)
    ax.set_ylim(-0.3, 5.6)
    ax.axis("off")
    y = 2.6
    box(ax, 0.1, y, 1.9, 1.1, "iPhone scan\n(Scaniverse,\nBlender-cleaned)", LIGHT_GREY)
    box(ax, 2.5, y, 1.9, 1.1, "8,192 points\nunit sphere\ngrey", LIGHT_GREY)
    box(ax, 4.9, y, 2.1, 1.1, "PointLLM's\nPoint-BERT encoder\n(frozen)", LIGHT_GREY)
    box(ax, 7.5, y, 1.7, 1.1, "fingerprint\n384 numbers", LIGHT_GREY)
    box(ax, 9.7, y - 0.15, 1.6, 1.4, "gate:\nis it one\nof ours?", "#fff6d6", bold=True)
    for a, b in [(2.0, 2.5), (4.4, 4.9), (7.0, 7.5), (9.2, 9.7)]:
        arrow(ax, (a, y + 0.55), (b, y + 0.55))
    # yes / no branches
    box(ax, 11.4, 4.2, 1.55, 1.1, "our head\nnames one of\n14 local classes", LIGHT_BLUE, edge=BLUE)
    box(ax, 11.4, 1.0, 1.55, 1.1, "PointLLM 7B\nanswers\nin words", LIGHT_ORANGE, edge=ORANGE)
    arrow(ax, (10.9, y + 1.25), (11.6, 4.2), "yes", BLUE)
    arrow(ax, (10.9, y - 0.15), (11.6, 2.1), "no", ORANGE)
    # how the gate decides
    ax.text(0.1, 1.05, "How the gate decides", fontsize=12, fontweight="bold", color=INK)
    ax.text(0.1, 0.7, "distance = mean cosine distance from the scan's fingerprint to its 5 nearest reference "
                      "fingerprints;  distance below the line → \"ours\"", fontsize=10.5, color=INK_2)
    ax.text(0.1, 0.35, "old gate (notebooks 09/10):  references = synthetic training clouds,  line 0.442 "
                      "= 95 % of synthetic validation clouds kept", fontsize=10.5, color=INK_2)
    ax.text(0.1, 0.0, "new gate (today, CPU only):  references = synthetic + our 30 real local scans,  "
                      f"line {settings['final_lines']['kNN-5 to synthetic + real local scans']:.3f} "
                      "drawn on real scans", fontsize=10.5, color=BLUE)
    ax.text(0.1, 5.2, "The system tested today", fontsize=15, fontweight="bold", color=INK)
    ax.text(0.1, 4.8, "PointLLM itself is never changed: only the small head was trained (notebooks 06/07).",
            fontsize=11, color=INK_2)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


def cv_diagram(path):
    fig, ax = plt.subplots(figsize=(13, 5.4), facecolor=SURFACE)
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 5.4)
    ax.axis("off")
    ax.text(0.1, 5.0, "How the new gate was checked (no scan judges itself)", fontsize=15, fontweight="bold",
            color=INK)
    # 47 scans → 5 folds
    box(ax, 0.1, 2.7, 2.0, 1.4, "47 real scans\n30 local\n17 everyday", LIGHT_GREY, bold=True)
    for i in range(5):
        face = "#fff6d6" if i == 2 else LIGHT_GREY
        box(ax, 2.7 + i * 0.95, 2.95, 0.8, 0.9, f"fold\n{i + 1}" + ("\ntest" if i == 2 else ""), face, size=10)
    arrow(ax, (2.1, 3.4), (2.65, 3.4))
    ax.text(2.7, 2.55, "shuffled, split in 5 (local/everyday share kept)", fontsize=10, color=INK_2)
    # steps for one round
    box(ax, 7.6, 3.75, 5.35, 0.85, "1. the 4 training folds' local scans join the references\n"
                                  "    (with the synthetic training clouds)", LIGHT_BLUE, edge=BLUE, size=10.5)
    box(ax, 7.6, 2.7, 5.35, 0.85, "2. line drawn on the 4 training folds\n"
                                 "    (best balance of local kept / everyday rejected)", LIGHT_BLUE, edge=BLUE, size=10.5)
    box(ax, 7.6, 1.65, 5.35, 0.85, "3. the test fold is scored with that line:\n"
                                  "    kept → head answers, rejected → PointLLM answers", LIGHT_BLUE, edge=BLUE,
        size=10.5)
    arrow(ax, (7.3, 3.4), (7.6, 3.4))
    ax.text(2.7, 1.45, "each fold is the test fold once;\nall 5 rounds × 20 shuffles\n→ ranges (lowest–highest)",
            fontsize=10.5, color=INK_2)
    # held-out unseen
    box(ax, 0.1, 0.15, 3.3, 1.1, "28 unseen scans\nhari 13, matir cup 11,\nwooden bench 3, matir jug 1", LIGHT_ORANGE,
        edge=ORANGE, size=10.5)
    arrow(ax, (3.4, 0.7), (4.4, 0.7))
    ax.text(4.5, 0.55, "never used to pick the score or draw the line: scored once at the end with the final gate "
                       "(all 30 local\nscans as references) → the clean test of how many \"not ours\" objects slip "
                       "through", fontsize=10.5, color=ORANGE)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


def unseen_chart(path):
    """Share of each unseen object's scans that each gate rejects ('not ours')."""
    order = ["matir_cup", "hari", "wooden_benched", "matir_jug"]
    names = {"matir_cup": "matir cup", "hari": "hari (clay plate)", "wooden_benched": "wooden bench",
             "matir_jug": "matir jug"}
    methods = [("rejected: notebook 09 line", "old gate", NEUTRAL),
               ("rejected: head confidence (MSP)", "head confidence", ORANGE),
               ("rejected: kNN-5 to synthetic + real local scans", "new gate", BLUE)]
    rows = unseen_by_obj.set_index("cls").loc[order]
    fig, ax = plt.subplots(figsize=(11, 5.2), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    h = 0.26
    for j, (col, label, colour) in enumerate(methods):
        ys = [i + (j - 1) * h for i in range(len(order))]
        shares = rows[col] / rows["scans"]
        ax.barh(ys, shares, height=h * 0.92, color=colour, label=label)
        for yy, k, n, s in zip(ys, rows[col], rows["scans"], shares):
            ax.text(max(s, 0) + 0.01, yy, f"{k}/{n}", va="center", fontsize=10.5, color=INK)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([f"{names[c]} ({n})" for c, n in zip(order, rows["scans"])], fontsize=11.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.12)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_xticklabels(["0 %", "25 %", "50 %", "75 %", "100 %"], fontsize=10.5, color=INK_2)
    ax.xaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.set_xlabel("share of scans rejected as \"not ours\" (higher is better here)", fontsize=11, color=INK_2)
    ax.legend(loc="lower right", frameon=False, fontsize=10.5)
    tot = unseen_by_obj.set_index("cls").loc["all"]
    ax.set_title(f"Unseen objects: which gate says \"not ours\"?   all 28: old {tot[methods[0][0]]}, "
                 f"head confidence {tot[methods[1][0]]}, new {tot[methods[2][0]]}",
                 fontsize=13, loc="left", color=INK, fontweight="bold")
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


pipeline_diagram(os.path.join(FIG, "pipeline.png"))
cv_diagram(os.path.join(FIG, "gate_cv.png"))
unseen_chart(os.path.join(FIG, "unseen_rejected.png"))
for src, name in [
    (f"{GATE}/figures/gate_roc.png", "gate_roc.png"),
    (f"{REPO}/presentation/figures/slide_gate_tradeoff.png", "gate_tradeoff.png"),
    (f"{REPO}/presentation/figures/slide_unseen_table.png", "unseen_table.png"),
    (f"{REPO}/presentation/figures/slide_saliency_rickshaw.png", "saliency_rickshaw.png"),
    (f"{R10}/figures/saliency_Thela_Gari_1_cleaned.png", "saliency_thela_gari.png"),
    (f"{REPO}/presentation/figures/slide_point_drop.png", "point_drop.png"),
    (f"{R09}/figures/input_check.png", "input_check_everyday.png"),
]:
    shutil.copy(src, os.path.join(FIG, name))


def gate_row(method, role, col):
    r = summary[(summary.method == method) & (summary.role == role)].iloc[0]
    lo, mid, hi = r[f"{col}_min"], r[f"{col}_median"], r[f"{col}_max"]
    mid = f"{mid:g}"
    return mid if lo == hi else f"{mid} ({lo:g}–{hi:g})"


NEW = "kNN-5 to synthetic + real local scans"
auroc_new = summary[(summary.method == NEW) & (summary.role == "local")].iloc[0]

rep = Report("Is it one of ours? Known objects, unseen objects and where the head looks",
             subtitle="LocalPoint3D · runs of 11–12 Dec 2026 · notebooks 09 + 10, src/gate_recalibration.py · "
                      "journal 08")

# ------------------------------------------------------------------ 1
rep.heading("1. Summary")
rep.bullets([
    "**Question:** our fine-tuned system recognises Bangladeshi objects (27/30 real scans, notebooks 06/07). What does "
    "it do with objects it was **not** trained on: everyday objects PointLLM already knows, and objects nobody "
    "trained on?",
    "**Nothing was forgotten.** PointLLM was never changed and still names **10/17** everyday scans. Our head alone "
    "would call every one of them a local object (a chair → rickshaw, 71 % sure), so the system needs a gate that asks "
    "\"is it one of ours?\" first.",
    "**The old gate is safe but far too strict:** it rejects all 17 everyday scans, but also 19 of our 30 local "
    "scans, so the system names only **11/30** local scans (the head alone gets 24/30).",
    f"**Fix, on CPU, cross-validated:** use our real local scans as extra references. AUROC "
    f"**{auroc_new.auroc_median:.2f}** (old 0.82); system right on **22/30** local scans (20–22, best possible 24) and "
    "still **10/17** everyday.",
    "**But unseen look-alikes slip through:** on 28 held-out unseen scans the new gate rejects **14/28** (old 19/28, "
    "only because the old one rejects nearly everything). A wooden bench is let in 3/3 times and called thela gari; "
    "hari plates get in 9/13 times and are called kula/patil.",
    "**PointLLM's own words are often right when the label is missing:** matir cup = \"a cup\" 20/22, bench = "
    "\"a bench\" 8/12, hari = \"a flat, circular disc\" (shape words 12/26).",
    "**Where the head looks (rickshaw):** the hood/canopy matters most, but cutting it out only lowers confidence by "
    "7 points; the head never changes its answer. Removing the important regions first hurts more than random order, "
    "a little (0.96 → 0.83 vs random 0.86–0.93 after 4 of 16 regions). Only 2 scans.",
    "**Correction made today:** the 13 hari scans had been counted as \"local\" (labelled patil) *and* as unseen. "
    "All numbers here leave hari out of \"local\" (30 scans).",
])

# ------------------------------------------------------------------ 2
rep.heading("2. What we did today, and why")
rep.text("Until now every test asked only \"does the head name our objects?\". A real user will also point the "
         "phone at a chair or at a Bangladeshi object we never trained on. Today's three steps test that "
         "(option A: existing scans only, no new scanning):")
rep.table(pd.DataFrame([
    {"step": "1", "what": "notebook 09: known objects", "where": "Kaggle GPU T4, run known_objects_2026-12-11_1806",
     "question": "does the system still recognise everyday objects?"},
    {"step": "2", "what": "gate recalibration", "where": "laptop CPU, src/gate_recalibration.py",
     "question": "can the \"is it ours?\" line be drawn better on real scans?"},
    {"step": "3", "what": "notebook 10: unseen objects + saliency",
     "where": "Kaggle GPU T4, run unseen_objects_2026-12-11_1819",
     "question": "what happens to objects nobody trained on, and where does the head look?"},
]))
rep.figure("figures/pipeline.png", "Figure 1. The system. A scan becomes a fingerprint; the gate sends it to our "
           "head (local names) or to PointLLM (everything else). Today's work is all about the yellow box.")

# ------------------------------------------------------------------ 3
rep.heading("3. Data")
rep.table(pd.DataFrame([
    {"group": "everyday (known)", "scans": 17, "classes": "chair 8, cup 4, keyboard 3, table 2",
     "used for": "09; draws the gate line (\"not ours\" side)"},
    {"group": "local (ours)", "scans": 30, "classes": "the 14 trained classes (near 13, far 17 scans)",
     "used for": "09; draws the gate line (\"ours\" side); new gate references"},
    {"group": "unseen", "scans": 28, "classes": "hari 13, matir cup 11, wooden bench 3, matir jug 1",
     "used for": "10; held-out test of the gate, never used to draw it"},
    {"group": "saliency", "scans": 2, "classes": "rickshaw 1, thela gari 1 (from local)",
     "used for": "10; occlusion saliency + point-drop"},
]))
rep.bullets([
    "All are real Scaniverse iPhone scans, cleaned in Blender, and every scan is a different physical object, so "
    "per scan = per object.",
    "**Hari:** the fingerprints dataset of 28 Nov still labels the 13 hari scans *patil*, so notebooks 09/10 counted "
    "them as local, while notebook 10 also tests them as unseen. The team counts hari as its own class without "
    "training data (`src/build_dataset.py`), so here hari is unseen only. Notebook 09's own report says 43 local "
    "scans; that number includes hari.",
    "No real CNG scan exists and no boti has been scanned yet, so neither appears today.",
])
rep.figure("figures/input_check_everyday.png", "Figure 2. Notebook 09's input check (everyday scans as the model "
           "sees them). The keyboard and table show stray points far from the object; because scaling uses the "
           "farthest point, they shrink the object, so the everyday results may be a little pessimistic.")

# ------------------------------------------------------------------ 4
rep.heading("4. Notebook 09: known objects")
rep.table(pd.DataFrame([
    {"": "everyday objects (17 scans)", "A · PointLLM alone": "10/17", "B · head alone": "0/17",
     "C · head + gate + PointLLM": "10/17"},
    {"": "our local scans (30)", "A · PointLLM alone": "0/22 in notebooks 03/04", "B · head alone": "24/30",
     "C · head + gate + PointLLM": "11/30"},
]))
rep.bullets([
    "**PointLLM still knows everyday objects:** cup 4/4, chair 5/8, table 1/2, keyboard 0/3. It was never "
    "changed, so nothing could be forgotten. Colour helps: 65 % of its answers right in colour vs 41 % in grey.",
    "**The head alone is useless on a chair**, as expected: it only knows its 14 classes. Chair_01 → rickshaw "
    "(71 %), keyboards → rehal (up to 78 %). High confidence does not mean \"one of ours\".",
    "**The old gate rejects all 17 everyday scans** (line 0.442; the nearest everyday scan sits at 0.483), so the "
    "system keeps PointLLM's 10/17.",
    "**Cost:** the same gate rejects 19 of our 30 local scans. Real scans sit farther from the synthetic training "
    "clouds than those clouds sit from each other, so a line drawn on synthetic data is too strict for real ones.",
])

# ------------------------------------------------------------------ 5
rep.heading("5. Recalibrating the gate (CPU, cross-validated)")
rep.text("`src/gate_recalibration.py` re-uses notebook 09's saved fingerprints (no GPU, no new runs). It compares five "
         "gate scores on the 47 real scans (30 local + 17 everyday) with **5-fold cross-validation repeated 20 times**: "
         "a scan is only ever judged by a line (and references) drawn without it. Sanity check: the recomputed "
         "notebook 09 distances match its table exactly.")
rep.figure("figures/gate_cv.png", "Figure 3. The check. Local + everyday scans are split into 5 folds; each fold is "
           "scored by a gate built on the other 4. The 28 unseen scans stay out until the very end.")
rows = [{"gate score": "notebook 09 as run (line 0.442)", "AUROC": "0.82", "local kept (of 30)": "11",
         "everyday rejected (of 17)": "17", "system right, local": "11", "system right, everyday": "10"}]
for method, label in [("kNN-5 to synthetic (notebook 09)", "same score, line redrawn on real scans"),
                      ("nearest synthetic neighbour (1-NN)", "nearest synthetic neighbour (1-NN)"),
                      ("Mahalanobis to class centres", "Mahalanobis to class centres"),
                      ("head confidence (MSP)", "head confidence (MSP)"),
                      (NEW, "**real local scans as extra references**")]:
        auroc = summary[(summary.method == method) & (summary.role == "local")].iloc[0]
        a = f"{auroc.auroc_median:.2f}" if auroc.auroc_min == auroc.auroc_max else \
            f"{auroc.auroc_median:.3f} ({auroc.auroc_min:.3f}–{auroc.auroc_max:.3f})"
        ev = summary[(summary.method == method) & (summary.role == "everyday")].iloc[0]
        rows.append({"gate score": label, "AUROC": a,
                     "local kept (of 30)": gate_row(method, "local", "gate_right"),
                     "everyday rejected (of 17)": gate_row(method, "everyday", "gate_right"),
                     "system right, local": gate_row(method, "local", "system_right"),
                     "system right, everyday": gate_row(method, "everyday", "system_right")})
rows.append({"gate score": "best possible (head / PointLLM right)", "AUROC": "", "local kept (of 30)": "",
             "everyday rejected (of 17)": "", "system right, local": "24", "system right, everyday": "10"})
rep.table(pd.DataFrame(rows))
rep.text("Median over 20 repeats (lowest–highest). AUROC = chance that a random local scan gets a lower "
         "\"not ours\" score than a random everyday scan (0.5 = useless, 1 = perfect).")
rep.figure("figures/gate_roc.png", "Figure 4. ROC curves (out-of-fold scores). Only the real-reference score bends "
           "towards the top-left corner.")
rep.bullets([
    "**Only redrawing the line doesn't help.** With any synthetic-only score, local and everyday scans overlap, "
    "so a better line just trades one for the other (e.g. 17.5 local + 5 everyday right instead of 11 + 10).",
    "**What works is adding our real local scans to the gate's references.** A new real scan of a class we know "
    "lands near our other real scans of that class, even if it sits far from the synthetic clouds.",
    "The gain comes from classes with several real scans (thela gari kept 0.32 → 1.00 of the time, van "
    "0.68 → 1.00). Hurricane lamp and sheel pata have one real scan each, so they have no real neighbour and are "
    "still rejected.",
    "Per fold (≈ 6 local + 3–4 everyday scans) the system gets 50–100 % of local scans right (10th–90th "
    f"percentile, median 67 %): single folds are too small to quote alone. Final line on all 47 scans: "
    f"{settings['final_lines'][NEW]:.3f}.",
])

# ------------------------------------------------------------------ 6
rep.heading("6. Notebook 10: unseen objects")
rep.figure("figures/gate_tradeoff.png", "Figure 5. The trade-off in one picture. The new gate doubles the local "
           "scans answered right and keeps everyday at 10/17, but flags fewer unseen scans as \"not ours\".")
rep.figure("figures/unseen_rejected.png", "Figure 6. Per unseen object. The matir cup is caught by both gates; "
           "the wooden bench and the jug are never caught by the new one.")
rep.figure("figures/unseen_table.png", "Figure 7. Per unseen object: PointLLM's words, the head's forced pick and "
           "both gates.")
rep.bullets([
    "**The head always forces an unseen object into one of its classes** (28/28, by design) and is at least "
    "50 % sure on 17/28. The picks follow shape: hari (a plate) → kula 7, patil 4, sheel pata 2; wooden bench "
    "(a platform on legs) → thela gari 3/3; matir jug → bodna (96 %).",
    "**The old gate's 19/28 is not a strength**: it also rejects 19 of our own 30 scans. As a ranking (AUROC, "
    "unseen vs our local scans) the new score is clearly better: **0.80** vs 0.55 (old) and 0.72 (head "
    "confidence).",
    "Per object (new score, AUROC vs local): matir cup 0.93, hari 0.85, matir jug 0.57, **wooden bench 0.23**. "
    "The bench looks *more* like our thela gari scans than our own scans look like their classes, so no line can "
    "catch it without also rejecting our scans.",
    "**PointLLM, asked directly, is often sensible:** matir cup \"a cup shaped like a mug\" (20/22) \"used for "
    "drinking\" (16/22); bench \"a bench\" (8/12 what + describe answers) \"used for seating\" (6/6); hari \"a "
    "flat, circular disc\" (shape 12/26, named 1/26). It fails on the jug (\"a cartoon-style ornament\").",
    "Notebook 10's automatic verdict only matches names, so it scores every \"use\" answer and the bench's "
    "\"bench\" as wrong (its word list had only \"wooden benched\"). The counts above were read by hand.",
])

# ------------------------------------------------------------------ 7
rep.heading("7. Where does the head look? Saliency and point-drop")
rep.text("**Occlusion saliency:** the scan is cut into 16 regions; each region is removed in turn and we measure "
         "how much the head's confidence in its answer drops. Red = removing it hurts (the head relies on it). "
         "**Point-drop test** (Zheng et al. 2019): remove regions one by one, most important first, and compare "
         "with random orders. If the map is meaningful, important-first should hurt more.")
rp, tp = drops.iloc[0], drops.iloc[1]
rcols = [c for c in drops.columns if c.startswith("region_")]
rep.figure("figures/saliency_rickshaw.png", f"Figure 8. Rickshaw (head: rickshaw, {rp.base_p:.2f}). "
           f"{int((rp[rcols] > 0).sum())} of 16 regions lower the confidence; the largest drop is the hood/canopy "
           f"(−{rp[rcols].max():.3f}).")
rep.figure("figures/point_drop.png", "Figure 9. Point-drop: confidence as regions are removed, important first "
           "vs 3 random orders.")
rep.bullets([
    f"**Rickshaw:** the head relies on real parts (hood/canopy most, not scan edges or specks), but the biggest "
    f"single region only lowers the confidence by {rp[rcols].max() * 100:.0f} points. It spreads its evidence over "
    "the whole shape.",
    f"**Thela gari:** the head says **rehal** ({tp.base_p:.2f}), which is wrong. Only {int((tp[rcols] > 0).sum())} "
    f"of 16 regions lower it (largest −{tp[rcols].max():.3f}); cutting most regions *raises* it. This map explains a "
    "wrong answer and is at noise level, so we don't show it as \"where it looks\". In the side view the platform is "
    "tilted, which may be why a slanted book stand wins.",
    "**Point-drop:** important-first is below all random orders at steps 1–4 (rickshaw) and 2–4 (thela gari). "
    "After 4 of 16 regions: rickshaw 0.96 → 0.83 (random 0.86–0.93), thela gari 0.88 → 0.82 (random 0.845–0.906). "
    "The direction matches Zheng et al.; the size is small and 2 scans × 3 random orders is far too few for a "
    "test. The head never changes its answer.",
    "No CNG saliency: there is no real CNG scan.",
])
rep.figure("figures/saliency_thela_gari.png", "Figure 10. Thela gari (head: rehal, wrong). Notebook 10's own "
           "figure, kept here for honesty; not for the slides.")

# ------------------------------------------------------------------ 8
rep.heading("8. What this means")
rep.bullets([
    "**Fine-tuning added local objects without breaking everyday ones**, because PointLLM itself was never "
    "changed and the gate keeps everyday objects away from the head.",
    "**The gate is the weak link, and it is fixable.** The old one was drawn on synthetic data and turned away "
    "most of our real scans. Using real scans as references lifts the system from 11/30 to 22/30 local, close to "
    "the head's own 24/30, with no new GPU run.",
    "**A gate is only as good as its \"not ours\" examples.** We drew the line with 4 everyday classes (chair, "
    "cup, keyboard, table). It now rejects those, but unseen objects that look like a local class (bench ≈ thela "
    "gari, plate ≈ kula) still get in. More kinds of \"not ours\" scans, especially look-alikes, matter more than "
    "more scans of the same kind.",
    "**PointLLM is a useful fallback:** when it lacks the name it often still gives the right kind of object or "
    "shape.",
])

# ------------------------------------------------------------------ 9
rep.heading("9. Limitations")
rep.bullets([
    "Small sets: 30 local, 17 everyday (4 classes, one scanning session), 28 unseen (4 classes; one jug, three "
    "benches), 2 saliency scans.",
    "The new gate's score was chosen as the best of five on the same 47 scans. Its lead (0.96 vs ≤ 0.835) is far "
    "bigger than the repeat-to-repeat spread, so it is unlikely to be luck, but the exact 0.96 is optimistic. The "
    "14/28 on unseen objects is the clean test.",
    "The real-reference gate only helps classes with real scans; a new local class needs a few real scans before "
    "the gate trusts it.",
    "Notebooks 09/10 and the web app still use the **old** gate. The new one exists only in "
    "`src/gate_recalibration.py`.",
    "Stray points in some everyday scans (keyboard, table) may lower PointLLM's everyday score.",
    "Unseen fingerprints come from notebook 10's encoder run, the calibration ones from notebooks 06/09; the encoder "
    "is a little random (farthest-point sampling starts at a random point).",
])

# ------------------------------------------------------------------ 10
rep.heading("10. Problems along the way (and fixes)")
rep.bullets([
    "**Hari counted twice** (local as patil, and unseen). Found when the unseen results came in; the gate was "
    "re-run without hari, and the earlier journal entry is marked superseded (its 43-scan numbers mix in hari).",
    "**Name-only auto-scoring** in notebook 10 counts sensible answers as wrong (\"bench\", every \"use\" answer). "
    "Read by hand here; adding \"bench\" to `data/unseen_objects.csv` would fix the bench.",
    "**Kaggle account:** the private datasets belong to mosabbir76, so both GPU runs were made from that account.",
])

# ------------------------------------------------------------------ 11
rep.heading("11. Next steps (before the demo on Sun 13 Dec)")
rep.bullets([
    "Scan **boti** (2–3 different ones) and 2–3 more unseen classes, preferring look-alikes of our classes (flat "
    "or platform-shaped things, like the bench); then a few new everyday classes (bucket, bowl, stool, …).",
    "Notebooks 09/10 option B: leave hari out of \"local\" (2-line change in the generators); saliency on rickshaw + "
    "van (local) and boti (unseen), 5 random orders.",
    "Re-run `src/gate_recalibration.py` with the new unseen scans as a third group: some unseen classes help draw "
    "the line, the others only test it.",
    "If time: put the new gate's answer into the web app.",
])

# ------------------------------------------------------------------ 12
rep.heading("12. Reproduce")
rep.bullets([
    "Notebooks: `notebooks/make_09_known_objects.py`, `notebooks/make_10_unseen_objects.py` → Kaggle GPU (see "
    "`kaggle/README.md`). Outputs: `results/known_objects/`, `results/unseen_objects/` (the `.npz` fingerprints "
    "stay out of git).",
    "Gate: `uv run --no-project --with numpy,pandas,matplotlib,scikit-learn python src/gate_recalibration.py "
    "--fingerprints <fingerprints-run1> --known <notebook 09 folder> --unseen <notebook 10 folder>` → "
    "`results/gate_recalibration/`.",
    "Slide figures: `src/slides_open_set.py` → `presentation/figures/`. This report: "
    "`uv run --no-project --with numpy,pandas,matplotlib,reportlab python "
    "reports/2026-12-12_open_set_gate_saliency/build_report.py`.",
])

rep.save(HERE)
print("wrote", os.path.join(HERE, "report.md"), "and report.pdf")
