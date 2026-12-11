"""Slide figures for notebooks 09 + 10 and the gate recalibration (16:9, white background, large text).

Everything is read from files committed under results/, so the figures can be rebuilt on any laptop:
    uv run --no-project --with numpy,pandas,matplotlib,pillow python src/slides_open_set.py

Writes presentation/figures/:
    slide_saliency_rickshaw.png  where the head looks on a real rickshaw (crop of notebook 10's map + legend)
    slide_point_drop.png         important-first vs random region removal, both saliency scans
    slide_unseen_table.png       unseen objects: PointLLM's words, the head's forced pick, both gates
    slide_gate_tradeoff.png      old vs recalibrated gate on local, everyday and held-out unseen scans
"""
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import charts  # noqa: E402  (repo colours, checked for colour-blind readers)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NB09 = os.path.join(ROOT, "results/known_objects/known_objects_2026-12-11_1806")
NB10 = os.path.join(ROOT, "results/unseen_objects/unseen_objects_2026-12-11_1819")
GATE = os.path.join(ROOT, "results/gate_recalibration")
OUT = os.path.join(ROOT, "presentation/figures")

WHITE = "#ffffff"
BIG = 22          # axis labels, table text
TITLE = 28


def plt_big():
    plt = charts._plt()
    plt.rcParams.update({"figure.facecolor": WHITE, "axes.facecolor": WHITE, "savefig.facecolor": WHITE,
                         "font.size": BIG, "axes.labelsize": BIG, "xtick.labelsize": BIG - 2,
                         "ytick.labelsize": BIG - 2, "legend.fontsize": BIG - 4})
    return plt


def title(fig, text, sub=None, size=TITLE):
    fig.text(0.02, 0.955, text, fontsize=size, fontweight="bold", color=charts.INK, va="top")
    if sub:
        fig.text(0.02, 0.875, sub, fontsize=BIG - 4, color=charts.INK_2, va="top")


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, name)
    fig.savefig(path, dpi=150)
    print("wrote", os.path.relpath(path, ROOT))


# ---------------------------------------------------------------- 1 · saliency on the rickshaw

def saliency_rickshaw():
    """Crop the scan and the two importance views out of notebook 10's figure; add a plain-language legend."""
    from matplotlib import cm, colors
    from PIL import Image

    plt = plt_big()
    img = np.asarray(Image.open(os.path.join(NB10, "figures/saliency_Rickshaw_001_Cleaned.png")).convert("RGB"))
    # panel boxes in notebook 10's 2250 x 570 figure (inside the frames)
    panels = [(img[119:463, 26:501], "the scan"), (img[119:463, 600:1076], "importance, front"),
              (img[102:480, 1255:1569], "importance, side")]
    drops = pd.read_csv(os.path.join(NB10, "saliency_drops.csv")).set_index("scan").loc["Rickshaw_001_Cleaned.ply"]
    vmax = drops.filter(like="region_").abs().max()

    fig = plt.figure(figsize=(13.33, 7.5))
    title(fig, "Where does our model look on a real rickshaw?",
          f"Our head: rickshaw, {drops.base_p:.0%} sure.  Cut out one of 16 regions at a time and watch that number.")
    lefts, widths = [0.02, 0.35, 0.68], [0.31, 0.31, 0.24]
    for (im, label), left, w in zip(panels, lefts, widths):
        ax = fig.add_axes([left, 0.2, w, 0.58])
        ax.imshow(im)
        ax.set_axis_off()
        ax.set_title(label, fontsize=BIG, color=charts.INK)
    cax = fig.add_axes([0.25, 0.1, 0.5, 0.035])
    bar = fig.colorbar(cm.ScalarMappable(colors.Normalize(-vmax * 100, vmax * 100), "coolwarm"), cax=cax,
                       orientation="horizontal")
    bar.set_ticks([-vmax * 100, 0, vmax * 100], labels=[f"{-vmax * 100:.0f}", "0", f"{vmax * 100:.0f}"])
    bar.ax.tick_params(labelsize=BIG - 4)
    fig.text(0.24, 0.117, "removing it makes the\nhead MORE sure", ha="right", va="center", fontsize=BIG - 6,
             color=charts.INK_2)
    fig.text(0.76, 0.117, "removing it lowers the\nhead's confidence (points)", ha="left", va="center",
             fontsize=BIG - 6, color=charts.INK_2)
    fig.text(0.5, 0.025, "Strongest region: the hood/canopy. One scan; the biggest single drop is only "
             f"{vmax * 100:.0f} points, so the map is a hint, not proof.", ha="center", fontsize=BIG - 6,
             color=charts.INK)
    save(fig, "slide_saliency_rickshaw.png")
    plt.close(fig)


# ---------------------------------------------------------------- 2 · point-drop test

def point_drop():
    plt = plt_big()
    curves = pd.read_csv(os.path.join(NB10, "point_drop_curves.csv"))
    base = pd.read_csv(os.path.join(NB10, "saliency_drops.csv")).set_index("scan")
    shown = [("Rickshaw_001_Cleaned.ply", "Rickshaw (head: rickshaw ✓)"),
             ("Thela_Gari_1_cleaned.ply", "Thela gari (head: rehal ✗)")]
    fig, axes = plt.subplots(1, 2, figsize=(13.33, 7.5), sharey=True)
    fig.subplots_adjust(left=0.09, right=0.98, top=0.76, bottom=0.25, wspace=0.08)
    for ax, (scan, label) in zip(axes, shown):
        c = curves[curves.scan == scan]
        p0 = float(base.loc[scan, "base_p"])
        rnd = c[c.order.str.startswith("random")].pivot(index="removed", columns="order", values="p")
        x = [0] + list(rnd.index)
        lo, hi = [p0] + list(rnd.min(axis=1)), [p0] + list(rnd.max(axis=1))
        ax.fill_between(x, lo, hi, color=charts.NEUTRAL, alpha=0.45, lw=0)
        ax.plot(x, [p0] + list(rnd.mean(axis=1)), color=charts.INK_2, lw=2.5, ls="--")
        imp = c[c.order == "important first"].sort_values("removed")
        ax.plot([0] + list(imp.removed), [p0] + list(imp.p), color=charts.NEGATIVE, lw=4, marker="o", ms=10,
                mec=WHITE, mew=2)
        end_imp, end_rnd = imp.p.iloc[-1], rnd.mean(axis=1).iloc[-1]
        ax.text(4.15, end_imp - 0.02, f"important\nfirst\n{p0:.2f} → {end_imp:.2f}", va="center", fontsize=BIG - 7,
                color=charts.NEGATIVE, fontweight="bold")
        ax.text(4.15, end_rnd + 0.04, f"random\n{p0:.2f} → {end_rnd:.2f}", va="center",
                fontsize=BIG - 7, color=charts.INK_2)
        ax.set_title(label, fontsize=BIG, color=charts.INK, pad=12)
        ax.set_xticks(range(5))
        ax.set_xlim(-0.2, 6.2)
        ax.set_xlabel("regions removed (of 16)")
        ax.yaxis.grid(True)
        ax.set_axisbelow(True)
    axes[0].set_ylim(0.6, 1.0)
    axes[0].set_ylabel("head's confidence in its answer")
    title(fig, "Cutting 'important' regions first hurts more, a little",
          "Notebook 10's point-drop test. Grey band = 3 random removal orders.")
    fig.text(0.02, 0.06, "2 scans, 3 random orders each: too few for a significance test. After removing a quarter "
             "of the object\nthe head still gives the same answer, so it doesn't hang on one part.",
             fontsize=BIG - 6, color=charts.INK)
    save(fig, "slide_point_drop.png")
    plt.close(fig)


# ---------------------------------------------------------------- 3 · unseen objects table

def unseen_table():
    plt = plt_big()
    per = pd.read_csv(os.path.join(NB10, "unseen_per_scan.csv"))
    ans = pd.read_csv(os.path.join(NB10, "pointllm_answers.csv"))
    gate = pd.read_csv(os.path.join(GATE, "unseen_heldout_per_scan.csv"))
    rows = [("hari", "hari (clay plate)", "a flat, circular disc"),
            ("matir_cup", "matir cup (clay cup)", "a cup shaped like a mug"),
            ("wooden_benched", "wooden bench", "a gray, rectangular bench"),
            ("matir_jug", "matir jug (clay jug)", "a cartoon-style ornament")]
    # 'what is this?' answers that NAME the object. For the bench notebook 10 only accepted "wooden benched", so we
    # also count "bench" (our re-reading; the CSV keeps the original verdict).
    extra = {"wooden_benched": r"\bbench(es)?\b"}
    cells = []
    for cls, label, quote in rows:
        p = per[per.cls == cls]
        a = ans[(ans.cls == cls) & (ans.question == "what")]
        named = (a.verdict == "named") | a.answer.str.contains(extra.get(cls, r"$^"), case=False, regex=True)
        shape = (a.verdict == "shape") & ~named
        picks = p.head_pick.value_counts()
        pick = ", ".join(f"{k} {v}" for k, v in picks.head(2).items()) + (" …" if len(picks) > 2 else "")
        g = gate[gate.cls == cls]
        cells.append([f"{label}\n{len(p)} scan{'s' if len(p) > 1 else ''}",
                      f"\"{quote}\"\nnames it {named.sum()}/{len(a)}" + (f", shape {shape.sum()}" if shape.sum() else ""),
                      f"{pick}\n≥50 % sure on {(p.head_conf >= 0.5).sum()}/{len(p)}",
                      f"{g['rejected: notebook 09 line'].sum()}/{len(g)}",
                      f"{g['rejected: kNN-5 to synthetic + real local scans'].sum()}/{len(g)}"])
    fig = plt.figure(figsize=(13.33, 7.5))
    title(fig, "Objects nobody taught the system",
          "Notebook 10: real scans the head never trained on. Both gates' lines were drawn without them.")
    ax = fig.add_axes([0.02, 0.1, 0.96, 0.7])
    ax.set_axis_off()
    head = ["object", "PointLLM alone\n(\"What is this?\", 2 seeds)", "our head is forced to say",
            "rejected by\nold gate", "rejected by\nnew gate"]
    t = ax.table(cellText=cells, colLabels=head, loc="upper center", cellLoc="left", colLoc="left",
                 colWidths=[0.2, 0.31, 0.25, 0.12, 0.12])
    t.auto_set_font_size(False)
    t.set_fontsize(BIG - 6)
    t.scale(1, 5.2)
    for (r, c), cell in t.get_celld().items():
        cell.set_edgecolor(charts.GRID)
        cell.PAD = 0.03
        if r == 0:
            cell.set_text_props(fontweight="bold", color=charts.INK)
            cell.set_facecolor("#f1f0ec")
    fig.text(0.02, 0.02, "The head always picks one of its 7 local classes: that is why a gate is needed.\n"
             "Old gate = line set on synthetic data; new gate = recalibrated on real scans.\n"
             "Bench: we count \"bench\" as naming it (notebook 10's word list missed it).",
             fontsize=BIG - 8, color=charts.INK_2)
    save(fig, "slide_unseen_table.png")
    plt.close(fig)


# ---------------------------------------------------------------- 4 · gate trade-off

def gate_tradeoff():
    plt = plt_big()
    old = pd.read_csv(os.path.join(GATE, "notebook09_line.csv")).set_index("role")
    s = pd.read_csv(os.path.join(GATE, "summary.csv"))
    s = s[s.method == "kNN-5 to synthetic + real local scans"].set_index("role")
    scans = pd.read_csv(os.path.join(GATE, "scores_per_scan.csv"))
    uns = pd.read_csv(os.path.join(GATE, "unseen_heldout_per_scan.csv"))
    n_u = len(uns)
    groups = [
        ("our local scans", int(old.loc["local", "n"]), "answered right",
         old.loc["local", "system_right"], list(s.loc["local", ["system_right_median", "system_right_min", "system_right_max"]]),
         scans[scans.role == "local"].answer_right.sum()),
        ("everyday objects", int(old.loc["everyday", "n"]), "answered right",
         old.loc["everyday", "system_right"],
         list(s.loc["everyday", ["system_right_median", "system_right_min", "system_right_max"]]),
         scans[scans.role == "everyday"].answer_right.sum()),
        ("unseen, held out", n_u, "flagged 'not ours'",
         uns["rejected: notebook 09 line"].sum(),
         [uns["rejected: kNN-5 to synthetic + real local scans"].sum()] * 3, n_u),
    ]
    fig, ax = plt.subplots(figsize=(13.33, 7.5))
    fig.subplots_adjust(left=0.08, right=0.98, top=0.74, bottom=0.22)
    w = 0.36
    for i, (name, n, what, before, after, ceiling) in enumerate(groups):
        b, (a, lo, hi) = before / n, [v / n for v in after]
        ax.bar(i - w / 2 - 0.01, b, w, color=charts.NEUTRAL)
        ax.bar(i + w / 2 + 0.01, a, w, color=charts.HIGHLIGHT)
        if hi > lo:
            ax.errorbar(i + w / 2 + 0.01, a, yerr=[[a - lo], [hi - a]], color=charts.INK, capsize=6, lw=2)
        ax.text(i - w / 2 - 0.01, b - 0.08, f"{before:.0f}/{n}", ha="center", fontsize=BIG - 2, color=charts.INK)
        ax.text(i + w / 2 + 0.01, lo - 0.08, f"{after[0]:.0f}/{n}", ha="center", fontsize=BIG - 2,
                color=WHITE, fontweight="bold")
        if ceiling < n:
            ax.hlines(ceiling / n, i - w - 0.04, i + w + 0.04, colors=charts.INK, linestyles=":", lw=2)
            ax.text(i, ceiling / n + 0.025, f"best possible {ceiling:.0f}", ha="center", fontsize=BIG - 8,
                    color=charts.INK)
    ax.set_xticks(range(3), [f"{g[0]} ({g[1]})\n{g[2]}" for g in groups], fontsize=BIG - 4)
    ax.set_ylim(0, 1.12)
    ax.set_yticks([0, 0.5, 1], ["0 %", "50 %", "100 %"])
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=charts.NEUTRAL, label="old gate (line set on synthetic data)"),
                       Patch(color=charts.HIGHLIGHT, label="new gate (real local scans as references)")],
              loc="upper left", bbox_to_anchor=(0, 1.2), ncol=2, frameon=False)
    title(fig, "New gate: better on our objects, worse on unseen ones", size=TITLE - 4)
    fig.text(0.02, 0.025, "Local + everyday: 5-fold CV × 20 repeats, whiskers = lowest/highest repeat.\n"
             "Unseen = hari, matir cup, matir jug, wooden bench: never used to draw either line.",
             fontsize=BIG - 8, color=charts.INK_2)
    save(fig, "slide_gate_tradeoff.png")
    plt.close(fig)


if __name__ == "__main__":
    saliency_rickshaw()
    point_drop()
    unseen_table()
    gate_tradeoff()
