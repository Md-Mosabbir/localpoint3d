"""Recalibrate the "is it one of ours?" gate on real scans, with cross-validation (CPU only, no torch).

Notebook 09 drew the gate's line on synthetic (TripoSR) validation clouds. Real scans sit farther from the synthetic
training clouds, so the line rejected half of our real local scans. Here we:

1. compute several gate scores for the 60 real scans (43 local, 17 everyday), higher = "less like ours";
2. draw each score's line on real scans, but with repeated stratified k-fold cross-validation, so a scan is never
   judged by a line that was drawn using it;
3. report the gate's and the full system's accuracy per group as a range across folds and repeats;
4. save an ROC figure and a system-accuracy figure for the slides.

Inputs (nothing here goes into git except the output tables and figures):
    --fingerprints  folder with notebook 06's fingerprints.npz + cloud_info.csv (Kaggle dataset localpoint3d-fingerprints-run1)
    --known         folder with notebook 09's known_fingerprints.npz + known_cloud_info.csv
    --tables        notebook 09's run folder with local_per_scan.csv + known_per_scan.csv (head and PointLLM verdicts)
    --out           output folder

Run:  uv run --no-project --with numpy,pandas,matplotlib,scikit-learn python src/gate_recalibration.py --fingerprints ... --known ... --tables ... --out ...
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

K = 5                  # neighbours for the kNN scores (same as notebook 09)
FOLDS = 5
REPEATS = 20
OLD_THRESHOLD = None   # read from notebook 09's summary.json


# ---------------------------------------------------------------- loading

def load(fp_dir, known_dir, tables_dir):
    """Synthetic training views, real views (local + everyday), and one row per real scan with what we know about it."""
    vectors = np.load(os.path.join(fp_dir, "fingerprints.npz"))["vectors"]
    info = pd.read_csv(os.path.join(fp_dir, "cloud_info.csv"))
    train = info.split == "train"

    local = info[info.split == "test"]
    local_scans = local.path.map(os.path.basename).to_numpy()

    known_x = np.load(os.path.join(known_dir, "known_fingerprints.npz"))["vectors"]
    known_scans = pd.read_csv(os.path.join(known_dir, "known_cloud_info.csv")).scan.to_numpy()

    real_x = np.vstack([vectors[local.index], known_x])
    real_scan = np.concatenate([local_scans, known_scans])

    loc = pd.read_csv(os.path.join(tables_dir, "local_per_scan.csv"))
    kno = pd.read_csv(os.path.join(tables_dir, "known_per_scan.csv"))
    scans = pd.concat([
        pd.DataFrame({"scan": loc.scan, "role": "local", "cls": loc["true"], "answer_right": loc.head_right,
                      "msp": loc.head_conf, "nb09_distance": loc.gate_distance}),
        pd.DataFrame({"scan": kno.scan, "role": "everyday", "cls": kno.cls, "answer_right": kno.pointllm_right,
                      "msp": kno.head_conf, "nb09_distance": kno.gate_distance}),
    ], ignore_index=True)
    # answer_right = what the system says if the gate routes the scan correctly:
    #   local scan    -> the head answers  (head_right from notebook 09)
    #   everyday scan -> PointLLM answers  (pointllm_right from notebook 09)
    scans["answer_right"] = scans.answer_right.astype(bool)
    assert set(scans.scan) == set(real_scan), "scan names in the tables and the fingerprints don't match"
    return vectors[train.to_numpy()], info[train].reset_index(drop=True), real_x, real_scan, scans


# ---------------------------------------------------------------- scores (higher = less like our local objects)

def unit(x, mean, std):
    """Standardise with the synthetic training mean/std, then scale to length 1 (as open_set.unit)."""
    z = (x - mean) / std
    return z / np.linalg.norm(z, axis=1, keepdims=True)


def per_scan(view_values, view_scan, scans):
    """Average a per-view number over each scan's views (the views are 10 random samplings of one scan)."""
    s = pd.Series(view_values).groupby(view_scan).mean()
    return s.reindex(scans).to_numpy()


def fixed_scores(train_x, train_info, real_x, real_scan, scans):
    """Scores that only use synthetic training data, so they need no cross-validation (only their line does)."""
    mean, std = train_x.mean(axis=0), train_x.std(axis=0) + 1e-6
    ref = unit(train_x, mean, std)
    q = unit(real_x, mean, std)
    sims = q @ ref.T                                   # cosine similarity of every real view to every training view
    top = -np.sort(-sims, axis=1)[:, :K]

    # Mahalanobis (Lee et al., 2018): distance to the nearest class centre, measured with the classes' shared spread.
    from sklearn.covariance import LedoitWolf          # Ledoit-Wolf = covariance with automatic shrinkage (384 dims)
    classes = train_info.cls.to_numpy()
    centres = {c: ref[classes == c].mean(axis=0) for c in np.unique(classes)}
    resid = ref - np.stack([centres[c] for c in classes])
    precision = LedoitWolf().fit(resid).precision_
    maha = np.min([np.einsum("ij,jk,ik->i", q - m, precision, q - m) for m in centres.values()], axis=0)

    names = scans.scan.to_numpy()
    return {
        "kNN-5 to synthetic (notebook 09)": per_scan(1 - top.mean(axis=1), real_scan, names),
        "nearest synthetic neighbour (1-NN)": per_scan(1 - top[:, 0], real_scan, names),
        "Mahalanobis to class centres": per_scan(maha, real_scan, names),
        "head confidence (MSP)": 1 - scans.msp.to_numpy(),
    }, (q, ref)


def knn_with_real(q, ref, real_scan, scans, query_scans, ref_scans):
    """kNN-5 to synthetic training views PLUS the views of real local scans in `ref_scans`.

    A scan is never its own reference: its own views are masked out. This is how real scans recalibrate the
    *score* itself, not only the line. Returns one score per scan in query_scans.
    """
    names = scans.scan.to_numpy()
    syn = q @ ref.T
    real_ref = np.isin(real_scan, list(ref_scans))
    rr = q @ q[real_ref].T
    rr[real_scan[:, None] == real_scan[real_ref][None, :]] = -np.inf     # never compare a scan with itself
    sims = np.hstack([syn, rr])
    top = -np.sort(-sims, axis=1)[:, :K]
    s = per_scan(1 - top.mean(axis=1), real_scan, names)
    return pd.Series(s, index=names).loc[list(query_scans)].to_numpy()


# ---------------------------------------------------------------- drawing the line

def best_line(score, should_reject):
    """The line with the best balanced accuracy (Youden's J): mean of 'local kept' and 'everyday rejected'."""
    values = np.unique(score)
    cuts = np.concatenate([[values[0] - 1e-9], (values[:-1] + values[1:]) / 2, [values[-1] + 1e-9]])
    j = [((score <= c) & ~should_reject).sum() / max((~should_reject).sum(), 1)
         + ((score > c) & should_reject).sum() / max(should_reject.sum(), 1) for c in cuts]
    return float(cuts[int(np.argmax(j))])


def auroc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    return float((pos[:, None] > neg[None, :]).mean() + (pos[:, None] == neg[None, :]).mean() / 2)


# ---------------------------------------------------------------- cross-validation

def cross_validate(scores, q, ref, real_scan, scans, seed_count=REPEATS):
    from sklearn.model_selection import StratifiedKFold

    names = scans.scan.to_numpy()
    reject = (scans.role == "everyday").to_numpy()
    rows, oof = [], []
    methods = list(scores) + ["kNN-5 to synthetic + real local scans"]
    kept = {m: np.zeros(len(names)) for m in methods}     # how often each scan was judged "ours" (out of fold)
    for rep in range(seed_count):
        folds = StratifiedKFold(FOLDS, shuffle=True, random_state=rep).split(names, scans.role)
        oof_rep = {m: np.full(len(names), np.nan) for m in methods}
        for fold, (tr, te) in enumerate(folds):
            for m in methods:
                if m in scores:
                    s_tr, s_te = scores[m][tr], scores[m][te]
                else:
                    # references = the local scans of the training folds; training scores leave each scan out of its own refs
                    local_tr = set(names[tr][~reject[tr]])
                    s_tr = knn_with_real(q, ref, real_scan, scans, names[tr], local_tr)
                    s_te = knn_with_real(q, ref, real_scan, scans, names[te], local_tr)
                line = best_line(s_tr, reject[tr])
                oof_rep[m][te] = s_te
                said_ours = s_te <= line
                kept[m][te] += said_ours
                for role in ["local", "everyday"]:
                    m_role = (scans.role.to_numpy()[te] == role)
                    routed_ok = said_ours[m_role] if role == "local" else ~said_ours[m_role]
                    rows.append({"method": m, "repeat": rep, "fold": fold, "role": role, "line": line,
                                 "n": int(m_role.sum()), "gate_right": int(routed_ok.sum()),
                                 "system_right": int((routed_ok & scans.answer_right.to_numpy()[te][m_role]).sum())})
        for m in methods:
            oof.append({"method": m, "repeat": rep,
                        "auroc": auroc(oof_rep[m][reject], oof_rep[m][~reject]), "scores": oof_rep[m]})
    kept_share = pd.DataFrame({m: np.round(k / seed_count, 2) for m, k in kept.items()}, index=names)
    return pd.DataFrame(rows), oof, kept_share


def old_line_rows(scans, line):
    """The gate as notebook 09 ran it: same score, line from synthetic validation clouds. No fitting on real scans."""
    said_ours = scans.nb09_distance.to_numpy() <= line
    out = []
    for role in ["local", "everyday"]:
        m = (scans.role == role).to_numpy()
        ok = said_ours[m] if role == "local" else ~said_ours[m]
        out.append({"role": role, "n": int(m.sum()), "gate_right": int(ok.sum()),
                    "system_right": int((ok & scans.answer_right.to_numpy()[m]).sum())})
    return pd.DataFrame(out)


def summarise(folds_df, oof):
    """Per method and group: totals per repeat (all 5 test folds together) and per-fold shares, as ranges."""
    au = pd.DataFrame([{k: v for k, v in o.items() if k != "scores"} for o in oof])
    per_rep = folds_df.groupby(["method", "repeat", "role"])[["n", "gate_right", "system_right"]].sum().reset_index()
    per_fold = folds_df.assign(gate_share=folds_df.gate_right / folds_df.n,
                               system_share=folds_df.system_right / folds_df.n)
    rows = []
    for (m, role), g in per_rep.groupby(["method", "role"]):
        f = per_fold[(per_fold.method == m) & (per_fold.role == role)]
        a = au[au.method == m].auroc
        rows.append({
            "method": m, "role": role, "scans": int(g.n.iloc[0]),
            "auroc_median": round(a.median(), 3), "auroc_min": round(a.min(), 3), "auroc_max": round(a.max(), 3),
            "gate_right_median": g.gate_right.median(), "gate_right_min": g.gate_right.min(), "gate_right_max": g.gate_right.max(),
            "system_right_median": g.system_right.median(), "system_right_min": g.system_right.min(),
            "system_right_max": g.system_right.max(),
            "fold_system_share_p10": round(f.system_share.quantile(0.1), 2),
            "fold_system_share_median": round(f.system_share.median(), 2),
            "fold_system_share_p90": round(f.system_share.quantile(0.9), 2),
            "line_median": round(f.line.median(), 4),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- figures

def roc_points(score, reject):
    """ROC with 'ours' as the positive class: x = everyday scans let through, y = local scans kept."""
    cuts = np.concatenate([[-np.inf], np.sort(np.unique(score)), [np.inf]])
    x = [((score <= c) & reject).sum() / reject.sum() for c in cuts]
    y = [((score <= c) & ~reject).sum() / (~reject).sum() for c in cuts]
    return np.array(x), np.array(y)


def roc_figure(oof, chosen, scans, old_line, path):
    import charts
    plt = charts._plt()
    reject = (scans.role == "everyday").to_numpy()
    au = pd.DataFrame([{k: v for k, v in o.items() if k != "scores"} for o in oof])
    shown = [("kNN-5 to synthetic (notebook 09)", charts.NEUTRAL, "notebook 09's score"),
             ("head confidence (MSP)", charts.NEGATIVE, "head confidence"),
             (chosen, charts.HIGHLIGHT, "chosen")]
    if chosen == "kNN-5 to synthetic (notebook 09)":
        shown = shown[1:]
    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    ax.plot([0, 1], [0, 1], color=charts.GRID, lw=1.5, ls="--")
    ax.text(0.62, 0.55, "coin flip", color=charts.INK_2, fontsize=9, rotation=40)
    for name, colour, tag in shown:
        a = au[au.method == name]
        rep = int(a.iloc[(a.auroc - a.auroc.median()).abs().argmin()]["repeat"])   # the median repeat
        s = next(o["scores"] for o in oof if o["method"] == name and o["repeat"] == rep)
        x, y = roc_points(s, reject)
        ax.plot(x, y, color=colour, lw=2.4 if tag == "chosen" else 2, drawstyle="steps-post",
                label=f"{name}  (AUROC {a.auroc.median():.2f}, range {a.auroc.min():.2f}–{a.auroc.max():.2f})")
    # notebook 09's old line, as one point
    d = scans.nb09_distance.to_numpy()
    ox, oy = ((d <= old_line) & reject).sum() / reject.sum(), ((d <= old_line) & ~reject).sum() / (~reject).sum()
    ax.plot(ox, oy, "o", ms=9, color=charts.INK, mec=charts.SURFACE, mew=2)
    ax.annotate("notebook 09's line\n(set on synthetic data)", (ox, oy), xytext=(0.18, oy - 0.12),
                fontsize=9, color=charts.INK, arrowprops=dict(arrowstyle="-", color=charts.INK_2, lw=0.8))
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("everyday objects wrongly let through (share of 17)")
    ax.set_ylabel("our local scans correctly kept (share of 43)")
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", fontsize=8.5)
    charts._titles(fig, "Which score best tells our objects from everyday ones?",
                   f"Real scans only, out-of-fold scores ({FOLDS}-fold CV, median of {REPEATS} repeats). Top left is best.")
    charts.save(fig, path)
    plt.close(fig)


def system_figure(summary, chosen, old, scans, path):
    """Full-system accuracy per group: notebook 09 vs the recalibrated gate, with the range across repeats.

    A dashed line marks the best any gate could do: the share the answering model (head or PointLLM) gets right.
    """
    import charts
    plt = charts._plt()
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    groups = [("local", "our local scans (43)"), ("everyday", "everyday objects (17)")]
    width = 0.36
    for i, (role, label) in enumerate(groups):
        n = int(old[old.role == role].n.iloc[0])
        before = old[old.role == role].system_right.iloc[0] / n
        r = summary[(summary.method == chosen) & (summary.role == role)].iloc[0]
        after, lo, hi = r.system_right_median / n, r.system_right_min / n, r.system_right_max / n
        ax.bar(i - width / 2 - 0.01, before, width, color=charts.NEUTRAL)
        ax.bar(i + width / 2 + 0.01, after, width, color=charts.HIGHLIGHT)
        ax.errorbar(i + width / 2 + 0.01, after, yerr=[[after - lo], [hi - after]], color=charts.INK, capsize=4, lw=1.2)
        ax.text(i - width / 2 - 0.01, before - 0.06, f"{before:.0%}", ha="center", fontsize=11, color=charts.INK,
                fontweight="bold")
        ax.text(i + width / 2 + 0.01, lo - 0.07, f"{after:.0%}", ha="center", fontsize=11, color="white",
                fontweight="bold")
        ceiling = scans[scans.role == role].answer_right.mean()
        ax.hlines(ceiling, i - width - 0.03, i + width + 0.03, colors=charts.INK_2, linestyles="--", lw=1.2)
        ax.text(i + width + 0.05, ceiling, f"best possible\n{ceiling:.0%}", va="center", fontsize=8.5,
                color=charts.INK_2)
    ax.set_xticks([0, 1], [g[1] for g in groups])
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("answered correctly by the full system")
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=charts.NEUTRAL, label="notebook 09 line (synthetic)"),
                       Patch(color=charts.HIGHLIGHT, label=f"recalibrated on real scans: {chosen}")],
              loc="upper right", fontsize=8.5)
    charts._titles(fig, "Recalibrating the gate on real scans",
                   f"Bars = median over {REPEATS} repeats of {FOLDS}-fold CV; whiskers = lowest and highest repeat.")
    charts.save(fig, path)
    plt.close(fig)


# ---------------------------------------------------------------- main

def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--fingerprints", required=True)
    p.add_argument("--known", required=True)
    p.add_argument("--tables", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)

    train_x, train_info, real_x, real_scan, scans = load(a.fingerprints, a.known, a.tables)
    old_line = json.load(open(os.path.join(a.tables, "summary.json")))["gate"]["threshold"]
    scores, (q, ref) = fixed_scores(train_x, train_info, real_x, real_scan, scans)

    # sanity check: our recomputed notebook-09 score must match the one notebook 09 wrote
    diff = np.abs(scores["kNN-5 to synthetic (notebook 09)"] - scans.nb09_distance.to_numpy()).max()
    print(f"recomputed notebook 09 distance vs its table: largest difference {diff:.4f}")
    assert diff < 1e-3, "the recomputed gate score doesn't match notebook 09: wrong fingerprints file?"

    folds_df, oof, kept_share = cross_validate(scores, q, ref, real_scan, scans)
    summary = summarise(folds_df, oof)
    old = old_line_rows(scans, old_line)
    # best median AUROC; on a tie keep the simpler score (the order of `scores`, notebook 09's own score first)
    order = list(scores) + ["kNN-5 to synthetic + real local scans"]
    ranked = summary[summary.role == "local"].assign(simple=lambda d: d.method.map(order.index))
    chosen = ranked.sort_values(["auroc_median", "simple"], ascending=[False, True]).method.iloc[0]

    print(f"\nnotebook 09 as run (line {old_line:.4f}):")
    print(old.to_string(index=False))
    print(f"\ncross-validated ({FOLDS}-fold x {REPEATS} repeats):")
    print(summary.to_string(index=False))
    print(f"\nchosen score (highest median AUROC): {chosen}")

    folds_df.to_csv(os.path.join(a.out, "folds.csv"), index=False)
    summary.to_csv(os.path.join(a.out, "summary.csv"), index=False)
    old.to_csv(os.path.join(a.out, "notebook09_line.csv"), index=False)
    per_scan = scans[["scan", "role", "cls", "answer_right"]].copy()
    for m, s in scores.items():
        per_scan[m] = np.round(s, 4)
    per_scan.to_csv(os.path.join(a.out, "scores_per_scan.csv"), index=False)

    # per object: how often its scans were judged "ours" (out of fold), and how many other real scans share its class
    kept = kept_share.add_prefix("kept: ").reset_index(names="scan").merge(scans[["scan", "role", "cls"]], on="scan")
    kept["object"] = kept.scan.str.replace(r"_\d+_cleaned\.ply$", "", regex=True, case=False)
    kept["other_real_scans_same_class"] = (kept.groupby("cls").scan.transform("count") - 1).where(kept.role == "local")
    # (only local scans are ever references, so the column is empty for everyday objects)
    cols = ["kept: kNN-5 to synthetic (notebook 09)", "kept: kNN-5 to synthetic + real local scans"]
    per_object = kept.groupby(["role", "object"]).agg(scans=("scan", "count"), label=("cls", "first"),
                                                      other_real_scans_same_class=("other_real_scans_same_class", "first"),
                                                      **{c.replace("kept: ", "kept_"): (c, "mean") for c in cols}).round(2)
    print("\nshare of CV repeats in which each object's scans were judged 'ours':")
    print(per_object.to_string())
    kept.to_csv(os.path.join(a.out, "kept_per_scan.csv"), index=False)
    per_object.to_csv(os.path.join(a.out, "kept_per_object.csv"))
    json.dump({"folds": FOLDS, "repeats": REPEATS, "k": K, "old_line": old_line, "chosen": chosen,
               "scans": {"local": int((scans.role == "local").sum()), "everyday": int((scans.role == "everyday").sum())}},
              open(os.path.join(a.out, "settings.json"), "w"), indent=2)
    os.makedirs(os.path.join(a.out, "figures"), exist_ok=True)
    roc_figure(oof, chosen, scans, old_line, os.path.join(a.out, "figures", "gate_roc.png"))
    system_figure(summary, chosen, old, scans, os.path.join(a.out, "figures", "system_before_after.png"))


if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))     # so `import charts` finds src/charts.py
    main()
