"""Map of PointLLM's shape fingerprints: synthetic training clouds, our real local scans, everyday and unseen objects.

Every scan or mesh becomes one point. Close points = the frozen encoder sees the shapes as similar. The 384 numbers per
fingerprint are squeezed to 2 with UMAP and with t-SNE (same seed). Both only *draw* the picture: every number in the
tables is measured in the original 384-number space, never in 2D (2D maps stretch and squash distances).

What the map is for:
1. **The real-vs-synthetic gap.** The head and the old gate learned from synthetic (TripoSR) clouds. How far do our real
   scans of a class sit from that class's synthetic clouds, compared with how far the synthetic clouds sit from each
   other? (This is why notebook 09's gate, drawn on synthetic data, rejected most real local scans.)
2. **Where unseen objects land.** For each unseen scan (wooden bench, hari, matir cup, matir jug, and whatever new unseen
   classes the unseen file holds): which local class is it nearest to, by class centre and by its 5 nearest neighbours?

Hari is counted as unseen, never as local (as in src/gate_recalibration.py): localpoint3d-fingerprints-run1 still labels
the hari scans patil, but hari had no training data.

Inputs (a folder or the .npz file itself; the .csv next to it is found automatically):
    --fingerprints  localpoint3d-fingerprints-run1: fingerprints.npz + cloud_info.csv (synthetic training + real local)
    --known         notebook 09's run: known_fingerprints.npz + known_cloud_info.csv (everyday objects)
    --unseen        notebook 10's run: unseen_fingerprints.npz + unseen_cloud_info.csv (+ unseen_per_scan.csv)
    --unseen-classes  optional comma list, only these unseen classes (default: every unseen class in the file)
    --out           output folder (default results/embedding_map)

Run (CPU, a minute or two):
    uv run --no-project --with numpy,pandas,matplotlib,scikit-learn,umap-learn,adjustText python src/embedding_map.py \
        --fingerprints <folder> --known <folder> --unseen <folder>

Writes to --out: map_points.csv (2D positions, one row per scan/mesh), class_gap.csv, group_distances.csv,
unseen_nearest.csv, unseen_nearest_by_class.csv, summary.json, figures/ (UMAP and t-SNE, by group and by class),
and two 16:9 slide figures: slide_embedding_map.png and slide_real_vs_synthetic.png.
"""
import argparse
import json
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import charts  # noqa: E402  (repo colours)

K = 5
BACKGROUND = "#fbf8f3"     # warm white
ROLES = ["synthetic", "local", "everyday", "unseen"]
ROLE_LABEL = {"synthetic": "synthetic training clouds (TripoSR)", "local": "our real local scans",
              "everyday": "everyday objects (chair, cup, …)", "unseen": "unseen objects (never trained)"}
ROLE_STYLE = {"synthetic": dict(color="#c9c4b8", marker="o", s=22, alpha=0.7, zorder=1),
              "local": dict(color=charts.HIGHLIGHT, marker="o", s=95, edgecolor="white", linewidth=1.2, zorder=3),
              "everyday": dict(color=charts.ROLE_COLOURS["same_family"], marker="s", s=85, edgecolor="white",
                               linewidth=1.2, zorder=3),
              "unseen": dict(color=charts.NEGATIVE, marker="*", s=320, edgecolor=charts.INK, linewidth=0.8, zorder=4)}
PRETTY = {"wooden_benched": "wooden bench", "thela_gari": "thela gari", "matir_cup": "matir cup",
          "matir_jug": "matir jug", "hurricane_lamp": "hurricane lamp", "sheel_pata": "sheel pata"}


def pretty(cls):
    return PRETTY.get(cls, cls.replace("_", " "))


def object_name(scan):
    """'Thela_Gari_1_cleaned.ply' -> 'thela_gari', 'Hari_001_Cleaned.ply' -> 'hari'."""
    return re.sub(r"_\d+_cleaned\.(ply|obj|glb)$", "", os.path.basename(scan), flags=re.IGNORECASE).lower()


# ---------------------------------------------------------------- loading

def npz_and_folder(path, npz_name):
    """Accept the folder or the .npz itself; return (npz path, folder)."""
    if os.path.isdir(path):
        return os.path.join(path, npz_name), path
    return path, os.path.dirname(os.path.abspath(path))


def load(fp_path, known_path, unseen_path="", drop=("hari",), unseen_classes=None, synthetic_splits=("train",),
         untrained=("matir_jug",), groups=("near", "far")):
    """One row per fingerprint (view) with role, class and object id, plus the (n, 384) array.

    Same selection as notebooks 09/10: only the near/far groups, and matir_jug left out of training (the head never
    learned it), so its synthetic meshes are not on the map and its real scan counts as unseen.
    """
    npz, folder = npz_and_folder(fp_path, "fingerprints.npz")
    vectors = np.load(npz)["vectors"]
    info = pd.read_csv(os.path.join(folder, "cloud_info.csv"))
    assert len(info) == len(vectors), "fingerprints.npz and cloud_info.csv have different lengths"
    if "group" in info:
        info = info[info.group.isin(groups)]
    parts = []

    syn = info[info.split.isin(synthetic_splits) & ~info.cls.isin(untrained)]
    parts.append(pd.DataFrame({"row": syn.index, "role": "synthetic", "cls": syn.cls.to_numpy(),
                               "object": syn.path.to_numpy(), "source": "fingerprints"}))
    test = info[info.split == "test"]
    test_obj = test.path.map(object_name)
    not_ours = test_obj.isin(drop) | test.cls.isin(untrained)
    local = test[~not_ours]
    parts.append(pd.DataFrame({"row": local.index, "role": "local", "cls": local.cls.to_numpy(),
                               "object": local.path.map(os.path.basename).to_numpy(), "source": "fingerprints"}))
    dropped = test[not_ours]      # hari (labelled patil in this dataset) and matir_jug: counted as unseen here
    x = [vectors]
    offset = len(vectors)

    npz, folder = npz_and_folder(known_path, "known_fingerprints.npz")
    kx = np.load(npz)["vectors"]
    kinfo = pd.read_csv(os.path.join(folder, "known_cloud_info.csv"))
    assert len(kinfo) == len(kx), "known_fingerprints.npz and known_cloud_info.csv have different lengths"
    parts.append(pd.DataFrame({"row": np.arange(len(kx)) + offset, "role": "everyday", "cls": kinfo.cls.to_numpy(),
                               "object": kinfo.scan.to_numpy(), "source": "known"}))
    x.append(kx)
    offset += len(kx)
    everyday_scans, everyday_classes = set(kinfo.scan), set(kinfo.cls)

    unseen = []
    if unseen_path:
        npz, folder = npz_and_folder(unseen_path, "unseen_fingerprints.npz")
        ux = np.load(npz)["vectors"]
        uinfo = pd.read_csv(os.path.join(folder, "unseen_cloud_info.csv"))
        assert len(uinfo) == len(ux), "unseen_fingerprints.npz and unseen_cloud_info.csv have different lengths"
        if "part" in uinfo:
            uinfo = uinfo[uinfo.part == "unseen"]           # skip notebook 10's saliency clouds
        table = os.path.join(folder, "unseen_per_scan.csv")
        cls_of = pd.read_csv(table).set_index("scan").cls if os.path.exists(table) else pd.Series(dtype=str)
        cls = uinfo.scan.map(lambda s: cls_of.get(s, object_name(s)))
        # notebook 10 also re-tests the dataset's everyday scans: those are everyday, not unseen
        skip = uinfo.scan.isin(everyday_scans) | cls.isin(everyday_classes)
        if skip.any():
            print(f"unseen file: {uinfo.scan[skip].nunique()} scans of {sorted(cls[skip].unique())} are everyday "
                  "objects (already in the known file), left out of 'unseen'")
        uinfo, cls = uinfo[~skip], cls[~skip]
        unseen.append(pd.DataFrame({"row": uinfo.index.to_numpy() + offset, "role": "unseen", "cls": cls.to_numpy(),
                                    "object": uinfo.scan.to_numpy(), "source": "unseen"}))
        x.append(ux)
    # left-out local scans (hari) count as unseen, unless the unseen file already has the same scans
    have = set(unseen[0].object) if unseen else set()
    extra = dropped[~dropped.path.map(os.path.basename).isin(have)]
    if len(extra):
        cls = np.where(extra.path.map(object_name).isin(drop), extra.path.map(object_name), extra.cls)
        unseen.append(pd.DataFrame({"row": extra.index, "role": "unseen", "cls": cls,
                                    "object": extra.path.map(os.path.basename).to_numpy(), "source": "fingerprints"}))
    if unseen:
        u = pd.concat(unseen, ignore_index=True)
        if unseen_classes:
            missing = sorted(set(unseen_classes) - set(u.cls))
            if missing:
                print(f"⚠️ asked for unseen classes that aren't in the data, skipped: {missing}")
            u = u[u.cls.isin(unseen_classes)]
        parts.append(u)

    views = pd.concat(parts, ignore_index=True)
    return np.vstack(x), views


# ---------------------------------------------------------------- fingerprints per object (original 384-number space)

def unit(x, mean, std):
    """Standardise with the synthetic training mean/std, then length 1 (as the gate, src/open_set.py)."""
    z = (x - mean) / std
    return z / np.linalg.norm(z, axis=1, keepdims=True)


def per_object(x, views):
    """One fingerprint per scan or mesh: the mean of its views (several random samplings), scaled to length 1."""
    syn = views.role == "synthetic"
    mean, std = x[views.row[syn]].mean(axis=0), x[views.row[syn]].std(axis=0) + 1e-6
    q = unit(x[views.row.to_numpy()], mean, std)
    key = views.role + "|" + views.object
    objs = views.assign(key=key).groupby("key", sort=False).agg(role=("role", "first"), cls=("cls", "first"),
                                                                 object=("object", "first"), views=("row", "count"))
    vec = np.stack([q[(key == k).to_numpy()].mean(axis=0) for k in objs.index])
    vec /= np.linalg.norm(vec, axis=1, keepdims=True)
    return objs.reset_index(drop=True), vec


def cos_dist(a, b):
    return 1 - a @ b.T


def centre(v):
    c = v.mean(axis=0)
    return c / np.linalg.norm(c)


# ---------------------------------------------------------------- numbers

def class_gap(objs, vec):
    """Per local class: how far real scans sit from the synthetic clouds of their class, vs synthetic from synthetic."""
    rows = []
    syn_all = (objs.role == "synthetic").to_numpy()
    syn_classes = objs.cls[syn_all].to_numpy()
    for cls in sorted(objs.cls[objs.role == "local"].unique()):
        s = syn_all & (objs.cls == cls).to_numpy()
        r = ((objs.role == "local") & (objs.cls == cls)).to_numpy()
        if not s.any():
            continue
        ss = cos_dist(vec[s], vec[s])
        n = s.sum()
        rs = cos_dist(vec[r], vec[s])
        ro = cos_dist(vec[r], vec[syn_all & ~s])
        rr = cos_dist(vec[r], vec[r])
        nearest_syn = syn_classes[np.argmin(cos_dist(vec[r], vec[syn_all]), axis=1)]
        rows.append({
            "class": cls, "synthetic_meshes": int(n), "real_scans": int(r.sum()),
            "synthetic_to_synthetic": round(float(ss[~np.eye(n, dtype=bool)].mean()), 4) if n > 1 else np.nan,
            "real_to_synthetic_same_class": round(float(rs.mean()), 4),
            "real_to_synthetic_other_classes": round(float(ro.mean()), 4),
            "real_to_real": round(float(rr[~np.eye(len(rr), dtype=bool)].mean()), 4) if r.sum() > 1 else np.nan,
            "real_nearest_synthetic_is_own_class": int((nearest_syn == cls).sum()),
        })
    t = pd.DataFrame(rows)
    t["gap_ratio"] = (t.real_to_synthetic_same_class / t.synthetic_to_synthetic).round(2)
    return t


def group_distances(objs, vec):
    """Per group: distance of each object to its nearest synthetic training mesh (a scan is never its own neighbour)."""
    syn = (objs.role == "synthetic").to_numpy()
    d = cos_dist(vec, vec[syn])
    own = np.where(syn)[0]
    d[own, np.arange(len(own))] = np.inf        # a synthetic mesh is not its own nearest neighbour
    nearest = d.min(axis=1)
    knn = np.sort(d, axis=1)[:, :K].mean(axis=1)
    rows = []
    for role in ROLES:
        m = (objs.role == role).to_numpy()
        if m.any():
            rows.append({"group": role, "objects": int(m.sum()),
                         "nearest_synthetic_median": round(float(np.median(nearest[m])), 4),
                         "nearest_synthetic_mean": round(float(nearest[m].mean()), 4),
                         f"knn{K}_synthetic_median": round(float(np.median(knn[m])), 4)})
    return pd.DataFrame(rows)


def unseen_nearest(objs, vec, folder=""):
    """For each unseen scan: nearest local class by class centre (synthetic, real) and by its 5 nearest neighbours."""
    u = (objs.role == "unseen").to_numpy()
    if not u.any():
        return pd.DataFrame(), pd.DataFrame()
    syn = (objs.role == "synthetic").to_numpy()
    loc = (objs.role == "local").to_numpy()
    classes = sorted(objs.cls[syn].unique())
    syn_c = np.stack([centre(vec[syn & (objs.cls == c).to_numpy()]) for c in classes])
    real_classes = sorted(objs.cls[loc].unique())
    real_c = np.stack([centre(vec[loc & (objs.cls == c).to_numpy()]) for c in real_classes]) if real_classes else None
    ref = syn | loc                              # synthetic meshes + real local scans
    ref_cls, ref_role, ref_obj = objs.cls[ref].to_numpy(), objs.role[ref].to_numpy(), objs.object[ref].to_numpy()

    head = {}
    if folder and os.path.exists(os.path.join(folder, "unseen_per_scan.csv")):
        head = pd.read_csv(os.path.join(folder, "unseen_per_scan.csv")).set_index("scan").head_pick.to_dict()

    rows = []
    for i in np.where(u)[0]:
        ds = cos_dist(vec[i:i + 1], syn_c)[0]
        order = np.argsort(ds)
        row = {"scan": objs.object[i], "class": objs.cls[i],
               "centroid_synthetic_1st": classes[order[0]], "centroid_synthetic_1st_distance": round(float(ds[order[0]]), 4),
               "centroid_synthetic_2nd": classes[order[1]] if len(order) > 1 else "",
               "centroid_synthetic_2nd_distance": round(float(ds[order[1]]), 4) if len(order) > 1 else np.nan}
        if real_c is not None:
            dr = cos_dist(vec[i:i + 1], real_c)[0]
            row.update(centroid_real=real_classes[int(np.argmin(dr))], centroid_real_distance=round(float(dr.min()), 4))
        dk = cos_dist(vec[i:i + 1], vec[ref])[0]
        top = np.argsort(dk)[:K]
        votes = pd.Series(ref_cls[top]).value_counts()
        row.update({f"knn{K}_class": votes.index[0], f"knn{K}_votes": int(votes.iloc[0]),
                    f"knn{K}_mean_distance": round(float(dk[top].mean()), 4),
                    "nearest_object": ref_obj[top[0]], "nearest_object_is": ref_role[top[0]],
                    "head_pick_notebook10": head.get(objs.object[i], "")})
        rows.append(row)
    per = pd.DataFrame(rows)

    def mode_share(s):
        v = s.value_counts()
        return f"{v.index[0]} ({v.iloc[0]}/{len(s)})"

    agg = {"scans": ("scan", "count"), "centroid_synthetic": ("centroid_synthetic_1st", mode_share),
           "centroid_synthetic_distance_median": ("centroid_synthetic_1st_distance", "median"),
           f"knn{K}": (f"knn{K}_class", mode_share),
           f"knn{K}_mean_distance_median": (f"knn{K}_mean_distance", "median")}
    if real_c is not None:
        agg["centroid_real"] = ("centroid_real", mode_share)
    by_class = per.groupby("class").agg(**agg).reset_index()
    return per, by_class


# ---------------------------------------------------------------- 2D maps (pictures only)

def embed_2d(vec, seed):
    """UMAP and t-SNE of the object fingerprints, same seed, cosine distance in both."""
    from sklearn.manifold import TSNE
    import umap

    import inspect
    import warnings

    n = len(vec)
    extra = {"n_jobs": 1}                          # a fixed seed needs one thread anyway
    if "compatibility_layout" in inspect.signature(umap.UMAP).parameters:
        extra["compatibility_layout"] = True       # umap-learn 0.6: keep the classic layout, silence its warning
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        u = umap.UMAP(n_neighbors=min(15, n - 1), min_dist=0.15, metric="cosine", random_state=seed,
                      **extra).fit_transform(vec)
    t = TSNE(n_components=2, perplexity=min(30.0, max(2.0, (n - 1) / 3)), metric="cosine", init="pca",
             random_state=seed).fit_transform(vec)
    return {"umap": u, "tsne": t}


def _plt(size=16):
    plt = charts._plt()
    plt.rcParams.update({"figure.facecolor": BACKGROUND, "axes.facecolor": BACKGROUND, "savefig.facecolor": BACKGROUND,
                         "font.size": size, "legend.fontsize": size - 2})
    return plt


def _label(ax, x, y, text, size, colour=charts.INK, weight="normal"):
    import matplotlib.patheffects as pe
    return ax.text(x, y, text, fontsize=size, color=colour, fontweight=weight, ha="center", va="center", zorder=6,
                   path_effects=[pe.withStroke(linewidth=4, foreground=BACKGROUND)])


def _spread_labels(ax, texts, xy):
    """Push overlapping labels apart (adjustText, if installed; otherwise they stay where they are)."""
    try:
        from adjustText import adjust_text
    except ImportError:
        print("(pip package adjustText not installed: labels may overlap)")
        return
    ax.figure.canvas.draw()       # text sizes are only known after a first draw
    adjust_text(texts, x=xy[:, 0], y=xy[:, 1], ax=ax, expand=(1.3, 1.6),
                arrowprops=dict(arrowstyle="-", color=charts.INK_2, lw=0.6))
    _unstack_labels(ax, texts)


def _unstack_labels(ax, texts, tries=40):
    """adjustText can leave two labels on top of each other (e.g. 'matir cup' and 'matir jug' at 20 pt).
    Check every pair of label boxes; while one overlaps an earlier one, move it down by a fraction of its height."""
    renderer = ax.figure.canvas.get_renderer()
    to_data = ax.transData.inverted()
    for i, t in enumerate(texts):
        for _ in range(tries):
            box = t.get_window_extent(renderer).expanded(1.05, 1.15)
            if not any(box.overlaps(o.get_window_extent(renderer)) for o in texts[:i]):
                break
            x, y = t.get_position()
            _, y_step = to_data.transform((0, 0)) - to_data.transform((0, box.height * 0.5))
            t.set_position((x, y + y_step))


def draw_by_group(ax, xy, objs, size=16):
    for role in ROLES:
        m = (objs.role == role).to_numpy()
        if m.any():
            ax.scatter(xy[m, 0], xy[m, 1], label=f"{ROLE_LABEL[role]} ({m.sum()})", **ROLE_STYLE[role])
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines[:].set_visible(False)
    ax.legend(loc="best", fontsize=size - 3, markerscale=0.9, framealpha=0.85, facecolor=BACKGROUND)


def draw_by_class(ax, xy, objs, size=16):
    """Local classes in colour (synthetic = small dots, real scans = big circles), everyday grey, unseen as stars."""
    import matplotlib.pyplot as plt
    local_classes = sorted(objs.cls[objs.role.isin(["synthetic", "local"])].unique())
    cmap = plt.get_cmap("tab20")
    colour = {c: cmap(i % 20) for i, c in enumerate(local_classes)}
    texts = []
    for c in local_classes:
        s = ((objs.role == "synthetic") & (objs.cls == c)).to_numpy()
        r = ((objs.role == "local") & (objs.cls == c)).to_numpy()
        ax.scatter(xy[s, 0], xy[s, 1], color=colour[c], s=18, alpha=0.45, zorder=1)
        ax.scatter(xy[r, 0], xy[r, 1], color=colour[c], s=110, edgecolor=charts.INK, linewidth=1, zorder=3)
        pts = xy[s | r]
        if len(pts):
            texts.append(_label(ax, *np.median(pts, axis=0), pretty(c), size - 3, colour=charts.INK_2))
    e = (objs.role == "everyday").to_numpy()
    ax.scatter(xy[e, 0], xy[e, 1], color="#8d8a82", marker="s", s=90, edgecolor="white", linewidth=1, zorder=3)
    for c in sorted(objs.cls[e].unique()):
        texts.append(_label(ax, *np.median(xy[e & (objs.cls == c).to_numpy()], axis=0), pretty(c), size - 3,
                            colour="#5f5c55"))
    u = (objs.role == "unseen").to_numpy()
    ax.scatter(xy[u, 0], xy[u, 1], **ROLE_STYLE["unseen"])
    for c in sorted(objs.cls[u].unique()):
        p = np.median(xy[u & (objs.cls == c).to_numpy()], axis=0)
        texts.append(_label(ax, p[0], p[1], pretty(c), size, colour=charts.NEGATIVE, weight="bold"))
    pad = np.ptp(xy, axis=0) * 0.06
    ax.set_xlim(xy[:, 0].min() - pad[0], xy[:, 0].max() + pad[0])
    ax.set_ylim(xy[:, 1].min() - pad[1], xy[:, 1].max() + pad[1])
    _spread_labels(ax, texts, xy)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines[:].set_visible(False)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], ls="", marker="o", ms=5, color="#9a978f", alpha=0.6, label="synthetic mesh (small)"),
               Line2D([], [], ls="", marker="o", ms=11, color="#9a978f", mec=charts.INK, label="real local scan (big)"),
               Line2D([], [], ls="", marker="s", ms=10, color="#8d8a82", label="everyday object")]
    if u.any():
        handles.append(Line2D([], [], ls="", marker="*", ms=18, color=charts.NEGATIVE, mec=charts.INK,
                              label="unseen object"))
    ax.legend(handles=handles, loc="best", fontsize=size - 4, framealpha=0.85, facecolor=BACKGROUND)


def map_figure(xy, objs, method, kind, path):
    plt = _plt(16)
    fig, ax = plt.subplots(figsize=(13.33, 7.5))
    (draw_by_group if kind == "group" else draw_by_class)(ax, xy, objs, 16)
    name = "UMAP" if method == "umap" else "t-SNE"
    charts._titles(fig, f"Map of PointLLM's shape fingerprints ({name}, by {kind})",
                   "One point per scan or mesh. Close = the encoder sees similar shapes. "
                   "Distances in the tables are measured in the full 384 numbers, not on this map.")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def slide_map(xy, objs, path):
    plt = _plt(20)
    fig, ax = plt.subplots(figsize=(13.33, 7.5))
    fig.subplots_adjust(left=0.02, right=0.98, bottom=0.03, top=0.84)
    draw_by_class(ax, xy, objs, 20)
    fig.text(0.02, 0.96, "Where do objects nobody taught us land?", fontsize=30, fontweight="bold",
             color=charts.INK, va="top")
    fig.text(0.02, 0.895, "PointLLM's shape fingerprints, squeezed to 2D (UMAP). Close points = similar shapes.",
             fontsize=18, color=charts.INK_2, va="top")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def slide_gap(xy, objs, gap, path):
    plt = _plt(18)
    fig = plt.figure(figsize=(13.33, 7.5))
    fig.text(0.02, 0.96, "How far are our real scans from the synthetic training data?", fontsize=28,
             fontweight="bold", color=charts.INK, va="top")
    fig.text(0.02, 0.895, "Left: the map (UMAP). Right: distances in the full fingerprint, per class "
                          "(cosine, 0 = identical shape).", fontsize=17, color=charts.INK_2, va="top")
    ax = fig.add_axes([0.01, 0.04, 0.5, 0.8])
    draw_by_group(ax, xy, objs, 17)
    bx = fig.add_axes([0.66, 0.1, 0.32, 0.66])
    g = gap.dropna(subset=["synthetic_to_synthetic"]).sort_values("real_to_synthetic_same_class")
    y = np.arange(len(g))
    bx.barh(y + 0.2, g.synthetic_to_synthetic, 0.4, color=ROLE_STYLE["synthetic"]["color"],
            label="synthetic to synthetic")
    bx.barh(y - 0.2, g.real_to_synthetic_same_class, 0.4, color=charts.HIGHLIGHT, label="real scan to synthetic")
    bx.set_yticks(y, [f"{pretty(c)} ({n})" for c, n in zip(g["class"], g.real_scans)], fontsize=15)
    bx.set_xlabel("mean distance, same class   (n) = real scans", fontsize=14)
    bx.tick_params(axis="x", labelsize=13)
    bx.xaxis.grid(True)
    bx.set_axisbelow(True)
    handles, labels = bx.get_legend_handles_labels()
    bx.legend(handles[::-1], labels[::-1], loc="lower left", fontsize=14, facecolor=BACKGROUND, framealpha=0.9,
              bbox_to_anchor=(-0.02, 1.0), ncol=1, borderaxespad=0.2)
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- main

def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--fingerprints", required=True)
    p.add_argument("--known", required=True)
    p.add_argument("--unseen", default="")
    p.add_argument("--unseen-classes", default="", help="comma list of unseen classes to keep ('' = all in the file)")
    p.add_argument("--drop-objects", default="hari", help="left out of 'local' and counted as unseen (default hari)")
    p.add_argument("--untrained", default="matir_jug", help="classes the head never learned (as notebooks 09/10)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                                 "results", "embedding_map"))
    a = p.parse_args()
    drop = tuple(o.strip().lower() for o in a.drop_objects.split(",") if o.strip())
    keep_unseen = [c.strip().lower() for c in a.unseen_classes.split(",") if c.strip()] or None
    os.makedirs(os.path.join(a.out, "figures"), exist_ok=True)

    untrained = tuple(c.strip().lower() for c in a.untrained.split(",") if c.strip())
    x, views = load(a.fingerprints, a.known, a.unseen, drop, keep_unseen, untrained=untrained)
    objs, vec = per_object(x, views)
    counts = objs.groupby("role").object.count().reindex(ROLES).fillna(0).astype(int)
    print("objects per group:", counts.to_dict())
    print("unseen classes:", sorted(objs.cls[objs.role == "unseen"].unique()) or "none (no --unseen given?)")

    gap = class_gap(objs, vec)
    groups = group_distances(objs, vec)
    unseen_per, unseen_by = unseen_nearest(objs, vec, npz_and_folder(a.unseen, "")[1] if a.unseen else "")
    print("\nreal vs synthetic, per local class (cosine distance in the full fingerprint):")
    print(gap.to_string(index=False))
    print("\ndistance to the nearest synthetic training mesh, per group:")
    print(groups.to_string(index=False))
    if len(unseen_by):
        print("\nunseen objects, nearest local class:")
        print(unseen_by.to_string(index=False))

    maps = embed_2d(vec, a.seed)
    points = objs[["role", "cls", "object", "views"]].copy()
    for m, xy in maps.items():
        points[f"{m}_x"], points[f"{m}_y"] = np.round(xy[:, 0], 4), np.round(xy[:, 1], 4)
        for kind in ["group", "class"]:
            map_figure(xy, objs, m, kind, os.path.join(a.out, "figures", f"{m}_by_{kind}.png"))
    slide_map(maps["umap"], objs, os.path.join(a.out, "figures", "slide_embedding_map.png"))
    slide_gap(maps["umap"], objs, gap, os.path.join(a.out, "figures", "slide_real_vs_synthetic.png"))

    points.to_csv(os.path.join(a.out, "map_points.csv"), index=False)
    gap.to_csv(os.path.join(a.out, "class_gap.csv"), index=False)
    groups.to_csv(os.path.join(a.out, "group_distances.csv"), index=False)
    if len(unseen_per):
        unseen_per.to_csv(os.path.join(a.out, "unseen_nearest.csv"), index=False)
        unseen_by.to_csv(os.path.join(a.out, "unseen_nearest_by_class.csv"), index=False)

    both = gap.dropna(subset=["synthetic_to_synthetic"])
    summary = {
        "objects": counts.to_dict(), "views_per_object_median": int(objs.views.median()),
        "left_out_of_local": list(drop) + list(untrained), "unseen_classes": sorted(objs.cls[objs.role == "unseen"].unique()),
        "distance": "cosine distance between per-object fingerprints (views averaged), standardised with the "
                    "synthetic training mean/std; never measured on the 2D maps",
        "mean_over_classes": {
            "synthetic_to_synthetic": round(float(both.synthetic_to_synthetic.mean()), 4),
            "real_to_synthetic_same_class": round(float(both.real_to_synthetic_same_class.mean()), 4),
            "real_to_synthetic_other_classes": round(float(both.real_to_synthetic_other_classes.mean()), 4),
            "gap_ratio": round(float(both.real_to_synthetic_same_class.mean() / both.synthetic_to_synthetic.mean()), 2),
        },
        "real_scans_nearest_synthetic_is_own_class": f"{int(gap.real_nearest_synthetic_is_own_class.sum())}"
                                                     f"/{int(gap.real_scans.sum())}",
        "nearest_synthetic_by_group": groups.set_index("group").nearest_synthetic_median.to_dict(),
        "unseen_nearest_by_class": unseen_by.set_index("class").drop(columns="scans").to_dict(orient="index")
        if len(unseen_by) else {},
        "seed": a.seed, "umap": {"n_neighbors": 15, "min_dist": 0.15, "metric": "cosine"},
        "tsne": {"perplexity": "min(30, (n-1)/3)", "metric": "cosine", "init": "pca"},
    }
    with open(os.path.join(a.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print("\nwrote", a.out)


if __name__ == "__main__":
    main()
