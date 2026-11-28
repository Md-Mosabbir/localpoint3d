"""Sort the messy Drive downloads into one clean dataset folder + manifest.csv.

Rules (agreed with the team, 2026-11-28):
  * Only files with "cleaned" in the name count. Everything else is skipped.
  * "Copy of ..." files are skipped.
  * Identical files (same bytes) are kept once. Empty files (0 points) are skipped.
  * A real scan saved as both .ply and .obj is the same scan: keep the .ply.
  * Synthetic = TripoSR meshes from web photos -> may be used for training.
  * Real = our own Scaniverse scans -> NEVER training, only testing.
  * CLASS_ALIASES can map a real object to a training class (currently empty); the file name keeps the original.

Output (hard links, so no extra disk space):
  data/dataset/synthetic/<near|far>/<class>/<file>
  data/dataset/real/<near|far|everyday|unmatched>/<class>/<file>
  data/dataset/manifest.csv   one row per file

manifest.csv columns:
  path      : file path inside data/dataset/
  source    : synthetic | real
  group     : near | far | everyday | unmatched
  cls       : class name, e.g. bodna, thela_gari
  item      : which photo (synthetic, e.g. cng_0002) or which scan take (real, e.g. 1)
  split     : train | val (synthetic, 80/20 per class, fixed seed)
              test (real scan of a class we train on)
              extra (real scan of a class we have no training data for, or everyday)
  raw_path  : where the file came from
  md5       : fingerprint of the bytes

Usage:
    python src/build_dataset.py
"""
import hashlib
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from pc_io import parse_scan_name  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(REPO, "data")
OUT = os.path.join(DATA, "dataset")

SYNTHETIC_DIRS = {  # group -> folder with one sub-folder per class
    "near": os.path.join(DATA, "triposr", "TripoSR_Near-OOD_Cleaned", "cleaned"),
    "far": os.path.join(DATA, "triposr", "TripoSR_Far-OOD_Cleaned", "cleaned_far_ood"),
}
REAL_DIRS = [os.path.join(DATA, "real_scans_raw"),   # older scans (Drive download 2026-11-28)
             os.path.join(DATA, "real_scans_new")]   # scans captured and cleaned on 2026-11-28
EVERYDAY_FOLDER = "cleared_test_data"
# Real scans whose object has no synthetic class of its own but counts as one: object -> training class.
# Empty for now. (2026-11-28: hari was briefly counted as patil, then the team decided hari is its own class,
# a plate, so hari scans are "unmatched" and not scored.)
CLASS_ALIASES = {}
VAL_SHARE = 0.2
SEED = 0
EXTENSIONS = (".ply", ".obj")


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def is_wanted(name):
    low = name.lower()
    return "cleaned" in low and not low.startswith("copy of") and low.endswith(EXTENSIONS)


def is_empty(path):
    """True for a .ply whose header says it has 0 points (a failed export)."""
    from check_clouds import header_facts
    return path.lower().endswith(".ply") and header_facts(path)["points"] == 0


def synthetic_rows():
    rows = []
    for group, root in SYNTHETIC_DIRS.items():
        for cls in sorted(os.listdir(root)):
            for name in sorted(os.listdir(os.path.join(root, cls))):
                if not is_wanted(name):
                    continue
                match = re.match(r"(.+)_(\d+)_cleaned$", os.path.splitext(name)[0], re.IGNORECASE)
                item = f"{match.group(1)}_{match.group(2)}" if match else os.path.splitext(name)[0]
                rows.append({"source": "synthetic", "group": group, "cls": cls, "item": item,
                             "raw_path": os.path.join(root, cls, name)})
    return rows


def real_rows(near_classes, far_classes):
    rows = []
    walks = [w for d in REAL_DIRS if os.path.isdir(d) for w in os.walk(d)]
    for folder, _, files in walks:
        for name in sorted(files):
            if not is_wanted(name):
                continue
            if is_empty(os.path.join(folder, name)):
                print(f"skipped (no points): {name}")
                continue
            info = parse_scan_name(name)
            cls = CLASS_ALIASES.get(info["object"], info["object"])
            if os.path.basename(folder) == EVERYDAY_FOLDER:
                group = "everyday"
            elif cls in near_classes:
                group = "near"
            elif cls in far_classes:
                group = "far"
            else:
                group = "unmatched"
            rows.append({"source": "real", "group": group, "cls": cls, "item": info["take"],
                         "raw_path": os.path.join(folder, name)})
    return rows


def drop_doubles(table):
    """Same bytes -> keep one. Real scan as .ply and .obj -> keep the .ply."""
    table = table.drop_duplicates("md5").copy()
    is_real = table.source == "real"
    ext = table.raw_path.str.lower().str[-4:]
    scan_key = list(zip(table.cls, table.item))  # (object, take), e.g. ("bodna", "1")
    has_ply = {key for key, r, e in zip(scan_key, is_real, ext) if r and e == ".ply"}
    obj_double = [r and e == ".obj" and key in has_ply for key, r, e in zip(scan_key, is_real, ext)]
    return table[~pd.Series(obj_double, index=table.index)]


def assign_splits(table, train_classes):
    rng = np.random.default_rng(SEED)
    table["split"] = ""
    for (group, cls), idx in table[table.source == "synthetic"].groupby(["group", "cls"]).groups.items():
        idx = list(idx)
        rng.shuffle(idx)
        n_val = max(1, round(len(idx) * VAL_SHARE))
        table.loc[idx[:n_val], "split"] = "val"
        table.loc[idx[n_val:], "split"] = "train"
    real = table.source == "real"
    matched = table.cls.isin(train_classes) & table.group.isin(["near", "far"])
    table.loc[real & matched, "split"] = "test"
    table.loc[real & ~matched, "split"] = "extra"
    return table


def link_files(table):
    paths = []
    for row in table.itertuples():
        rel = os.path.join(row.source, row.group, row.cls, os.path.basename(row.raw_path))
        dest = os.path.join(OUT, rel)
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        if not os.path.exists(dest):
            try:
                os.link(row.raw_path, dest)  # hard link: same file, no extra space
            except OSError:
                import shutil
                shutil.copy2(row.raw_path, dest)
        paths.append(rel)
    table.insert(0, "path", paths)
    return table


def main():
    synth = pd.DataFrame(synthetic_rows())
    near_classes = set(synth[synth.group == "near"].cls)
    far_classes = set(synth[synth.group == "far"].cls)
    table = pd.concat([synth, pd.DataFrame(real_rows(near_classes, far_classes))], ignore_index=True)
    table["md5"] = [md5(p) for p in table.raw_path]

    leaks = set(table[table.source == "real"].md5) & set(table[table.source == "synthetic"].md5)
    if leaks:
        raise SystemExit(f"STOP: {len(leaks)} real scan(s) also appear among the synthetic files.")

    table = drop_doubles(table)
    table = assign_splits(table, near_classes | far_classes)
    table = link_files(table.reset_index(drop=True))
    table = table[["path", "source", "group", "cls", "item", "split", "raw_path", "md5"]]
    table["raw_path"] = [os.path.relpath(p, REPO) for p in table.raw_path]
    table.to_csv(os.path.join(OUT, "manifest.csv"), index=False)

    print(f"Saved {len(table)} files to {os.path.relpath(OUT, REPO)}/ (+ manifest.csv)\n")
    print(pd.crosstab([table.source, table.group, table.cls], table.split, margins=True).to_string())


if __name__ == "__main__":
    main()
