"""Health check for a folder of 3D files, before we train on them.

For every .ply / .obj under a folder it records:
  * kind          : "point cloud" (vertices only) or "mesh" (has triangles)
  * points        : number of vertices, read from the file header (instant, no loading)
  * is_8192       : True if the file has exactly 8,192 points (what PointLLM wants)
  * has_colour    : whether the file stores red/green/blue
  * stray_ratio   : farthest point / typical point distance from the centre.
                    Around 1.5 is normal. Much bigger means a stray speck far away,
                    which would shrink the object to a dot after unit-sphere scaling.
  * md5           : fingerprint of the file bytes, used to spot the same file in two places
                    (for example a real scan that slipped into the training set)

Usage (laptop CPU is fine):
    python src/check_clouds.py <folder> [<folder> ...] --out check.csv
"""
import argparse
import hashlib
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from pc_io import load_points  # noqa: E402

EXTENSIONS = (".ply", ".obj")
STRAY_LIMIT = 3.0  # flag files whose farthest point is 3x further out than a typical point


def read_ply_header(path):
    """Return the text header of a .ply file as a list of lines (stops at 'end_header')."""
    lines = []
    with open(path, "rb") as f:
        for raw in f:
            line = raw.decode("ascii", errors="replace").strip()
            lines.append(line)
            if line == "end_header" or len(lines) > 200:
                break
    return lines


def header_facts(path):
    """Points, triangles, colour and storage format, from the header alone."""
    facts = {"points": None, "faces": 0, "has_colour": False, "format": ""}
    if not path.lower().endswith(".ply"):
        return facts
    element = None
    for line in read_ply_header(path):
        parts = line.split()
        if parts[:1] == ["format"]:
            facts["format"] = parts[1]
        elif parts[:1] == ["element"]:
            element = parts[1]
            if element == "vertex":
                facts["points"] = int(parts[2])
            elif element == "face":
                facts["faces"] = int(parts[2])
        elif parts[:1] == ["property"] and element == "vertex" and parts[-1] == "red":
            facts["has_colour"] = True
    return facts


def stray_ratio(xyz):
    """Farthest distance from the centre divided by the 95th-percentile distance."""
    centre = np.median(xyz, axis=0)
    dist = np.linalg.norm(xyz - centre, axis=1)
    typical = np.percentile(dist, 95)
    return float(dist.max() / typical) if typical > 0 else float("inf")


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def check_file(path, root):
    row = {"file": os.path.relpath(path, root), "folder": os.path.basename(os.path.dirname(path))}
    row.update(header_facts(path))
    row["kind"] = "mesh" if row["faces"] or path.lower().endswith(".obj") else "point cloud"
    try:
        xyz, rgb, _ = load_points(path)
        row["nan_points"] = int(np.isnan(xyz).any(axis=1).sum())
        xyz = xyz[~np.isnan(xyz).any(axis=1)]
        if row["points"] is None:  # .obj: no header count
            row["points"] = len(xyz)
        row["size_xyz"] = " x ".join(f"{s:.2f}" for s in np.ptp(xyz, axis=0))
        row["stray_ratio"] = round(stray_ratio(xyz), 2)
        row["error"] = ""
    except Exception as exc:  # one broken file must not stop the check
        row["error"] = repr(exc)
    row["is_8192"] = row["points"] == 8192
    row["md5"] = md5(path)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folders", nargs="+")
    parser.add_argument("--out", default="check_clouds.csv")
    args = parser.parse_args()

    rows = []
    for folder in args.folders:
        files = sorted(os.path.join(d, f) for d, _, fs in os.walk(folder) for f in fs
                       if f.lower().endswith(EXTENSIONS))
        print(f"{folder}: {len(files)} files")
        for i, path in enumerate(files, 1):
            row = check_file(path, folder)
            row["root"] = folder
            rows.append(row)
            if i % 200 == 0:
                print(f"  {i}/{len(files)}")

    table = pd.DataFrame(rows)
    table.to_csv(args.out, index=False)
    print(f"\nSaved {len(table)} rows to {args.out}\n")

    print("Files per folder (kind, how many have exactly 8,192 points):")
    summary = table.groupby(["root", "folder", "kind"]).agg(files=("file", "size"), exactly_8192=("is_8192", "sum"))
    print(summary.to_string(), "\n")

    if "error" in table and (table.error != "").any():
        print("Files that could not be read:")
        print(table.loc[table.error != "", ["root", "file", "error"]].to_string(index=False), "\n")

    ratios = table["stray_ratio"] if "stray_ratio" in table else pd.Series(0.0, index=table.index)
    stray = table[ratios.fillna(0) > STRAY_LIMIT]
    print(f"Files with a far-away stray point (stray_ratio > {STRAY_LIMIT}): {len(stray)}")
    if len(stray):
        print(stray[["root", "file", "stray_ratio"]].to_string(index=False))

    dupes = table[table.duplicated("md5", keep=False)].sort_values("md5")
    print(f"\nIdentical files found in more than one place: {len(dupes)}")
    if len(dupes):
        print(dupes[["root", "file", "md5"]].to_string(index=False))


if __name__ == "__main__":
    main()
