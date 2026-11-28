"""Copy demo_cache.json (from notebook 08) into web/public/, rounding point coordinates to 3 decimals.

Why: the notebook writes floats like -0.35100001096725464. Three decimals = 1 mm on a unit-sphere cloud,
invisible in the viewer, and the file shrinks to roughly a third so the site loads faster.

Usage:  python3 web/scripts/shrink_cache.py app/demo_cache.json web/public/demo_cache.json
"""
import json
import sys

source, target = sys.argv[1], sys.argv[2]
with open(source) as f:
    data = json.load(f)

for scan in data["scans"]:
    scan["points"] = [[round(v, 3) for v in point] for point in scan["points"]]

with open(target, "w") as f:
    json.dump(data, f, ensure_ascii=False, separators=(",", ":"))   # no spaces: smaller file
print(f"{len(data['scans'])} scans -> {target}")
