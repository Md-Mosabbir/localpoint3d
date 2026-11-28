"""Copy notebook 06 for a CPU-only Kaggle re-run from saved fingerprints, with changed settings.

    python kaggle/cpu_copy.py LEARNING_RATE=1e-4 EPOCHS=60

Writes kaggle/06_finetune_head_cpu/06_finetune_head.ipynb with REUSE_DIR = "auto" plus the given settings.
"""
import json
import re
import sys

src, dst = "notebooks/06_finetune_head.ipynb", "kaggle/06_finetune_head_cpu/06_finetune_head.ipynb"
changes = {"REUSE_DIR": '"auto"', **dict(arg.split("=", 1) for arg in sys.argv[1:])}
nb = json.load(open(src))
settings = next(c for c in nb["cells"] if c["cell_type"] == "code" and any("REUSE_DIR =" in l for l in c["source"]))
for i, line in enumerate(settings["source"]):
    for name, value in changes.items():
        if re.match(rf"{name}\s*=", line):
            comment = line[line.index("#"):] if "#" in line else "\n"
            settings["source"][i] = f"{name} = {value}".ljust(38) + comment
json.dump(nb, open(dst, "w"), indent=1, ensure_ascii=False)
print("wrote", dst, changes)
