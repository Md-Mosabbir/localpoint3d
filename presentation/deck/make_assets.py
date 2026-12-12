"""Crop the existing report/slide figures into slide-ready pictures for the final deck.

Run from the repo root:  python3 presentation/deck/make_assets.py
Output: presentation/deck/assets/*.png (rebuilt every time; inputs are figures already in the repo).
"""
from pathlib import Path
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "assets"
OUT.mkdir(exist_ok=True)


def trim_white(img, pad=12, thresh=245):
    """Cut away the white border around the drawing, keep a small margin."""
    grey = img.convert("L")
    mask = grey.point(lambda v: 255 if v < thresh else 0)
    box = mask.getbbox()
    if box is None:
        return img
    l, t, r, b = box
    return img.crop((max(l - pad, 0), max(t - pad, 0), min(r + pad, img.width), min(b + pad, img.height)))


def middle_view(name, top=70):
    """The scan figures show three views side by side; keep the middle (front) view."""
    img = Image.open(ROOT / f"reports/2026-11-07_far_ood/figures/scan_{name}.png").convert("RGB")
    w, h = img.size
    view = img.crop((w // 3, top, 2 * w // 3, h))
    return trim_white(view)


for name in ["tubewell", "rickshaw", "thela_gari", "muura", "bodna", "kula", "hurricane_lamp", "piri"]:
    middle_view(name).save(OUT / f"scan_{name}.png")

# Rickshaw saliency: drop title and subtitle (the slide says them).
img = Image.open(ROOT / "presentation/figures/slide_saliency_rickshaw.png").convert("RGB")
img.crop((0, 215, img.width, img.height - 62)).save(OUT / "saliency_rickshaw.png")

# Synthetic vs real input check (tubewell and thela gari rows).
img = Image.open(ROOT / "reports/2026-11-28_finetune_head/figures/input_check.png").convert("RGB")
img.crop((0, 0, img.width, 775)).save(OUT / "synthetic_vs_real.png")

# A chair from the scan gallery (front view), for the "no answer for not ours" slide.
img = Image.open(ROOT / "reports/figures/2026-11-02_scan_gallery.png").convert("RGB")
trim_white(img.crop((275, 32, 485, 265))).save(OUT / "scan_chair.png")


# Paint the white background in the slide's warm white, so pictures sit on the page without a box.
def warm_background(path, bg=(0xFB, 0xF9, 0xF4), thresh=248):
    img = Image.open(path).convert("RGB")
    px = img.load()
    for y in range(img.height):
        for x in range(img.width):
            r, g, b = px[x, y]
            if r >= thresh and g >= thresh and b >= thresh:
                px[x, y] = bg
    img.save(path)


for p in sorted(OUT.glob("*.png")):
    warm_background(p)
    print(p.name, Image.open(p).size)

