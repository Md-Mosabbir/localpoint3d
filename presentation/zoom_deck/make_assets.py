"""Slide pictures for the Zoom deck: crop repo figures and make their page background transparent.

Run from the repo root:  python3 presentation/zoom_deck/make_assets.py
"""
from pathlib import Path
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "assets"
OUT.mkdir(exist_ok=True)


def transparent(img, thresh=236):
    """Light, grey-ish background pixels (white or the old warm white) become see-through."""
    img = img.convert("RGBA")
    px = img.load()
    for y in range(img.height):
        for x in range(img.width):
            r, g, b, a = px[x, y]
            if min(r, g, b) >= thresh and max(r, g, b) - min(r, g, b) <= 14:
                px[x, y] = (r, g, b, 0)
    return img


def trim(img, pad=10, thresh=236):
    grey = img.convert("L")
    box = grey.point(lambda v: 255 if v < thresh else 0).getbbox()
    if not box:
        return img
    l, t, r, b = box
    return img.crop((max(l - pad, 0), max(t - pad, 0), min(r + pad, img.width), min(b + pad, img.height)))


def scan_view(name, top=70):
    img = Image.open(ROOT / f"reports/2026-11-07_far_ood/figures/scan_{name}.png").convert("RGB")
    w, h = img.size
    return trim(img.crop((w // 3, top, 2 * w // 3, h)))


for name in ["tubewell", "rickshaw", "thela_gari", "kula", "muura", "bodna", "hurricane_lamp", "patil"]:
    transparent(scan_view(name)).save(OUT / f"scan_{name}.png")

# Chair from the everyday scan gallery.
img = Image.open(ROOT / "reports/figures/2026-11-02_scan_gallery.png").convert("RGB")
transparent(trim(img.crop((275, 32, 485, 265)))).save(OUT / "scan_chair.png")

# Embedding map without its own title (the slide gives the title).
img = Image.open(ROOT / "results/embedding_map/figures/slide_embedding_map.png").convert("RGB")
transparent(img.crop((0, 175, img.width, img.height))).save(OUT / "embedding_map.png")

# Rickshaw saliency: keep the scan and the side view and the colour bar.
img = Image.open(ROOT / "presentation/figures/slide_saliency_rickshaw.png").convert("RGB")
transparent(img.crop((0, 215, img.width, img.height - 62))).save(OUT / "saliency_rickshaw.png")

# Synthetic vs real: the tubewell row only.
img = Image.open(ROOT / "reports/2026-11-28_finetune_head/figures/input_check.png").convert("RGB")
transparent(img.crop((0, 0, img.width, 460))).save(OUT / "synthetic_vs_real.png")

for p in sorted(OUT.glob("*.png")):
    print(p.name, Image.open(p).size)

# Saliency side view only (the clearest picture of the hood).
img = Image.open(ROOT / "presentation/figures/slide_saliency_rickshaw.png").convert("RGB")
side = img.crop((1330, 215 + 60, 1999, 215 + 640))
transparent(trim(side)).save(OUT / "saliency_side.png")
print("saliency_side", Image.open(OUT / "saliency_side.png").size)
