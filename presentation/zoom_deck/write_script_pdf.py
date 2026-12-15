"""Writes the speaker script as a PDF from script_data.js (the same words as the .txt and the speaker notes).

    python presentation/zoom_deck/write_script_pdf.py
    -> presentation/script/LocalPoint3D_zoom_script.pdf

Needs node (to read script_data.js) and reportlab. Colours match the Zoom deck: warm white page,
one colour per speaker so each person can find their own parts quickly.
"""
import json
import subprocess
import sys
from pathlib import Path

from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)

HERE = Path(__file__).resolve().parent
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent / "script" / "LocalPoint3D_zoom_script.pdf"

# Same palette as build_deck.js.
PAGE = HexColor("#FFFCF7")
INK = HexColor("#1E1B18")
MUTED = HexColor("#6A625A")
LINE = HexColor("#E9E2D6")
SPEAKERS = {  # name -> (strong colour, soft fill)
    "Md Mosabbir Hossain Khan": (HexColor("#E0532B"), HexColor("#FCE5DC")),
    "Fahim Muntasir": (HexColor("#0E8A5F"), HexColor("#DDF1E7")),
    "Shahedul Islam Shikder": (HexColor("#3949A0"), HexColor("#E4E7F5")),
}

# Liberation Sans has Arial's letter widths, so the PDF looks like the deck. DejaVu is the fallback.
FONT_DIRS = ["/usr/share/fonts/truetype/liberation", "/usr/share/fonts/truetype/dejavu"]
for regular, bold, prefix in [("LiberationSans-Regular.ttf", "LiberationSans-Bold.ttf", "Liberation"),
                              ("DejaVuSans.ttf", "DejaVuSans-Bold.ttf", "DejaVu")]:
    folder = next((d for d in FONT_DIRS if (Path(d) / regular).exists()), None)
    if folder:
        pdfmetrics.registerFont(TTFont("Body", str(Path(folder) / regular)))
        pdfmetrics.registerFont(TTFont("Body-Bold", str(Path(folder) / bold)))
        break
else:
    raise SystemExit("No Liberation or DejaVu font found")


def load_script():
    """script_data.js is a JavaScript file, so we ask node to print it as JSON."""
    js = f"console.log(JSON.stringify(require({json.dumps(str(HERE / 'script_data.js'))})))"
    return json.loads(subprocess.run(["node", "-e", js], capture_output=True, text=True, check=True).stdout)


def mmss(seconds):
    return f"{seconds // 60}:{seconds % 60:02d}"


def esc(text):
    """reportlab paragraphs read a little HTML, so & < > must be escaped."""
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


style = {
    "title": ParagraphStyle("title", fontName="Body-Bold", fontSize=24, leading=29, textColor=INK),
    "sub": ParagraphStyle("sub", fontName="Body", fontSize=11, leading=15, textColor=MUTED),
    "slide": ParagraphStyle("slide", fontName="Body-Bold", fontSize=13, leading=17, textColor=INK),
    "time": ParagraphStyle("time", fontName="Body", fontSize=10.5, leading=17, textColor=MUTED, alignment=2),
    "text": ParagraphStyle("text", fontName="Body", fontSize=12, leading=18.5, textColor=INK),
    "legend": ParagraphStyle("legend", fontName="Body", fontSize=10.5, leading=14, textColor=INK),
}


def speaker_chip(name):
    strong, soft = SPEAKERS[name]
    p = Paragraph(esc(name), ParagraphStyle("chip", parent=style["legend"], fontName="Body-Bold", textColor=strong))
    # A fixed width just wider than the name, so the chip hugs the text instead of filling the line.
    chip = Table([[p]], colWidths=[pdfmetrics.stringWidth(name, "Body-Bold", 10.5) + 15], style=TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), soft),
        ("LEFTPADDING", (0, 0), (-1, -1), 7), ("RIGHTPADDING", (0, 0), (-1, -1), 7),
        ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("ROUNDEDCORNERS", [4, 4, 4, 4]),
    ]))
    chip.hAlign = "LEFT"
    return chip


def slide_block(entry, start, width):
    strong, _ = SPEAKERS[entry["speaker"]]
    head = Table([[Paragraph(f"Slide {entry['slide']}: {esc(entry['title'])}", style["slide"]),
                   Paragraph(f"{mmss(start)} to {mmss(start + entry['secs'])}  ({entry['secs']} s)", style["time"])]],
                 colWidths=[width * 0.68, width * 0.32 - 6 * mm])
    head.setStyle(TableStyle([("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0),
                              ("VALIGN", (0, 0), (-1, -1), "TOP")]))
    inner = [head, Spacer(1, 2 * mm), speaker_chip(entry["speaker"]), Spacer(1, 2.5 * mm),
             Paragraph(esc(entry["text"]), style["text"])]
    # A coloured bar down the left side shows whose part it is at a glance.
    block = Table([["", inner]], colWidths=[1.6 * mm, width - 1.6 * mm])
    block.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, 0), strong),
        ("LEFTPADDING", (0, 0), (0, 0), 0), ("RIGHTPADDING", (0, 0), (0, 0), 0),
        ("LEFTPADDING", (1, 0), (1, 0), 5 * mm), ("RIGHTPADDING", (1, 0), (1, 0), 0),
        ("TOPPADDING", (0, 0), (-1, -1), 1), ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ]))
    return KeepTogether([block, Spacer(1, 7 * mm)])


def page_background(canvas, doc):
    canvas.saveState()
    canvas.setFillColor(PAGE)
    canvas.rect(0, 0, A4[0], A4[1], stroke=0, fill=1)
    canvas.setStrokeColor(LINE)
    canvas.setLineWidth(0.6)
    canvas.line(20 * mm, 14 * mm, A4[0] - 20 * mm, 14 * mm)
    canvas.setFont("Body", 9)
    canvas.setFillColor(MUTED)
    canvas.drawString(20 * mm, 9 * mm, "LocalPoint3D: 8-minute Zoom presentation script")
    canvas.drawRightString(A4[0] - 20 * mm, 9 * mm, f"Page {doc.page}")
    canvas.restoreState()


def main():
    script = load_script()
    total = sum(e["secs"] for e in script)
    words = sum(len(e["text"].split()) for e in script)
    doc = SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=20 * mm, rightMargin=20 * mm,
                            topMargin=18 * mm, bottomMargin=22 * mm,
                            title="LocalPoint3D: 8-minute Zoom presentation script",
                            author="Md Mosabbir Hossain Khan, Shahedul Islam Shikder, Fahim Muntasir")
    width = doc.width

    story = [Paragraph("LocalPoint3D", style["title"]),
             Paragraph("8-minute Zoom presentation script", style["sub"]), Spacer(1, 1.5 * mm),
             Paragraph(f"About {words} words, planned {mmss(total)} at about 135 words a minute, "
                       f"so there is room under the strict 8-minute limit.", style["sub"]),
             Spacer(1, 5 * mm)]

    # Who speaks when, with each person's total time.
    rows = []
    for name in SPEAKERS:
        parts = [e for e in script if e["speaker"] == name]
        slides = ", ".join(str(e["slide"]) for e in parts)
        secs = sum(e["secs"] for e in parts)
        rows.append([speaker_chip(name), Paragraph(f"Slides {slides}", style["legend"]),
                     Paragraph(f"{mmss(secs)} in total", style["legend"])])
    legend = Table(rows, colWidths=[width * 0.45, width * 0.3, width * 0.25])
    legend.setStyle(TableStyle([("LEFTPADDING", (0, 0), (-1, -1), 0), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                                ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
                                ("LINEBELOW", (0, -1), (-1, -1), 0.6, LINE)]))
    story += [legend, Spacer(1, 8 * mm)]

    start = 0
    for entry in script:
        story.append(slide_block(entry, start, width))
        start += entry["secs"]

    OUT.parent.mkdir(parents=True, exist_ok=True)
    doc.build(story, onFirstPage=page_background, onLaterPages=page_background)
    print(f"Wrote {OUT} ({len(script)} slides, {words} words, {mmss(total)})")


if __name__ == "__main__":
    main()
