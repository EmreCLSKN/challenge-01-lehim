"""Yerli Yerinde altlığını milimetre cinsinden koordinatlarla üretir."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# 4x4_50 dictionary ids 7, 13, 27, 41. White cells = 1. Include black border below.
CODES = ("1100010011110010", "0010101000001111", "1010010101010100", "0010101000101000")
POSITIONS = [(9, 9), (268, 9), (268, 181), (9, 181)]
NAVY, TEAL, GRAY, AMBER = "#182C39", "#00796D", "#485E68", "#F39844"
TITLE = "Yerli Yerinde | 12 gözlü kontrol altlığı"
AUTHOR = "Yerli Yerinde"


def _resolve_fonts():
    resolved = {}
    for name, font in (("Body", "DejaVuSans"), ("Strong", "DejaVuSans-Bold")):
        paths = [Path("C:/Windows/Fonts") / (font + ".ttf"),
                 Path("/usr/share/fonts/truetype/dejavu") / (font + ".ttf"),
                 Path("/Library/Fonts") / (font + ".ttf")]
        selected = next((p for p in paths if p.is_file()), None)
        if selected is None:
            raise FileNotFoundError(f"Altlık üretimi için {font}.ttf gerekli. Hazır docs/altlik.pdf de kullanılabilir.")
        resolved[name] = str(selected)
    return resolved


def _brand_brackets():
    x0, y0, size, arm = 38.5, 7.9, 6.6, 1.3
    x1, y1 = x0 + size, y0 + size
    return [
        [(x0, y0 + arm), (x0, y0), (x0 + arm, y0)],
        [(x1 - arm, y0), (x1, y0), (x1, y0 + arm)],
        [(x1, y1 - arm), (x1, y1), (x1 - arm, y1)],
        [(x0 + arm, y1), (x0, y1), (x0, y1 - arm)],
    ]


def _build_reportlab(path, fonts):
    from reportlab.pdfgen.canvas import Canvas
    from reportlab.lib.units import mm
    from reportlab.lib.colors import HexColor
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont

    for name, font_path in fonts.items():
        pdfmetrics.registerFont(TTFont(name, font_path))
    p = Canvas(str(path), pagesize=(297 * mm, 210 * mm), invariant=1)
    p.setTitle(TITLE)
    p.setAuthor(AUTHOR)

    def box(x, y, w, h, color):
        p.setFillColor(HexColor(color))
        p.rect(x * mm, (210 - y - h) * mm, w * mm, h * mm, stroke=0, fill=1)

    def text(x, y, label, size=10, color=NAVY, font="Strong", align="left"):
        p.setFillColor(HexColor(color))
        p.setFont(font, size)
        fn = {"left": p.drawString, "right": p.drawRightString, "center": p.drawCentredString}[align]
        fn(x * mm, (210 - y) * mm, label)

    for (x, y), bits in zip(POSITIONS, CODES):
        box(x, y, 20, 20, "#000000")
        for i, bit in enumerate(bits):
            if bit == "1":
                box(x + (1 + i % 4) * 20 / 6, y + (1 + i // 4) * 20 / 6, 20 / 6, 20 / 6, "#FFFFFF")

    p.setStrokeColor(HexColor(NAVY))
    p.setLineWidth(0.42 * mm)
    p.setLineCap(1)
    p.setLineJoin(1)
    for pts in _brand_brackets():
        path_obj = p.beginPath()
        path_obj.moveTo(pts[0][0] * mm, (210 - pts[0][1]) * mm)
        for px, py in pts[1:]:
            path_obj.lineTo(px * mm, (210 - py) * mm)
        p.drawPath(path_obj, stroke=1, fill=0)
    for i in range(4):
        cx = 39.725 + (i % 2) * 2.30
        cy = 9.125 + (i // 2) * 2.30
        p.setFillColor(HexColor(TEAL if i != 1 else AMBER))
        p.roundRect(cx * mm, (210 - cy - 1.85) * mm, 1.85 * mm, 1.85 * mm, 0.38 * mm, stroke=0, fill=1)
    p.setFillColor(HexColor("#FFFFFF"))
    p.circle(42.95 * mm, (210 - 10.05) * mm, 0.44 * mm, stroke=0, fill=1)

    text(47.0, 13.55, "Yerli Yerinde", 16.5)
    text(91.5, 13.4, "MONTAJ KONTROLÜ", 9, TEAL)
    text(258.5, 13.4, "Her göze tek parça yerleştirin. Dört işareti de açık bırakın.", 10, GRAY,
         "Body", "right")
    for j in range(4):
        text(66 + j * 55, 20.6, str(j + 1), 11, GRAY, align="center")
    p.setStrokeColor(HexColor("#A8B8BC"))
    p.setLineWidth(0.24 * mm)
    p.setLineCap(0)
    p.setLineJoin(0)
    for i in range(3):
        text(33, 52.1 + i * 55, "ABC"[i], 14, TEAL, align="center")
        text(264, 52.1 + i * 55, "ABC"[i], 14, TEAL, align="center")
        for j in range(4):
            x, y = 38.5 + j * 55, 22.5 + i * 55
            p.roundRect((x + 0.7) * mm, (210 - y - 54.3) * mm, 53.6 * mm, 53.6 * mm, 2 * mm, stroke=1, fill=0)
            box(x + 26.8, y + 27.36, 1.4, 0.28, "#DFE7E6")
            box(x + 27.36, y + 26.8, 0.28, 1.4, "#DFE7E6")
    text(38.5, 198.6, "Göz aralığı 55 mm", 9, TEAL)
    text(78, 198.6, "A4 yatay  /  %100 ölçek  /  Mat beyaz kâğıt", 9, GRAY, "Body")
    text(229, 198.6, "20 mm", 9, GRAY, align="right")
    box(233, 197.55, 20, 0.34, GRAY)
    for x in (233, 253):
        box(x, 196.45, 0.34, 2.6, GRAY)
    p.showPage()
    p.save()


def build(path):
    path = Path(path)
    fonts = _resolve_fonts()
    path.parent.mkdir(parents=True, exist_ok=True)
    _build_reportlab(path, fonts)


if __name__ == "__main__":
    build(ROOT / "docs" / "altlik.pdf")
