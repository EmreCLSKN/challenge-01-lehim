"""Rebuild static Turkish figures from the checked public aggregates. No external assets."""

from html import escape

INK, GRAY, GRID = "#17324D", "#526D84", "#D8E3EC"
BLUE, TEAL, GOLD, RED, VIOLET = "#326AA5", "#207B68", "#B77916", "#B84C39", "#7856AB"
PALE, MINT, LILAC, CREAM = "#DCECFB", "#D9F2EA", "#EDE4FB", "#FFF0CC"


def tr(n, places=0):
    return f"{n:.{places}f}".replace(".", ",")


class Plate:
    def __init__(self, index, title, desc, subtitle, height):
        self.title, self.desc = title, desc
        self.lines = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="1160" height="{height}" '
            f'viewBox="0 0 1160 {height}" role="img" aria-labelledby="title desc">',
            f'<title id="title">{escape(title)}</title><desc id="desc">{escape(desc)}</desc>',
            '<g font-family="Arial, Helvetica, DejaVu Sans, sans-serif">',
        ]
        self.box(0, 0, 1160, height, "#FFFFFF")
        self.box(38, 32, 6, 66, TEAL)
        self.text(60, 48, f"İZGE    /    RC1     •     {index:02d}      /      20 ARALIK 2026", 16, TEAL, bold=True)
        self.text(60, 90, title, 30, bold=True)
        self.text(60, 124, subtitle, 19, GRAY)
        self.line(38, 146, 1122, 146)

    def text(self, x, y, label, size=19, color=INK, anchor="start", bold=False):
        weight = 700 if bold else 400
        self.lines.append(f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size}" fill="{color}" '
                          f'text-anchor="{anchor}" font-weight="{weight}">{escape(str(label))}</text>')

    def box(self, x, y, w, h, fill, r=0, border="none"):
        self.lines.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" '
                          f'rx="{r}" fill="{fill}" stroke="{border}" stroke-width="1.6"/>')

    def line(self, x, y, x2, y2, color=GRID, width=1.5, dashed=False):
        dash = ' stroke-dasharray="6 6"' if dashed else ""
        self.lines.append(f'<line x1="{x:.2f}" y1="{y:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" '
                          f'stroke="{color}" stroke-width="{width}"{dash}/>')

    def series(self, points, color, dots=False):
        points = list(points)
        data = " ".join(f"{x:.2f},{y:.2f}" for x, y in points)
        self.lines.append(f'<polyline points="{data}" stroke="{color}" fill="none" '
                          'stroke-width="3" stroke-linejoin="round"/>')
        if dots:
            for x, y in points:
                self.lines.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="4.5" fill="{color}"/>')

    def finish(self):
        return "\n".join([*self.lines, "</g>", "</svg>", ""])


def tensor(shape):
    return " × ".join(map(str, shape))


def architecture(data, _):
    graphs = data["graphs"]
    p = Plate(1, "O1 üzerinde iki dedektör, ortak duruş ve maske yolu",
              "E22 tek bir ızgara, WS5 üç ölçek kullanıyor. C5W her iz için duruş puanı veriyor. "
              "SEG18 yalnız altı seçili bölgeye kadar çalışıyor.",
              "ONNX şekilleri   •   Tek örnek   •   Kanal × yükseklik × genişlik   •   Çizim şematiktir", 664)

    def node(x, y, w, label, detail, fill, border):
        p.box(x, y, w, 76, fill, 10, border)
        p.text(x + w / 2, y + 30, label, 19, INK, "middle", True)
        p.text(x + w / 2, y + 57, detail, 17, INK, "middle")

    def arrow(x, y, end):
        p.line(x, y, end, y, GRAY, 2)
        p.series([(end - 6, y - 5), (end, y), (end - 6, y + 5)], GRAY)

    for key, y in [("E22", 173), ("WS5", 272)]:
        g = graphs[key]
        label = "D3 · E22" if key == "E22" else "WS5 · YOLO11n"
        node(42, y, 200, label, tensor(g["input"][1:]), "#EFF3F6", GRAY)
        arrow(243, y + 38, 268)
        grid = "Tek çıkış ızgarası" if key == "E22" else "Adım " + " / ".join(map(str, g["strides"]))
        node(270, y, 208, f'{g["convolutions"]} evrişim', grid, PALE, BLUE)
        arrow(479, y + 38, 504)
        node(506, y, 209, "Çıkış", tensor(g["output"][1:]), LILAC, VIOLET)
        arrow(716, y + 38, 752)
    p.box(754, 173, 160, 175, CREAM, 10, GOLD)
    p.text(834, 215, "Kutu → iz", 21, INK, "middle", True)
    p.text(834, 254, "Zaman", 18, INK, "middle")
    p.text(834, 278, "damgalı", 18, INK, "middle")
    p.text(834, 302, "eşleme", 18, INK, "middle")
    for k, y in [("C5W", 173), ("SEG18", 272)]:
        arrow(915, y + 38, 939)
        node(941, y, 178, k, tensor(graphs[k]["input"][1:]), MINT, TEAL)
    p.line(38, 375, 1122, 375)
    p.text(42, 410, "SEG18    /    Kodlayıcı ve iki atlama bağlantısı", 21, bold=True)
    layers = graphs["SEG18"]["layers"]
    for i, (idx, name) in enumerate([(1, "Evrişim"), (4, "İndirgeme"), (7, "Dar katman"),
                                     (9, "Birleşim"), (13, "Birleşim"), (16, "Maske")]):
        x = 42 + 184 * i
        fill, color = (MINT, TEAL) if i == 5 else (LILAC, VIOLET) if i >= 3 else (PALE, BLUE)
        node(x, 457, 157, name, tensor(layers[idx][1:]), fill, color)
        if i < 5:
            arrow(x + 158, 495, x + 182)
    for a, b, y in [(120, 856, 438), (304, 672, 557)]:
        edge = 456 if y < 457 else 534
        p.series([(a, edge), (a, y), (b, y), (b, edge)], VIOLET)
    p.text(42, 603, "C5W her izde iki sınıf puanı üretir. SEG18 seçilen kırpım başına bir maske düzlemi verir.", 20, bold=True)
    p.text(42, 634, "Ham kareden doğrudan maske çıkmaz. Tespitte kaçan hayvan, izleyiciye ve maske seçimine ulaşmaz.", 18, GRAY)
    return p


def timing(data, result):
    b = data["board"]
    p = Plate(2, "O1 CPU süresini hangi aşama belirliyor?",
              "Toplam P95 her karede bağımsız ölçüldü. D3 için duruş, WS5 için dedektör en uzun aşamadır.",
              f'{b["frames"]} kayıtlı kare   •   {b["clips"]} kesit   •   Sıfırdan başlayan zaman ekseni   •   P95 (ms)', 682)
    x, width = 238, 746
    for t in range(0, 1001, 200):
        z = x + t * width / 1000
        p.line(z, 213, z, 606)
        p.text(z, 637, t, 17, GRAY, "middle")
    for i, (key, color) in enumerate([("D3", TEAL), ("WS5", BLUE)]):
        start = 48 + i * 490
        p.box(start, 170, 16, 16, color)
        p.text(start + 28, 185, f'{key}    •    500 ms üstü {result["board"][key]["over_ms"][500]}/76', 19, color, bold=True)
    p.line(x + width / 2, 213, x + width / 2, 606, GOLD, dashed=True)
    names = ["PNG okuma", "Dedektör", "İzleme", "Duruş", "Bölütleme", "Toplam"]
    for j, stage in enumerate(("decode", "detector", "tracking", "posture", "segmentation", "total")):
        y = 224 + j * 65
        p.text(48, y + 24, names[j], 19, bold=(j == 5))
        for i, (key, color) in enumerate([("D3", TEAL), ("WS5", BLUE)]):
            val = b["systems"][key]["stages_ms"][stage]["p95"]
            size = width * val / 1000
            p.box(x, y + i * 23, size, 17, color)
            p.text(1103, y + 15 + i * 23, tr(val, 3), 17, color, "end", True)
    p.text(48, 664, "Kesikli çizgi 500 ms referansını gösterir. Aşama yüzdelikleri toplanamaz.", 17, GRAY)
    return p


def detection(data, result):
    source = data["teacher"]
    p = Plate(3, "WS10 küçük kutularda kazanıyor, toplamda geriliyor",
              "Kısmi Teacher kutularına karşı puan taraması ve aynı muhafazakâr oran koşulundaki eşleşmeler. "
              "Yargısız tahminlerin gerçek sınıfı bilinmiyor.",
              f'{source["frames"]} kare   •   {source["references"]} kısmi referans   •   Bir kutu en fazla bir tahminle eşleşir', 610)
    p.text(48, 184, "Muhafazakâr oran (%)", 19, bold=True)
    p.text(652, 184, "Ortak tabanda eşleşme sayısı", 19, bold=True)
    for j in range(6):
        x = 92 + 94 * j
        y = 508 - 50 * j
        p.line(x, 258, x, 508)
        p.line(92, y, 562, y)
        p.text(x, 536, 20*j, 16, GRAY, "middle")
        p.text(79, y+5, 20*j, 16, GRAY, "end")
    floor = source["floor"][0] / source["floor"][1]
    y = 508 - 250 * floor
    p.line(92, y, 562, y, GOLD, 2, dashed=True)
    for j, (name, color) in enumerate([("WS5", GRAY), ("WS9", BLUE), ("WS10", TEAL)]):
        p.line(92+145*j, 220, 118+145*j, 220, color, 4)
        p.text(128+145*j, 226, name, 18, color, bold=True)
        p.series([(92 + 470*x, 508 - 250*y) for x, y in source["models"][name]["curve"]], color)
        pt = result["teacher"][name]["equal"]
        p.box(88 + 470*pt["recall"], 504 - 250*pt["proxy"], 8, 8, color, 1, "#FFFFFF")
    p.text(326, 570, "Teacher duyarlılığı (%)", 18, GRAY, "middle")
    for x, label in [(660, "Model"), (877, "Tümü"), (984, "Küçük"), (1098, "Yatış")]:
        p.text(x, 229, label, 17, GRAY, "start" if x == 660 else "end", True)
    for j, key in enumerate(["WS5", "WS7", "WS8", "WS9", "WS10"]):
        y = 273 + j * 47
        p.box(642, y - 31, 477, 42, PALE if key == "WS9" else MINT if key == "WS10" else "#F3F6F9", 6)
        p.text(660, y, key, 19, bold=True)
        for x, field in [(877, "matched"), (984, "small"), (1098, "lying")]:
            p.text(x, y, result["teacher"][key]["equal"][field], 20, INK, "end", True)
    diff = result["ws10_minus_ws9"]
    p.text(660, 514, "WS10 − WS9", 17, bold=True)
    for x, field in [(877, "matched"), (984, "small"), (1098, "lying")]:
        value = diff[field]
        p.text(x, 514, f"{value:+d}", 20, TEAL if value > 0 else RED, "end", True)
    p.text(652, 564, f"Kesikli taban   ·   2024 / 3644 = %{tr(floor * 100, 3)}", 18, GRAY)
    return p


def training(data, _):
    p = Plate(4, "İlk on eğitim döneminde kutu kaybı ve mAP50",
              "Eğitim ve doğrulama kutu kayıpları ile eğiticinin bildirdiği mAP50. "
              "Puan dizisi aynı dönemler boyunca düzenli artmıyor.",
              "YOLO11n   •   On arşivlenmiş dönem   •   Eğitimci ölçümleri   •   Yatay eksen eğitim dönemi", 536)
    rows = data["training"]
    for base, title, lower, upper in [(92, "Kutu kaybı", .8, 1.6), (668, "Eğitici mAP50", 0, .6)]:
        p.text(base, 185, title, 20, bold=True)
        for j in range(5):
            y = 446 - 49 * j
            p.text(base - 10, y + 6, tr(lower + j*(upper-lower)/4, 2), 16, GRAY, "end")
            p.line(base, y, base+423, y)
        for epoch in range(1, 11):
            p.text(base + 47*(epoch-1), 475, epoch, 16, GRAY, "middle")
        columns = [1, 2] if base == 92 else [3]
        for j, idx in enumerate(columns):
            color = [None, BLUE, VIOLET, TEAL][idx]
            label = ["", "Eğitim", "Doğrulama", "Kayıtlı mAP50"][idx]
            p.line(base + j*170, 218, base+23+j*170, 218, color, 4)
            p.text(base+33+j*170, 224, label, 17, color, bold=True)
            p.series([(base+47*(r[0]-1), 446-196*(r[idx]-lower)/(upper-lower)) for r in rows], color, True)
    p.text(48, 513, "Kutu kaybı için eksen 0,80’den başlar. Ayrı dedektör ölçümündeki AP50 bu eğriye eklenmedi.", 17, GRAY)
    return p


def selection(data, _):
    p = Plate(5, "Aynı altı maske hakkı, farklı iz sürekliliği",
              "İki saniyelik pencerelerin beş gözleminde de kabul edilen birer maske aranır. "
              "Dört süreklilik ve iki örtüşme seçimi, iki kayıtta da tüm uygun pencerelere ulaşıyor.",
              "Mac üzerinde sayısal tekrar   •   Her satırda 414 seçim   •   Sıra süreklilik + örtüşme", 520)
    for x, name in [(48, "Dağılım"), (218, "D3   /   tam pencere"), (689, "WS5   /   tam pencere")]:
        p.text(x, 193, name, 19, bold=True)
    for j, policy in enumerate(["6+0", "4+2", "3+3", "0+6"]):
        y = 234 + j * 56
        p.text(48, y+19, policy, 22, bold=True)
        for model, x, color in [("D3", 218, TEAL), ("WS5", 689, BLUE)]:
            row = data["selection"][model][policy]
            covered, total = row["full"], row["windows"]
            p.box(x, y, 282, 24, "#E7EFF5", 4)
            if covered:
                p.box(x, y, 282*covered/total, 24, color, 4)
            p.text(x+379, y+20, f"{covered}/{total}", 20, color if covered else RED, "end", True)
    p.line(38, 453, 1122, 453)
    p.text(48, 490, "Her pencere 5 gözlemden oluşur. Pencereler örtüşebilir. Bir pencere bir hayvan sayılmaz.", 19, GRAY)
    return p


PLATES = {"pipeline": architecture, "o1": timing, "detectors": detection,
          "training": training, "selection": selection}


def write(data, result, directory):
    directory.mkdir(parents=True, exist_ok=False)
    for name, make in PLATES.items():
        (directory / f"rc1-{name}.svg").write_text(make(data, result).finish(), encoding="utf-8")
