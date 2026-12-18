#!/usr/bin/env python3
"""Ucus kaydindan esit aralikli kareleri secip (drone kamerasi + kutular | takip kamerasi) mozaik yapar."""
import argparse
import os
import sys

from PIL import Image, ImageDraw

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from ev_dunyasi import SINIFLAR  # noqa: E402

RENK = [(0, 200, 0), (220, 0, 0), (255, 220, 0), (90, 90, 255), (0, 220, 220), (220, 0, 220)]


def kutulu(yol_jpg):
    im = Image.open(yol_jpg).convert("RGB")
    w, h = im.size
    d = ImageDraw.Draw(im)
    txt = yol_jpg[:-4] + ".txt"
    if os.path.exists(txt):
        for s in open(txt):
            p = s.split()
            if len(p) != 5:
                continue
            c = int(p[0])
            x, y, bw, bh = (float(v) for v in p[1:])
            d.rectangle([(x - bw / 2) * w, (y - bh / 2) * h, (x + bw / 2) * w, (y + bh / 2) * h], outline=RENK[c], width=3)
            d.text(((x - bw / 2) * w + 3, (y - bh / 2) * h + 2), SINIFLAR[c], fill=RENK[c])
    return im


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kayit", required=True)
    ap.add_argument("--cikti", required=True)
    ap.add_argument("--adet", type=int, default=6)
    a = ap.parse_args()
    dk = sorted(f for f in os.listdir(os.path.join(a.kayit, "drone")) if f.endswith(".jpg"))
    tk = sorted(f for f in os.listdir(os.path.join(a.kayit, "takip")) if f.endswith(".jpg"))
    sw, sh = 480, 300
    mozaik = Image.new("RGB", (sw * 2, sh * a.adet), (30, 30, 30))
    for i in range(a.adet):
        j = int((i + 0.5) * len(dk) / a.adet)
        im = kutulu(os.path.join(a.kayit, "drone", dk[j])).resize((400, 300))
        mozaik.paste(im, (40, i * sh))
        if tk:
            k = min(int(j * len(tk) / max(len(dk), 1)), len(tk) - 1)
            t = Image.open(os.path.join(a.kayit, "takip", tk[k])).convert("RGB").resize((sw, int(sw * 9 / 16)))
            mozaik.paste(t, (sw, i * sh + (sh - t.size[1]) // 2))
        ImageDraw.Draw(mozaik).text((4, i * sh + 4), dk[j][5:10], fill=(255, 255, 255))
    mozaik.save(a.cikti, quality=88)


if __name__ == "__main__":
    main()
