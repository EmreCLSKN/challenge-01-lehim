#!/usr/bin/env python3
"""YOLO etiketlerini goruntulerin uzerine cizip bir kontrol mozaigi olusturur."""
import argparse
import glob
import os

from PIL import Image, ImageDraw

RENKLER = [(0, 200, 0), (220, 0, 0), (255, 200, 0), (90, 90, 90), (0, 150, 255), (160, 0, 200)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--veri", required=True)
    ap.add_argument("--cikti", required=True)
    ap.add_argument("--adet", type=int, default=12)
    a = ap.parse_args()
    siniflar = open(os.path.join(a.veri, "siniflar.txt")).read().split()
    dosyalar = sorted(glob.glob(os.path.join(a.veri, "goruntuler", "*.jpg")))
    adim = max(1, len(dosyalar) // a.adet)
    secilen = dosyalar[::adim][:a.adet]
    karolar = []
    for d in secilen:
        im = Image.open(d).convert("RGB")
        w, h = im.size
        cz = ImageDraw.Draw(im)
        et = os.path.join(a.veri, "etiketler", os.path.basename(d)[:-4] + ".txt")
        for s in open(et).read().strip().splitlines():
            c, x, y, bw, bh = s.split()
            c = int(c)
            x, y, bw, bh = float(x) * w, float(y) * h, float(bw) * w, float(bh) * h
            cz.rectangle([x - bw / 2, y - bh / 2, x + bw / 2, y + bh / 2], outline=RENKLER[c], width=3)
            cz.text((x - bw / 2 + 3, y - bh / 2 + 3), siniflar[c], fill=RENKLER[c])
        cz.text((5, 5), os.path.basename(d), fill=(255, 255, 255))
        karolar.append(im.resize((w // 2, h // 2)))
    sutun = 4
    satir = (len(karolar) + sutun - 1) // sutun
    kw, kh = karolar[0].size
    moz = Image.new("RGB", (kw * sutun, kh * satir))
    for i, k in enumerate(karolar):
        moz.paste(k, ((i % sutun) * kw, (i // sutun) * kh))
    moz.save(a.cikti, quality=90)
    print("yazildi:", a.cikti, len(karolar), "kare")


if __name__ == "__main__":
    main()
