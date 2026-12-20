#!/usr/bin/env python3
"""Demo klasorunden (drone/ + takip/) yan yana hareketli GIF onizleme uretir (yer gercegi kutulariyla)."""
import argparse
import os
import sys

from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ozet_mozaik import kutulu  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", required=True)
    ap.add_argument("--cikti", required=True)
    ap.add_argument("--bas", type=int, default=0)
    ap.add_argument("--son", type=int, default=400)
    ap.add_argument("--adim", type=int, default=3)
    a = ap.parse_args()
    kareler = []
    for i in range(a.bas, a.son, a.adim):
        d = os.path.join(a.demo, "drone", f"kare_{i:05d}.jpg")
        t = os.path.join(a.demo, "takip", f"kare_{i:05d}.jpg")
        if not os.path.exists(d):
            break
        sol = kutulu(d).resize((360, 270))
        sag = Image.open(t).convert("RGB").resize((480, 270))
        k = Image.new("RGB", (840, 300), (20, 20, 20))
        k.paste(sol, (0, 30))
        k.paste(sag, (360, 30))
        cz = ImageDraw.Draw(k)
        cz.text((8, 8), "drone kamerasi (kutular: simulasyon etiketi)", fill=(255, 255, 255))
        cz.text((368, 8), "PX4 ile otonom ucan drone (dis kamera)", fill=(255, 255, 255))
        kareler.append(k.quantize(colors=128))
    kareler[0].save(a.cikti, save_all=True, append_images=kareler[1:], duration=int(1000 * a.adim / 12), loop=0)
    print(len(kareler), "kare ->", a.cikti, os.path.getsize(a.cikti) // 1024, "KB")


if __name__ == "__main__":
    main()
