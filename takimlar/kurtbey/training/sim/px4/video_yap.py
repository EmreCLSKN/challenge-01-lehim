#!/usr/bin/env python3
"""Kartta canli_demo.py --kaydet ile kaydedilen kareleri MP4 videoya cevirir.

Kullanim: python3 video_yap.py <kare_klasoru> <cikti.mp4> [--fps 12] [--baslangic 0] [--en-cok-sn 88]
Kareler kayit hiziyla (varsayilan 12 kare/sn, kartta olculen akis hizi) ve kesintisiz, ardisik
olarak yazilir: hizlandirma, kare atlama ya da kurgu yapilmaz. Yarisma videosu 30-90 sn
olmali; bu yuzden --baslangic karesinden itibaren en fazla --en-cok-sn saniyelik tek parca alinir.
"""
import argparse
import glob
import os

import cv2

ap = argparse.ArgumentParser()
ap.add_argument("klasor")
ap.add_argument("cikti")
ap.add_argument("--fps", type=float, default=12.0)
ap.add_argument("--baslangic", type=int, default=0)
ap.add_argument("--en-cok-sn", type=float, default=88.0)
a = ap.parse_args()

dosyalar = sorted(glob.glob(os.path.join(a.klasor, "*.jpg")))
if not dosyalar:
    raise SystemExit(f"{a.klasor} icinde kare yok")
dosyalar = dosyalar[a.baslangic:a.baslangic + int(a.fps * a.en_cok_sn)]
ilk = cv2.imread(dosyalar[0])
h, w = ilk.shape[:2]
yazici = cv2.VideoWriter(a.cikti, cv2.VideoWriter_fourcc(*"mp4v"), a.fps, (w, h))
for d in dosyalar:
    yazici.write(cv2.imread(d))
yazici.release()
print(f"{a.cikti}: kare {a.baslangic}-{a.baslangic + len(dosyalar) - 1}, {len(dosyalar)} kare, "
      f"{len(dosyalar) / a.fps:.1f} sn, {w}x{h}, {os.path.getsize(a.cikti) / 1e6:.1f} MB")
