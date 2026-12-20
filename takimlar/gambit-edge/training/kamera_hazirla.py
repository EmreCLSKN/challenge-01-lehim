#!/usr/bin/env python3
"""Paneldeki rehberli toplamanın (src/panel.py, /toplama) fotoğraflarını etiketli kare kesitlerine çevirir.

Her toplama klasöründe adim-NNN.jpg + adim-NNN.json (fen ve a8,h8,h1,a1 köşeleri) bulunur.
Köşelerden perspektif düzeltilir, 64 kare kesilir ve FEN'den etiketlenir.

Çıktı: <cikti>/{train,val}/<sinif>/kam-<oturum>-<adim>_<kare>.jpg
--ayir ile verilen adımlar (ör. 5 10 15) val'e, kalanlar train'e yazılır.

    python3 training/kamera_hazirla.py --toplama ~/veri/kamera/toplama-* --cikti ~/veri/kamera_kareler --ayir 5 10 15
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import tahta  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--toplama", type=Path, nargs="+", required=True)
    ap.add_argument("--cikti", type=Path, required=True)
    ap.add_argument("--ayir", type=int, nargs="*", default=[], help="val'e ayrılacak adım numaraları")
    a = ap.parse_args()

    if a.cikti.exists():
        shutil.rmtree(a.cikti)
    for b in ("train", "val"):
        for s in tahta.SINIFLAR:
            (a.cikti / b / s).mkdir(parents=True, exist_ok=True)
    sayac = {"train": 0, "val": 0}
    for klasor in a.toplama:
        oturum = klasor.name.replace("toplama-", "")
        for js in sorted(klasor.glob("adim-*.json")):
            jpg = js.with_suffix(".jpg")
            if not jpg.exists():
                continue
            adim = int(js.stem.split("-")[1])
            j = json.loads(js.read_text())
            duz = tahta.duzlestir(cv2.imread(str(jpg)), np.float32(j["koseler"]))
            bolum = "val" if adim in a.ayir else "train"
            for k, (kesit, sinif) in enumerate(zip(tahta.kare_kesitleri(duz), tahta.fen_etiketleri(j["fen"]))):
                ad = f"kam-{oturum}-{adim:03d}_{tahta.kare_adi(k)}.jpg"
                cv2.imwrite(str(a.cikti / bolum / sinif / ad), kesit, [cv2.IMWRITE_JPEG_QUALITY, 95])
                sayac[bolum] += 1
    print(sayac)


if __name__ == "__main__":
    main()
