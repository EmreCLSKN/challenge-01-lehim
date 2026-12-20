#!/usr/bin/env python3
"""Sınıf klasörlerindeki kare kesitlerini Edge AI Model Maker'ın sınıflandırma formatına çevirir.

Girdi:  <kaynak>/<bolum>/<sinif>/*.jpg   (chesscog_hazirla.py, telefon_hazirla.py ya da kamera_hazirla.py çıktısı)
Çıktı:  <cikti>/train/*.jpg, <cikti>/val/*.jpg,
        <cikti>/annotations/instances_train.json, instances_val.json  (COCO biçimi, category_id = sınıf sırası + 1)

Dosyalar mümkünse sabit bağlantı (hard link) ile, değilse kopyalanarak konur. Çıktı Model Maker
klasörünün içinde olmalı, çünkü eğitim distrobox kutusunda çalışıyor.

    python3 training/modelmaker_veri.py --kaynak ~/veri/kareler \\
        --egitim train --dogrulama val \\
        --cikti ~/edgeai-tensorlab/edgeai-modelmaker/data/projects/satranc/dataset
"""
from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from tahta import SINIFLAR  # noqa: E402


def topla(kaynak: Path, bolumler: list[str], en_fazla: int, rng: random.Random):
    ornekler = []
    for bolum in bolumler:
        for no, sinif in enumerate(SINIFLAR):
            d = kaynak / bolum / sinif
            dosyalar = sorted(d.glob("*.jpg")) if d.is_dir() else []
            rng.shuffle(dosyalar)
            if en_fazla:
                dosyalar = dosyalar[:en_fazla]
            ornekler += [(f, no + 1) for f in dosyalar]
    return ornekler


def yaz(ornekler, hedef: Path, ann: Path):
    hedef.mkdir(parents=True, exist_ok=True)
    images, annotations = [], []
    for i, (f, kat) in enumerate(ornekler, 1):
        ad = f.name
        h = hedef / ad
        if not h.exists():
            try:
                os.link(f, h)
            except OSError:
                shutil.copy2(f, h)
        images.append({"id": i, "file_name": ad, "width": 0, "height": 0})
        annotations.append({"id": i, "image_id": i, "category_id": kat, "bbox": None, "segmentation": [],
                            "iscrowd": 0, "area": 0, "ignore": 0})
    veri = {"info": {}, "categories": [{"id": i + 1, "name": s} for i, s in enumerate(SINIFLAR)],
            "images": images, "annotations": annotations}
    ann.parent.mkdir(parents=True, exist_ok=True)
    ann.write_text(json.dumps(veri))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kaynak", type=Path, nargs="+", default=[Path("~/veri/kareler").expanduser()],
                    help="bir ya da birden çok kök (ör. chesscog kareleri ve kendi verimiz)")
    ap.add_argument("--egitim", nargs="+", default=["train"])
    ap.add_argument("--dogrulama", nargs="+", default=["val"])
    ap.add_argument("--cikti", type=Path, required=True)
    ap.add_argument("--sinif-basina-en-fazla", type=int, default=0, help="her kök/bölüm/sınıf için üst sınır")
    a = ap.parse_args()

    rng = random.Random(0)
    for ad, bolumler in (("train", a.egitim), ("val", a.dogrulama)):
        ornekler = []
        for kok in a.kaynak:
            ornekler += topla(kok, bolumler, a.sinif_basina_en_fazla, rng)
        if a.cikti.joinpath(ad).exists():
            shutil.rmtree(a.cikti / ad)
        yaz(ornekler, a.cikti / ad, a.cikti / "annotations" / f"instances_{ad}.json")
        dagilim = {s: sum(1 for _, k in ornekler if k == i + 1) for i, s in enumerate(SINIFLAR)}
        print(f"{ad}: {len(ornekler)} örnek {dagilim}")


if __name__ == "__main__":
    main()
