#!/usr/bin/env python3
"""AFLA'nın sentetik incir üreticisinin çıktısını sınıf klasörlerine ayırır.

Üretici (AFLA reposu, simulation-synth-dataset dalı, sim/tools/synth_dataset.py) aynı incirleri
kabindeki gibi 365 nm UV altında ve sarı filtrenin arkasından çizer; hangi görüntüde floresan
(BGY) lekesinin GÖRÜNDÜĞÜNÜ bilir. Etiket görüntü başınadır: lekesi görünen kare "supheli",
görünmeyen kare "temiz". (Enfekte bir incirin lekesi alt yüzdeyse o kare "temiz" görünür; bu,
tek kameralı düzeneğin bilinen sınırıdır ve README'de belirtilmiştir.)

Ayrım incir başınadır: bir incirin bütün görüntüleri aynı kümeye (train/valid/test) düşer.

    python3 sim/tools/synth_dataset.py --figs 220 --views 6 --bottom 0 --input uv \
        --task detect --seed 11 --out /tmp/synth_uv            # AFLA reposunda
    python3 training/hazirla_sentetik.py --kaynak /tmp/synth_uv --hedef veri
"""
import argparse
import csv
import shutil
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--kaynak", type=Path, required=True)
ap.add_argument("--hedef", type=Path, required=True)
args = ap.parse_args()

sayac = {}
with open(args.kaynak / "manifest.csv", newline="") as f:
    for r in csv.DictReader(f):
        kume = {"train": "train", "valid": "valid", "test": "test"}[r["split"]]
        sinif = "supheli" if int(r["bgy_boxes"]) > 0 else "temiz"
        hedef = args.hedef / kume / sinif / f"sentetik_{Path(r['image']).stem.replace('synth_', '')}.jpg"
        hedef.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(args.kaynak / r["image"], hedef)
        sayac[(kume, sinif)] = sayac.get((kume, sinif), 0) + 1
for k in sorted(sayac):
    print(*k, sayac[k])
