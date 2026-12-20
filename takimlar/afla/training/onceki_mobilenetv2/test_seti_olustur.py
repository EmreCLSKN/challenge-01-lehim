#!/usr/bin/env python3
"""veri/test kümesinden T3 "Sınıflandırma" biçiminde test-seti/ oluşturur.

test-seti/siniflar.txt + test-seti/goruntuler/{temiz,supheli}/. Eğitim ve doğrulama kümelerindeki
hiçbir incir buraya girmez (ayrım hazirla_*.py betiklerinde incir başına yapılır). Görüntüler en
fazla 640 px genişliğe küçültülür; toplam örnek 500'ü geçmeyecek şekilde, gerçek veriye öncelik
verilerek seçilir.

    python3 training/test_seti_olustur.py --veri veri --hedef test-seti --en-fazla 500
"""
import argparse
import random
import shutil
from pathlib import Path

import cv2

ap = argparse.ArgumentParser()
ap.add_argument("--veri", type=Path, required=True)
ap.add_argument("--hedef", type=Path, required=True)
ap.add_argument("--en-fazla", type=int, default=500)
ap.add_argument("--tohum", type=int, default=3)
args = ap.parse_args()

siniflar = ["temiz", "supheli"]
for s in siniflar:
    shutil.rmtree(args.hedef / "goruntuler" / s, ignore_errors=True)
    (args.hedef / "goruntuler" / s).mkdir(parents=True)
(args.hedef / "siniflar.txt").write_text("\n".join(siniflar) + "\n", encoding="utf-8")

tum = [p for s in siniflar for p in sorted((args.veri / "test" / s).glob("*.jpg"))]
gercek = [p for p in tum if p.name.startswith("gercek_")]
sentetik = [p for p in tum if not p.name.startswith("gercek_")]
random.Random(args.tohum).shuffle(sentetik)
secili = gercek[: args.en_fazla] + sentetik[: max(0, args.en_fazla - len(gercek))]
for p in secili:
    hedef = args.hedef / "goruntuler" / p.parent.name / p.name
    img = cv2.imread(str(p))
    if img.shape[1] > 640:  # yalnız büyük kareler küçültülür; diğerleri olduğu gibi kopyalanır
        img = cv2.resize(img, (640, round(img.shape[0] * 640 / img.shape[1])), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(hedef), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    else:
        shutil.copy2(p, hedef)
say = {s: sum(1 for p in secili if p.parent.name == s) for s in siniflar}
print(f"{len(secili)} örnek ({len(gercek)} gerçek, {len(secili) - min(len(gercek), args.en_fazla)} sentetik):", say)
