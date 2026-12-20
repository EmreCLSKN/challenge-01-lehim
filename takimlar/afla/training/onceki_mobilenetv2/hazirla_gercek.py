#!/usr/bin/env python3
"""AFLA düzeneğinde çekilen gerçek videoları / fotoğrafları eğitim verisine çevirir.

Çekim kuralı (README'deki "Veri toplama" bölümü): her incir kabinde, aynı kamera, aynı mesafe,
365 nm UV fener ve sarı filtreyle çekilir. Dosya adı sınıfı ve incir numarasını taşır:

    ham/temiz_07.mp4          7 numaralı temiz incir, videosu
    ham/supheli_03_alt.mp4    3 numaralı şüpheli incir, ikinci video (alt yüzü)
    ham/temiz_12_1.jpg        fotoğraf da olur

"supheli" = görüntüde parlak yeşilimsi-sarı (BGY) floresan GÖRÜNÜYOR. Enstitüden gelen aflatoksinli
bir incirin parlamayan yüzünü çekiyorsanız o videoyu "temiz" olarak değil, hiç kullanmayın ya da
adını "atla_..." yapın: etiket görüntüde görüneni anlatmalıdır.

Ayrım İNCİR başınadır, kare başına değil: bir incirin bütün kareleri aynı kümeye (train/valid/test)
düşer, böylece test setindeki incirleri model eğitimde hiç görmemiş olur (şartname md. 5).

    python3 training/hazirla_gercek.py --ham ham --hedef veri --her 6 --en-fazla 40
"""
from __future__ import annotations

import argparse
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from afla_t3.siniflandirici import ortadan_kirp  # noqa: E402

AD = re.compile(r"^(temiz|supheli)_(\d+)", re.I)
VIDEO = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}
FOTO = {".jpg", ".jpeg", ".png"}


def kumelere_ayir(incirler: list[str], test: float, valid: float, tohum: int) -> dict[str, str]:
    incirler = sorted(incirler, key=lambda s: int(s))
    random.Random(tohum).shuffle(incirler)
    n = len(incirler)
    nt = max(1, round(n * test)) if n >= 3 else 0
    nv = max(1, round(n * valid)) if n - nt >= 2 else 0
    return {i: ("test" if k < nt else "valid" if k < nt + nv else "train") for k, i in enumerate(incirler)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ham", type=Path, required=True)
    ap.add_argument("--hedef", type=Path, required=True)
    ap.add_argument("--her", type=int, default=6, help="videodan her N karede bir al")
    ap.add_argument("--en-fazla", type=int, default=40, help="bir videodan en fazla kare")
    ap.add_argument("--test", type=float, default=0.3, help="test kümesine ayrılan incir oranı")
    ap.add_argument("--valid", type=float, default=0.15)
    ap.add_argument("--keskinlik", type=float, default=0.0,
                    help="Laplace varyansı bundan düşük (bulanık) kareleri at; 0 = kapalı. UV kareleri "
                         "karanlık olduğu için değeri birkaç kareye bakarak seçin (ör. 5)")
    ap.add_argument("--tohum", type=int, default=7)
    args = ap.parse_args()

    dosyalar = defaultdict(list)       # (sinif, incir) -> dosyalar
    for yol in sorted(args.ham.iterdir()):
        m = AD.match(yol.stem)
        if m and yol.suffix.lower() in VIDEO | FOTO:
            dosyalar[(m.group(1).lower(), m.group(2))].append(yol)
        elif yol.is_file():
            print(f"atlandı (ad kurala uymuyor): {yol.name}")

    kume = {}
    for sinif in ("temiz", "supheli"):
        incirler = [i for (s, i) in dosyalar if s == sinif]
        kume.update({(sinif, i): k for i, k in kumelere_ayir(incirler, args.test, args.valid, args.tohum).items()})

    sayac = defaultdict(int)
    for (sinif, incir), yollar in sorted(dosyalar.items()):
        k = kume[(sinif, incir)]
        hedef = args.hedef / k / sinif
        hedef.mkdir(parents=True, exist_ok=True)
        for yol in yollar:
            kareler = []
            if yol.suffix.lower() in FOTO:
                kareler = [cv2.imread(str(yol))]
            else:
                cap = cv2.VideoCapture(str(yol))
                no = 0
                while len(kareler) < args.en_fazla:
                    ok, kare = cap.read()
                    if not ok:
                        break
                    if no % args.her == 0:
                        kareler.append(kare)
                    no += 1
                cap.release()
            for j, kare in enumerate(kareler):
                if kare is None:
                    continue
                gri = cv2.cvtColor(kare, cv2.COLOR_BGR2GRAY)
                if args.keskinlik and cv2.Laplacian(gri, cv2.CV_64F).var() < args.keskinlik:
                    continue
                kare = cv2.resize(ortadan_kirp(kare, 4 / 3), (640, 480), interpolation=cv2.INTER_AREA)
                ad = f"gercek_{sinif}_{int(incir):03d}_{yol.stem.lower().replace(' ', '_')[-12:]}_{j:03d}"
                ad = re.sub(r"[^a-z0-9_-]", "_", ad)
                cv2.imwrite(str(hedef / f"{ad}.jpg"), kare, [cv2.IMWRITE_JPEG_QUALITY, 92])
                sayac[(k, sinif)] += 1
    print("incir -> küme:", {f"{s}_{i}": k for (s, i), k in sorted(kume.items())})
    for k in sorted(sayac):
        print(*k, sayac[k])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
