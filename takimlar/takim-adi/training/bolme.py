#!/usr/bin/env python3
"""Nesne-grubu bölme aracı.

Girdi klasöründeki fotoğrafların dosya adı nesne kimliğiyle başlar (ör. pet-0123_a.jpg ->
nesne "pet-0123"; kimlik = ilk '_' öncesi). Aynı nesnenin tüm fotoğrafları aynı bölmeye
(train/val/test) düşer; böylece test setine aynı nesneden sızıntı olmaz. Ardından bölmeler
arası yakın-kopya denetimi (dHash/aHash, Hamming <= eşik) yapılır ve rapor yazılır.

Sınıf klasörü varsa (girdi/<sinif>/...) yapı korunur; yoksa düz klasör olarak işlenir.
Varsayılan: kopyalama yapmaz (kuru çalıştırma); --kopyala ile dosyaları yazar.
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

UZANTILAR = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def nesne_kimligi(yol: Path) -> str:
    return yol.stem.split("_")[0]


def ahash(yol: Path, boyut: int = 8) -> int:
    with Image.open(yol) as img:
        g = np.asarray(img.convert("L").resize((boyut, boyut), Image.BILINEAR), dtype=np.float32)
    return bitler(g > g.mean())


def dhash(yol: Path, boyut: int = 8) -> int:
    with Image.open(yol) as img:
        g = np.asarray(img.convert("L").resize((boyut + 1, boyut), Image.BILINEAR), dtype=np.float32)
    return bitler(g[:, 1:] > g[:, :-1])


def bitler(maske: np.ndarray) -> int:
    return int("".join("1" if b else "0" for b in maske.flatten()), 2)


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def bol(nesneler: list[str], oranlar: tuple[float, float, float], tohum: int) -> dict[str, str]:
    nesneler = sorted(nesneler)
    random.Random(tohum).shuffle(nesneler)
    n = len(nesneler)
    n_train = round(n * oranlar[0])
    n_val = round(n * oranlar[1])
    atama = {}
    for i, o in enumerate(nesneler):
        atama[o] = "train" if i < n_train else ("val" if i < n_train + n_val else "test")
    return atama


def yakin_kopyalar(bolmeler: dict[str, list[Path]], hash_fn, esik: int):
    """Farklı bölmeler arasındaki, Hamming <= esik olan görüntü çiftleri."""
    hashler = [(ad, yol, hash_fn(yol)) for ad, yollar in bolmeler.items() for yol in yollar]
    cift = []
    for i in range(len(hashler)):
        for j in range(i + 1, len(hashler)):
            if hashler[i][0] != hashler[j][0] and hamming(hashler[i][2], hashler[j][2]) <= esik:
                cift.append((hashler[i][0], str(hashler[i][1]), hashler[j][0], str(hashler[j][1]),
                             hamming(hashler[i][2], hashler[j][2])))
    return cift


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("girdi", type=Path)
    ap.add_argument("--cikti", type=Path, help="bölmelerin kopyalanacağı klasör (--kopyala ile)")
    ap.add_argument("--oran", type=float, nargs=3, default=(0.7, 0.15, 0.15), metavar=("TRAIN", "VAL", "TEST"))
    ap.add_argument("--tohum", type=int, default=42)
    ap.add_argument("--hash", choices=("dhash", "ahash"), default="dhash")
    ap.add_argument("--hamming", type=int, default=5)
    ap.add_argument("--kopyala", action="store_true")
    ap.add_argument("--rapor", type=Path, default=Path("bolme_raporu.json"))
    a = ap.parse_args()

    if abs(sum(a.oran) - 1.0) > 1e-6:
        print("HATA: oranların toplamı 1 olmalı", file=sys.stderr)
        return 2
    dosyalar = sorted(y for y in a.girdi.rglob("*") if y.is_file() and y.suffix.lower() in UZANTILAR)
    if not dosyalar:
        print("HATA: görüntü bulunamadı", file=sys.stderr)
        return 2

    gruplar = defaultdict(list)
    for y in dosyalar:
        gruplar[nesne_kimligi(y)].append(y)
    atama = bol(list(gruplar), tuple(a.oran), a.tohum)
    bolmeler = {"train": [], "val": [], "test": []}
    for nesne, yollar in gruplar.items():
        bolmeler[atama[nesne]].extend(yollar)

    cift = yakin_kopyalar(bolmeler, dhash if a.hash == "dhash" else ahash, a.hamming)
    rapor = {
        "nesne_sayisi": len(gruplar),
        "goruntu_sayisi": {k: len(v) for k, v in bolmeler.items()},
        "nesne_sayisi_bolme": {k: sum(1 for o in atama.values() if o == k) for k in bolmeler},
        "hash": a.hash, "hamming_esigi": a.hamming, "tohum": a.tohum,
        "yakin_kopya_cift_sayisi": len(cift),
        "yakin_kopyalar": [dict(zip(("bolme_a", "dosya_a", "bolme_b", "dosya_b", "mesafe"), c)) for c in cift],
    }
    a.rapor.write_text(json.dumps(rapor, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in rapor.items() if k != "yakin_kopyalar"}, ensure_ascii=False))
    if cift:
        print(f"UYARI: {len(cift)} yakın-kopya çifti bölmeler arasında; ayrıntı: {a.rapor}", file=sys.stderr)

    if a.kopyala:
        if not a.cikti:
            print("HATA: --kopyala için --cikti gerekli", file=sys.stderr)
            return 2
        for ad, yollar in bolmeler.items():
            for y in yollar:
                goreli = y.relative_to(a.girdi)
                hedef = a.cikti / ad / goreli
                hedef.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(y, hedef)
    return 1 if cift else 0


if __name__ == "__main__":
    sys.exit(main())
