#!/usr/bin/env python3
"""test oturumunun kare kesitlerinden test-seti/ klasörünü oluşturur (en fazla 500 kesit).

Önce birkaç tahtanın 64 karesinin tamamı alınır (tahta_tam_dogruluk için), kalan yer
taşlı kareler ağırlıklı ve sınıflar dengeli olacak şekilde doldurulur.

    python3 training/test_seti_hazirla.py --kaynak ~/veri/kendi/test --tam-tahta 4
"""
from __future__ import annotations

import argparse
import random
import shutil
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from tahta import SINIFLAR  # noqa: E402

HEDEF = Path(__file__).resolve().parent.parent / "test-seti"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kaynak", type=Path, required=True)
    ap.add_argument("--en-fazla", type=int, default=500)
    ap.add_argument("--tam-tahta", type=int, default=4)
    ap.add_argument("--tohum", type=int, default=0)
    ap.add_argument("--hedef", type=Path, default=HEDEF, help="çıktı klasörü (varsayılan takımın test-seti/)")
    a = ap.parse_args()
    hedef = a.hedef
    rng = random.Random(a.tohum)

    sinif_dosya = {s: sorted((a.kaynak / s).glob("*.jpg")) for s in SINIFLAR}
    tahtalar = defaultdict(list)
    for s, fs in sinif_dosya.items():
        for f in fs:
            tahtalar[f.stem.rsplit("_", 1)[0]].append((f, s))
    tam = [k for k, v in tahtalar.items() if len(v) == 64]
    rng.shuffle(tam)
    secilen = [x for k in tam[: a.tam_tahta] for x in tahtalar[k]]
    kullanilan = {f for f, _ in secilen}

    kalan = a.en_fazla - len(secilen)
    havuz = {s: [f for f in fs if f not in kullanilan] for s, fs in sinif_dosya.items()}
    for fs in havuz.values():
        rng.shuffle(fs)
    while kalan > 0 and any(havuz.values()):
        for s in SINIFLAR:  # sırayla her sınıftan birer tane: dengeli
            if havuz[s] and kalan > 0:
                secilen.append((havuz[s].pop(), s))
                kalan -= 1

    if (hedef / "goruntuler").exists():
        shutil.rmtree(hedef / "goruntuler")
    for f, s in secilen:
        (hedef / "goruntuler" / s).mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, hedef / "goruntuler" / s / f.name)
    (hedef / "siniflar.txt").write_text("\n".join(SINIFLAR) + "\n")
    dagilim = {s: sum(1 for _, x in secilen if x == s) for s in SINIFLAR}
    print(f"{len(secilen)} kesit ({min(len(tam), a.tam_tahta)} tam tahta): {dagilim}")


if __name__ == "__main__":
    main()
