#!/usr/bin/env python3
"""chesscog sentetik veri setinden 13 sınıflı kare kesitleri üretir.

Veri: Wölflein & Arandjelović (2021), https://doi.org/10.17605/OSF.IO/XF3KA, CC BY 4.0.
Her görüntünün yanında FEN, tahtanın 4 köşesi (sırasız) ve taş kutuları olan bir JSON bulunur.
Köşeler görüntüde sıralanır; hangi köşenin a8 olduğu, taş kutularının tabanlarının FEN'deki
karelere en iyi oturduğu dönüş seçilerek bulunur. Sonra tahta düzeltilip 64 kare kesilir.

Çıktı: <cikti>/<bolum>/<sinif>/<bolum>_<no>_<kare>.jpg

    python3 training/chesscog_hazirla.py --kaynak ~/veri/chesscog --cikti ~/veri/kareler
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import tahta  # noqa: E402


def yon_bul(sirali: np.ndarray, parcalar: list[dict]) -> tuple[np.ndarray, float]:
    """Sıralı köşelerden a8,h8,h1,a1 sırasını bulur. Dönüş: (köşeler, uyum oranı)."""
    if not parcalar:
        return sirali, 0.0
    tabanlar = []
    for p in parcalar:
        x, y, w, h = p["box"]
        tabanlar.append((x + w / 2, y + h - 0.2 * w))  # taşın tabanı kutunun alt kenarına yakın
    tabanlar = np.float32(tabanlar).reshape(-1, 1, 2)
    en_iyi, en_iyi_puan = sirali, -1.0
    for r in range(4):
        k = np.roll(sirali, -r, axis=0)
        H, _ = tahta.homografi(k, kare_px=1, kenar=0)
        q = cv2.perspectiveTransform(tabanlar, H).reshape(-1, 2)
        puan = 0
        for (x, y), p in zip(q, parcalar):
            sutun, satir = int(np.floor(x)), int(np.floor(y))
            if 0 <= sutun < 8 and 0 <= satir < 8 and f"{tahta.SUTUNLAR[sutun]}{8 - satir}" == p["square"]:
                puan += 1
        puan /= len(parcalar)
        if puan > en_iyi_puan:
            en_iyi, en_iyi_puan = k, puan
    return en_iyi, en_iyi_puan


def isle(is_):
    json_yolu, bolum, cikti, bos_orani, tohum = is_
    rng = random.Random(tohum)
    etiket = json.loads(Path(json_yolu).read_text())
    goruntu = cv2.imread(str(Path(json_yolu).with_suffix(".png")))
    if goruntu is None:
        return "okunamadi", 0
    koseler, uyum = yon_bul(tahta.koseleri_sirala(etiket["corners"]), etiket.get("pieces", []))
    if uyum < 0.8:
        return "yon_belirsiz", 0
    duz = tahta.duzlestir(goruntu, koseler)
    no = Path(json_yolu).stem
    yazilan = 0
    for i, (kesit, sinif) in enumerate(zip(tahta.kare_kesitleri(duz), tahta.fen_etiketleri(etiket["fen"]))):
        if sinif == "bos" and rng.random() > bos_orani:
            continue
        hedef = Path(cikti) / bolum / sinif / f"{bolum}_{no}_{tahta.kare_adi(i)}.jpg"
        cv2.imwrite(str(hedef), kesit, [cv2.IMWRITE_JPEG_QUALITY, 92])
        yazilan += 1
    return "tamam", yazilan


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kaynak", default=os.path.expanduser("~/veri/chesscog"))
    ap.add_argument("--cikti", default=os.path.expanduser("~/veri/kareler"))
    ap.add_argument("--bolumler", nargs="+", default=["train", "val", "test"])
    ap.add_argument("--bos-orani", type=float, default=0.25,
                    help="boş karelerin ne kadarı tutulsun (boşlar taşlardan çok fazla)")
    ap.add_argument("--en-fazla", type=int, default=0, help="bölüm başına en fazla görüntü (0: hepsi)")
    ap.add_argument("--is-parcacigi", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    a = ap.parse_args()

    for bolum in a.bolumler:
        jsonlar = sorted((Path(a.kaynak) / bolum).glob("*.json"))
        if a.en_fazla:
            jsonlar = jsonlar[: a.en_fazla]
        if not jsonlar:
            print(f"{bolum}: görüntü yok, atlanıyor")
            continue
        for s in tahta.SINIFLAR:
            (Path(a.cikti) / bolum / s).mkdir(parents=True, exist_ok=True)
        isler = [(str(j), bolum, a.cikti, a.bos_orani, hash((bolum, j.stem)) & 0xFFFF) for j in jsonlar]
        sayac, toplam = {}, 0
        with Pool(a.is_parcacigi) as havuz:
            for n, (durum, yazilan) in enumerate(havuz.imap_unordered(isle, isler, chunksize=4), 1):
                sayac[durum] = sayac.get(durum, 0) + 1
                toplam += yazilan
                if n % 100 == 0 or n == len(isler):
                    print(f"{bolum}: {n}/{len(isler)} görüntü, {toplam} kare, {sayac}", flush=True)
        dagilim = {s: len(os.listdir(Path(a.cikti) / bolum / s)) for s in tahta.SINIFLAR}
        print(f"{bolum} sınıf dağılımı: {dagilim}", flush=True)


if __name__ == "__main__":
    main()
