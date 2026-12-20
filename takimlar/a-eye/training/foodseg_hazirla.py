#!/usr/bin/env python3
"""FoodSeg103 parquet dosyalarını eğitime hazır hale getirir.

Çıktılar (--cikti altında):
  foodseg/{train,val}/goruntuler/*.jpg   en uzun kenarı 640 px
  foodseg/{train,val}/maskeler/*.png     0 = yemek değil, 1 = yemek
  parcalar/*.png                          RGBA yemek parçaları (yalnız train): sentetik tepsi için

FoodSeg103: https://huggingface.co/datasets/EduardoPacheco/FoodSeg103 (Apache-2.0).
Etiket PNG'sinde 0 arka plan, 1-103 yemek sınıflarıdır; burada hepsi tek "yemek" sınıfına indirilir.
"""
from __future__ import annotations

import argparse
import io
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
from PIL import Image

EN_UZUN = 640
PARCA_EN_UZUN = 320
PARCA_MIN_PIKSEL = 1500


def kucult(img: np.ndarray, en_uzun: int, interp) -> np.ndarray:
    h, w = img.shape[:2]
    k = en_uzun / max(h, w)
    if k >= 1:
        return img
    return cv2.resize(img, (round(w * k), round(h * k)), interpolation=interp)


def parcalari_cikar(rgb: np.ndarray, etiket: np.ndarray, hedef: Path, ad: str) -> int:
    """Her yemek sınıfının en büyük bağlı bölgesini ve tüm yemek alanını RGBA olarak kaydeder."""
    sayi = 0
    maskeler = [("tum", (etiket > 0).astype(np.uint8))]
    for s in np.unique(etiket):
        if s == 0:
            continue
        maskeler.append((f"s{s}", (etiket == s).astype(np.uint8)))
    for etiket_adi, m in maskeler:
        n, cc, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        if n <= 1:
            continue
        i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        if stats[i, cv2.CC_STAT_AREA] < PARCA_MIN_PIKSEL:
            continue
        x, y, w, h = stats[i, :4]
        bolge = (cc[y:y + h, x:x + w] == i).astype(np.uint8) * 255
        rgba = np.dstack([rgb[y:y + h, x:x + w], bolge])
        rgba = kucult(rgba, PARCA_EN_UZUN, cv2.INTER_AREA)
        Image.fromarray(rgba).save(hedef / f"{ad}_{etiket_adi}.png", optimize=False)
        sayi += 1
    return sayi


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--parquet", type=Path, required=True, help="parquet dosyalarının klasörü")
    ap.add_argument("--cikti", type=Path, required=True)
    a = ap.parse_args()
    parca_dizini = a.cikti / "parcalar"
    parca_dizini.mkdir(parents=True, exist_ok=True)
    for bolum, desen in (("train", "train-*.parquet"), ("val", "validation-*.parquet")):
        g_dizin = a.cikti / "foodseg" / bolum / "goruntuler"
        m_dizin = a.cikti / "foodseg" / bolum / "maskeler"
        g_dizin.mkdir(parents=True, exist_ok=True)
        m_dizin.mkdir(parents=True, exist_ok=True)
        toplam = parca = 0
        for dosya in sorted(a.parquet.glob(desen)):
            tablo = pq.ParquetFile(dosya)
            for grup in range(tablo.num_row_groups):
                for satir in tablo.read_row_group(grup).to_pylist():
                    ad = f"fs_{bolum}_{satir['id']:05d}"
                    rgb = np.array(Image.open(io.BytesIO(satir["image"]["bytes"])).convert("RGB"))
                    etiket = np.array(Image.open(io.BytesIO(satir["label"]["bytes"])))
                    if etiket.ndim == 3:
                        etiket = etiket[..., 0]
                    if etiket.shape != rgb.shape[:2]:
                        etiket = cv2.resize(etiket, rgb.shape[1::-1], interpolation=cv2.INTER_NEAREST)
                    if bolum == "train":
                        parca += parcalari_cikar(rgb, etiket, parca_dizini, ad)
                    k_rgb = kucult(rgb, EN_UZUN, cv2.INTER_AREA)
                    k_m = cv2.resize((etiket > 0).astype(np.uint8), k_rgb.shape[1::-1],
                                     interpolation=cv2.INTER_NEAREST)
                    cv2.imwrite(str(g_dizin / f"{ad}.jpg"), k_rgb[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 92])
                    cv2.imwrite(str(m_dizin / f"{ad}.png"), k_m)
                    toplam += 1
            print(f"{bolum}: {dosya.name} bitti, toplam {toplam} görüntü, {parca} parça", flush=True)


if __name__ == "__main__":
    main()
