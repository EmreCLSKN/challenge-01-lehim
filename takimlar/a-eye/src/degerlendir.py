#!/usr/bin/env python3
"""Test setinde Wasteye modelini çalıştırır, mIoU ve kalan oran MAE hesaplar, sonuc.json yazar.

    python3 src/degerlendir.py --test-seti test-seti --model-dizini model --sonuc cikti/sonuc.json

Test seti biçimi (T3 Gemstone segmentasyon biçimi): siniflar.txt, goruntuler/*.jpg, maskeler/*.png
(tek kanal, piksel = sınıf no, 255 = yok say).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cikarim import Segmentor, kalan_oran  # noqa: E402

ISINMA = 3


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--test-seti", type=Path, required=True)
    ap.add_argument("--model-dizini", type=Path, required=True)
    ap.add_argument("--sonuc", type=Path, required=True)
    ap.add_argument("--tahminler", type=Path, default=None, help="görüntü başına sonuçların yazılacağı json")
    ap.add_argument("--saglayici", choices=["tidl", "cpu"], default="tidl")
    a = ap.parse_args()

    siniflar = [s.strip() for s in (a.test_seti / "siniflar.txt").read_text(encoding="utf-8").splitlines()
                if s.strip()]
    n = len(siniflar)
    goruntuler = sorted(p for p in (a.test_seti / "goruntuler").iterdir()
                        if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    seg = Segmentor(a.model_dizini, a.saglayici)
    print(f"sağlayıcı: {seg.saglayici}, {len(goruntuler)} görüntü", flush=True)
    karisiklik = np.zeros((n, n), np.int64)
    sureler_model, sureler_toplam, kayitlar = [], [], []
    try:
        if goruntuler:  # ısınma
            t = seg.on_isle(cv2.imread(str(goruntuler[0])))
            for _ in range(ISINMA):
                seg.logit(t)
        for yol in goruntuler:
            bgr = cv2.imread(str(yol), cv2.IMREAD_COLOR)
            gt = cv2.imread(str(a.test_seti / "maskeler" / (yol.stem + ".png")), cv2.IMREAD_GRAYSCALE)
            t0 = time.perf_counter()
            tensor = seg.on_isle(bgr)
            t1 = time.perf_counter()
            lg = seg.logit(tensor)
            t2 = time.perf_counter()
            tahmin = seg.son_isle(lg, bgr.shape[:2])
            t3 = time.perf_counter()
            sureler_model.append((t2 - t1) * 1000)
            sureler_toplam.append((t3 - t0) * 1000)
            gecerli = gt != 255
            karisiklik += np.bincount(n * gt[gecerli].astype(np.int64) + tahmin[gecerli],
                                      minlength=n * n).reshape(n, n)
            o_gt, o_tah = kalan_oran(gt, gecerli), kalan_oran(tahmin, gecerli)
            kayitlar.append({"goruntu": yol.name, "kalan_oran_gercek": round(o_gt, 4),
                             "kalan_oran_tahmin": round(o_tah, 4)})
    finally:
        seg.kapat()

    kesisim = np.diag(karisiklik).astype(np.float64)
    birlesim = karisiklik.sum(0) + karisiklik.sum(1) - kesisim
    iou = np.where(birlesim > 0, kesisim / np.maximum(birlesim, 1), np.nan)
    miou = float(np.nanmean(iou))
    mae = float(np.mean([abs(k["kalan_oran_gercek"] - k["kalan_oran_tahmin"]) for k in kayitlar])) if kayitlar else 0.0
    ort_ms = float(np.mean(sureler_toplam)) if sureler_toplam else 0.0
    sonuc = {
        "metrik_adi": "mIoU",
        "metrik_degeri": round(miou, 4),
        "fps": round(1000.0 / ort_ms, 2) if ort_ms else 0.0,
        "gecikme_ort_ms": round(ort_ms, 2),
        "gecikme_p95_ms": round(float(np.percentile(sureler_toplam, 95)), 2) if sureler_toplam else 0.0,
        "ornek_sayisi": len(kayitlar),
        "ek_metrikler": {
            **{f"iou_{s}": round(float(v), 4) for s, v in zip(siniflar, iou)},
            "kalan_oran_mae": round(mae, 4),
            "piksel_dogrulugu": round(float(kesisim.sum() / max(karisiklik.sum(), 1)), 4),
            "model_gecikme_ort_ms": round(float(np.mean(sureler_model)), 2) if sureler_model else 0.0,
        },
    }
    a.sonuc.parent.mkdir(parents=True, exist_ok=True)
    a.sonuc.write_text(json.dumps(sonuc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if a.tahminler:
        a.tahminler.write_text(json.dumps(kayitlar, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(sonuc, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
