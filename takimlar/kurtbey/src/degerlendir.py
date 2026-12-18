#!/usr/bin/env python3
"""test-seti/ uzerinde modeli calistirip sonuc.json yazar.

Metrik: mAP@0.5 (6 sinifin ortalama hassasiyeti, IoU >= 0.5; COCO tarzi 101 noktali interpolasyon).
Ek metrikler: sinif bazinda AP, esik 0.35'te kesinlik ve duyarlilik.
Hiz: yalnizca model cikarimi (oturum.run) suresi olculur; ilk 5 kare isinma icin sayilmaz.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cikarim import Algilayici, SINIFLAR  # noqa: E402


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    k = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - k
    return k / u if u > 0 else 0.0


def ap_hesapla(tahminler, gercekler, sinif, iou_esik=0.5):
    """tahminler: [(goruntu, skor, kutu)], gercekler: {goruntu: [kutu,...]} (yalniz bu sinif)."""
    n_gercek = sum(len(v) for v in gercekler.values())
    if n_gercek == 0:
        return None
    tahminler = sorted(tahminler, key=lambda t: -t[1])
    kullanildi = {k: [False] * len(v) for k, v in gercekler.items()}
    tp = np.zeros(len(tahminler))
    fp = np.zeros(len(tahminler))
    for i, (g, _, kutu) in enumerate(tahminler):
        en_iyi, en_j = 0.0, -1
        for j, gk in enumerate(gercekler.get(g, [])):
            o = iou(kutu, gk)
            if o > en_iyi:
                en_iyi, en_j = o, j
        if en_iyi >= iou_esik and not kullanildi[g][en_j]:
            tp[i] = 1
            kullanildi[g][en_j] = True
        else:
            fp[i] = 1
    tp, fp = np.cumsum(tp), np.cumsum(fp)
    duyarlilik = tp / n_gercek
    kesinlik = tp / np.maximum(tp + fp, 1e-9)
    # COCO tarzi 101 noktali interpolasyon
    for i in range(len(kesinlik) - 2, -1, -1):
        kesinlik[i] = max(kesinlik[i], kesinlik[i + 1])
    noktalar = np.linspace(0, 1, 101)
    ap = 0.0
    for r in noktalar:
        idx = np.searchsorted(duyarlilik, r, side="left")
        ap += kesinlik[idx] if idx < len(kesinlik) else 0.0
    return ap / 101


def gercek_oku(et_yolu, W, H):
    kutular = []
    if os.path.exists(et_yolu):
        for s in open(et_yolu).read().strip().splitlines():
            c, x, y, w, h = s.split()
            x, y, w, h = float(x) * W, float(y) * H, float(w) * W, float(h) * H
            kutular.append((int(c), (x - w / 2, y - h / 2, x + w / 2, y + h / 2)))
    return kutular


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-seti", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--sonuc", required=True)
    ap.add_argument("--cpu", action="store_true", help="hizlandiriciyi kullanma (karsilastirma icin)")
    a = ap.parse_args()

    # mAP icin dusuk esikle tum tahminler toplanir
    alg = Algilayici(a.model, hizlandirici=not a.cpu, esik=0.01)
    print(f"cihaz: {alg.cihaz}, girdi: {alg.boyut}, uint8 girdi: {alg.girdi_uint8}", flush=True)

    dosyalar = sorted(glob.glob(os.path.join(a.test_seti, "goruntuler", "*.jpg")) +
                      glob.glob(os.path.join(a.test_seti, "goruntuler", "*.png")))
    tum_tahmin = {c: [] for c in range(len(SINIFLAR))}
    tum_gercek = {c: {} for c in range(len(SINIFLAR))}
    sureler = []
    tp35 = fp35 = 0
    n_gercek = 0
    tahmin_kaydi = {}
    for i, d in enumerate(dosyalar):
        ad = os.path.splitext(os.path.basename(d))[0]
        im = Image.open(d).convert("RGB")
        W, H = im.size
        tahmin, ms = alg.tahmin(im)
        if i >= 5:
            sureler.append(ms)
        gercek = gercek_oku(os.path.join(a.test_seti, "etiketler", ad + ".txt"), W, H)
        n_gercek += len(gercek)
        for c, kutu in gercek:
            tum_gercek[c].setdefault(ad, []).append(kutu)
        for c, skor, x0, y0, x1, y1 in tahmin:
            if 0 <= c < len(SINIFLAR):
                tum_tahmin[c].append((ad, skor, (x0, y0, x1, y1)))
        # esik 0.35'te kesinlik / duyarlilik (basit eslestirme)
        kullanildi = [False] * len(gercek)
        for c, skor, x0, y0, x1, y1 in sorted(tahmin, key=lambda t: -t[1]):
            if skor < 0.35:
                continue
            esles = False
            for j, (gc, gk) in enumerate(gercek):
                if not kullanildi[j] and gc == c and iou((x0, y0, x1, y1), gk) >= 0.5:
                    kullanildi[j] = esles = True
                    break
            tp35 += esles
            fp35 += not esles
        tahmin_kaydi[ad] = [[c, round(s, 4), round(x0, 1), round(y0, 1), round(x1, 1), round(y1, 1)]
                            for c, s, x0, y0, x1, y1 in tahmin if s >= 0.35]
        if (i + 1) % 50 == 0:
            print(f"{i + 1}/{len(dosyalar)}", flush=True)

    ap_sinif = {}
    for c in range(len(SINIFLAR)):
        v = ap_hesapla(tum_tahmin[c], tum_gercek[c], c)
        if v is not None:
            ap_sinif[SINIFLAR[c]] = round(float(v), 4)
    map50 = float(np.mean(list(ap_sinif.values()))) if ap_sinif else 0.0
    s = np.array(sureler) if sureler else np.array([0.0])
    sonuc = {
        "metrik_adi": "mAP@0.5",
        "metrik_degeri": round(map50, 4),
        "fps": round(1000.0 / float(s.mean()), 2) if s.mean() > 0 else 0.0,
        "gecikme_ort_ms": round(float(s.mean()), 2),
        "gecikme_p95_ms": round(float(np.percentile(s, 95)), 2),
        "ornek_sayisi": len(dosyalar),
        "ek_metrikler": {
            **{f"AP50_{k}": v for k, v in ap_sinif.items()},
            "kesinlik@0.35": round(tp35 / max(tp35 + fp35, 1), 4),
            "duyarlilik@0.35": round(tp35 / max(n_gercek, 1), 4),
        },
    }
    os.makedirs(os.path.dirname(os.path.abspath(a.sonuc)), exist_ok=True)
    with open(a.sonuc, "w") as f:
        json.dump(sonuc, f, indent=2, ensure_ascii=False)
    with open(os.path.join(os.path.dirname(os.path.abspath(a.sonuc)), "tahminler.json"), "w") as f:
        json.dump({"cihaz": alg.cihaz, "tahminler": tahmin_kaydi}, f)
    print(json.dumps(sonuc, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
