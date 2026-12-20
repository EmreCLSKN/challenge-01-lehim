#!/usr/bin/env python3
"""v8 (2026-12-09): yalniz CM3 Wide kareleri (Pi 29 Kas + O1 bugun) -> egit.py sinif haritasi.

python sam31_harita_v8.py KARE_KOKU MASKE_KOKU CIKTI --dog KAYIT [--onizleme 24]

Kurallar sam31_harita.o1_harita ile AYNI (ice aktarilir). Fark:
  - YOL_V / ARKA_V her kamera grubu (kayit adinin "pi_" / "o1_" oneki) icin zemin V histogramindan Otsu ile
    yeniden bulunur (v7'de 120/150 IMX219 icin Otsu 119'dan). ARKA_V = YOL_V + (150 - 120) (v7 ile ayni aralik).
  - Eski set eklenmez. Dogrulama kaydi "dog_" onekiyle yazilir (egit.py --dogrulama dog).
Kaynak klasorlere yazilmaz.
"""
import argparse
import json
import os
import random
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sam31_harita as H  # noqa: E402

ARALIK = H.ARKA_V - H.YOL_V   # 30


def grup(kayit):
    return kayit.split("_", 1)[0]


def otsu_esik(kare_kok, maske_kok, kayitlar, en_cok=300):
    """Gruptaki kayitlarin zemin (SAM floor) piksellerinin V degerlerinden Otsu esigi."""
    isler = [(k, f) for k in kayitlar for f in sorted(os.listdir(os.path.join(maske_kok, k))) if f.endswith(".npz")]
    random.seed(1)
    isler = random.sample(isler, min(en_cok, len(isler)))
    hist = np.zeros(256, np.int64)
    for k, f in isler:
        bgr = cv2.imread(os.path.join(kare_kok, k, f.replace(".npz", ".jpg")))
        if bgr is None:
            continue
        d = np.load(os.path.join(maske_kok, k, f))
        z = H.birlesik(d, "floor", *bgr.shape[:2])
        if z.mean() < H.ALAN_MIN:
            continue
        v = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)[..., 2][z]
        hist += np.bincount(v, minlength=256)
    # Otsu (histogramdan)
    p = hist / max(1, hist.sum())
    om, mu = np.cumsum(p), np.cumsum(p * np.arange(256))
    with np.errstate(divide="ignore", invalid="ignore"):
        s2 = (mu[-1] * om - mu) ** 2 / (om * (1 - om))
    return int(np.nanargmax(s2)), len(isler)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kare_kok")
    ap.add_argument("maske_kok")
    ap.add_argument("cikti")
    ap.add_argument("--dog", required=True)
    ap.add_argument("--onizleme", type=int, default=24)
    a = ap.parse_args()
    if os.path.exists(a.cikti):
        sys.exit(f"{a.cikti} zaten var; ustune yazmam")
    for k in ("goruntu", "maske"):
        os.makedirs(os.path.join(a.cikti, k))
    kayitlar = sorted(k for k in os.listdir(a.maske_kok) if os.path.isdir(os.path.join(a.maske_kok, k)))
    esikler = {}
    for g in sorted({grup(k) for k in kayitlar}):
        e, n = otsu_esik(a.kare_kok, a.maske_kok, [k for k in kayitlar if grup(k) == g])
        esikler[g] = {"YOL_V": e, "ARKA_V": e + ARALIK, "ornek_kare": n}
        print(f"grup {g}: Otsu {e} -> YOL_V {e}, ARKA_V {e + ARALIK} ({n} kare)", flush=True)

    ozet = {"kayit": {}, "esikler": esikler, "ALAN_MIN": H.ALAN_MIN, "BENZER_ESIK": H.BENZER_ESIK, "dog": a.dog}
    piksel = np.zeros(256, np.int64)
    yazilan = []
    for kayit in kayitlar:
        H.YOL_V, H.ARKA_V = esikler[grup(kayit)]["YOL_V"], esikler[grup(kayit)]["ARKA_V"]
        dk = os.path.join(a.maske_kok, kayit)
        say = {"toplam": 0, "yol_yok": 0, "durgun": 0, "goruntu_yok": 0, "yazildi": 0, "hemzemin_kare": 0}
        onceki = None
        on = ("dog_" if kayit == a.dog else "egt_") + kayit + "_"
        for f in sorted(x for x in os.listdir(dk) if x.endswith(".npz")):
            say["toplam"] += 1
            bgr = cv2.imread(os.path.join(a.kare_kok, kayit, f.replace(".npz", ".jpg")))
            if bgr is None:
                say["goruntu_yok"] += 1
                continue
            d = np.load(os.path.join(dk, f))
            if H.birlesik(d, "floor", *bgr.shape[:2]).mean() < H.ALAN_MIN:
                say["yol_yok"] += 1
                continue
            kucuk = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (64, 36), interpolation=cv2.INTER_AREA).astype(np.float32)
            if onceki is not None and np.abs(kucuk - onceki).mean() < H.BENZER_ESIK:
                say["durgun"] += 1
                continue
            onceki = kucuk
            m, _ = H.o1_harita(bgr, d)
            ad = on + f[:-4]
            cv2.imwrite(os.path.join(a.cikti, "goruntu", ad + ".png"), bgr)
            cv2.imwrite(os.path.join(a.cikti, "maske", ad + ".png"), m)
            piksel += np.bincount(m.ravel(), minlength=256)
            say["yazildi"] += 1
            say["hemzemin_kare"] += int((m == 5).any())
            yazilan.append(ad)
        ozet["kayit"][kayit] = say
        print(f"{kayit:22s} " + " ".join(f"{k}={v}" for k, v in say.items()), flush=True)

    adlar = {0: "arka", 1: "yol", 2: "cizgi", 3: "kesikli", 4: "yaya", 5: "hemzemin", 6: "tumsek", 255: "yok_say"}
    ozet["piksel_orani"] = {adlar[s]: round(float(piksel[s] / max(1, piksel.sum())), 4) for s in adlar}
    with open(os.path.join(a.cikti, "ozet.json"), "w") as fh:
        json.dump(ozet, fh, ensure_ascii=False, indent=1)
    print("piksel orani:", ozet["piksel_orani"])

    random.seed(0)
    sec = sorted(random.sample(yazilan, min(a.onizleme, len(yazilan))))
    satir = []
    for ad in sec:
        g = cv2.imread(os.path.join(a.cikti, "goruntu", ad + ".png"))
        m = cv2.imread(os.path.join(a.cikti, "maske", ad + ".png"), cv2.IMREAD_GRAYSCALE)
        r = cv2.addWeighted(g, 0.35, H.renkle(m), 0.65, 0)
        cv2.putText(g, ad, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        satir.append(np.hstack([g, r]))
    if satir:
        yarim = (len(satir) + 1) // 2
        sut = [np.vstack(satir[:yarim]), np.vstack(satir[yarim:] + [np.zeros_like(satir[0])] * (2 * yarim - len(satir)))]
        on = np.hstack([sut[0], np.zeros((sut[0].shape[0], 8, 3), np.uint8), sut[1]])
        cv2.imwrite(os.path.join(a.cikti, "onizleme.jpg"), cv2.resize(on, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA),
                    [cv2.IMWRITE_JPEG_QUALITY, 85])


if __name__ == "__main__":
    main()
