#!/usr/bin/env python3
"""SAM 3.1 ham maskelerinden egit.py sinif haritasi + eski v6c setiyle birlesik v7 veri seti (2026-12-06).

python sam31_harita.py KARE_KOKU MASKE_KOKU ESKI_SET CIKTI --dog KAYIT [--onizleme 24]

Kararlar (takım 2026-12-06): O1 + eski v6c seti birlikte; pistin dis kenar bandi = duz cizgi.
Sinif haritasi (oncelik sirasiyla, sonraki ustune yazar):
  1 yol       : SAM floor ve V < YOL_V (koyu pist; floor pist disi acik zemini de kapsiyor)
                + parlak floor bileseni, cevresinin >= %60'i koyu pist ise (parlama)
  0 arka plan : varsayilan; diger parlak floor bilesenlerinde V >= ARKA_V (pist disi acik zemin)
  255 yok say : diger parlak floor bilesenlerinde YOL_V <= V < ARKA_V
  2 duz cizgi : SAM white line (dis kenar bandi dahil)
  255 yok say : SAM dashed line ve zebra crossing (pafta denetimi: ikisi de guvenilmez; pistte yaya gecidi yok)
  5 hemzemin  : model/hemzemin_ekle.py kurali (SAM merdiveni bulmuyor)
Kare elemesi: floor alani < ALAN_MIN (karanlik, monitor vb.) ve ayni kayitta bir oncekine cok benzeyen (durgun) kareler.
Eski set: dis kenar bandi orada 0 (arka) etiketli -> yeni kuralla celismesin diye o pikseller 255 (yok say) yapilir,
          baska hicbir sey degismez. Kaynak klasorlere yazilmaz.
"""
import argparse
import json
import os
import random
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.expanduser("~/Masaüstü/mebSerit/model"))
from hemzemin_ekle import hemzemin_bolgesi  # noqa: E402

YOL_V, ARKA_V = 120, 150          # floor parlaklik histogrami: Otsu 119 (2026-12-06, 300 kare)
PARLAMA_YOL_ORANI = 0.6           # parlak bilesenin cevresinin bu kadari yol ise parlama sayilir
ALAN_MIN = 0.25                  # floor kare alaninin en az bu kadari
BENZER_ESIK = 3.0                 # 64x36 gri karede ortalama mutlak fark; altindaysa durgun sayilir
BEYAZ_V, BEYAZ_S = 160, 55
RENK = {0: (0, 0, 0), 1: (110, 110, 110), 2: (255, 255, 255), 3: (0, 150, 255),
        4: (0, 212, 255), 5: (48, 59, 255), 6: (89, 199, 52), 255: (200, 0, 200)}


def birlesik(d, ad, h, w):
    p = d[ad]
    if p.shape[0] == 0:
        return np.zeros((h, w), bool)
    return np.unpackbits(p, axis=-1, count=w).astype(bool).any(axis=0)


def o1_harita(bgr, d):
    h, w = bgr.shape[:2]
    V = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)[..., 2]
    zemin = birlesik(d, "floor", h, w)
    cizgi = birlesik(d, "white_line", h, w)
    m = np.zeros((h, w), np.uint8)
    m[zemin & (V < YOL_V)] = 1
    # parlak zemin: cevresi cogunlukla koyu pist olan bilesen = pist uzerinde parlama -> yol;
    # digerleri pist disi acik zemin (V >= ARKA_V arka plan, arasi yok say)
    parlak = zemin & (V >= YOL_V) & ~cizgi
    n, bil = cv2.connectedComponents(parlak.astype(np.uint8), connectivity=8)
    for i in range(1, n):
        p = bil == i
        if p.sum() < 50:
            m[p] = 1 if (V[p] < ARKA_V).mean() > 0.5 else 0
            continue
        x, y, bw, bh = cv2.boundingRect(p.astype(np.uint8))
        x0, y0, x1, y1 = max(0, x - 6), max(0, y - 6), min(w, x + bw + 6), min(h, y + bh + 6)
        pk = p[y0:y1, x0:x1]
        # cevre halkasi; cizgi pikselleri sayilmaz (parlama cogu zaman cizgiye degiyor)
        halka = cv2.dilate(pk.astype(np.uint8), np.ones((11, 11), np.uint8)).astype(bool) & ~pk & ~cizgi[y0:y1, x0:x1]
        kenar_degiyor = x == 0 or y == 0 or x + bw == w or y + bh == h
        yol_orani = (m[y0:y1, x0:x1][halka] == 1).mean() if halka.any() else 0.0
        if yol_orani >= PARLAMA_YOL_ORANI and not (kenar_degiyor and y == 0):
            m[p] = 1
        else:
            m[p & (V >= ARKA_V)] = 0
            m[p & (V < ARKA_V)] = 255
    m[cizgi] = 2
    m[(birlesik(d, "dashed_line", h, w) | birlesik(d, "zebra_crossing", h, w)) & ~cizgi] = 255  # cizgiyle cakisan cizgi kalir
    bolge, _ = hemzemin_bolgesi(bgr, m)
    if bolge is not None:
        m[bolge] = 5
    return m, float(zemin.mean())


def eski_bant_duzelt(bgr, m):
    """Eski sette ufkun altinda arka plan (0) etiketli beyaz pikseller = dis kenar bandi -> 255."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    y = np.nonzero((m == 1) | (m == 2))[0]
    if len(y) == 0:
        return m, 0
    ufuk = int(np.percentile(y, 1))
    beyaz = (hsv[..., 2] >= BEYAZ_V) & (hsv[..., 1] < BEYAZ_S)
    sec = beyaz & (m == 0)
    sec[:ufuk] = False
    m = m.copy()
    m[sec] = 255
    return m, int(sec.sum())


def renkle(m):
    r = np.zeros(m.shape + (3,), np.uint8)
    for s, c in RENK.items():
        r[m == s] = c
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kare_kok")
    ap.add_argument("maske_kok")
    ap.add_argument("eski_set")
    ap.add_argument("cikti")
    ap.add_argument("--dog", required=True, help="dogrulamaya ayrilacak O1 kaydi (dog_o1_ onekiyle yazilir)")
    ap.add_argument("--onizleme", type=int, default=24)
    a = ap.parse_args()
    if os.path.exists(a.cikti):
        sys.exit(f"{a.cikti} zaten var; ustune yazmam")
    for k in ("goruntu", "maske"):
        os.makedirs(os.path.join(a.cikti, k))

    ozet = {"o1": {}, "eski": {}, "esikler": {"YOL_V": YOL_V, "ARKA_V": ARKA_V, "ALAN_MIN": ALAN_MIN,
                                                "BENZER_ESIK": BENZER_ESIK}}
    piksel = np.zeros(256, np.int64)
    yazilan_o1 = []
    for kayit in sorted(os.listdir(a.maske_kok)):
        dk = os.path.join(a.maske_kok, kayit)
        say = {"toplam": 0, "yol_yok": 0, "durgun": 0, "goruntu_yok": 0, "yazildi": 0, "hemzemin_kare": 0}
        onceki = None
        on = ("dog_o1_" if kayit == a.dog else "o1_") + kayit + "_"
        for f in sorted(x for x in os.listdir(dk) if x.endswith(".npz")):
            say["toplam"] += 1
            bgr = cv2.imread(os.path.join(a.kare_kok, kayit, f.replace(".npz", ".jpg")))
            if bgr is None:
                say["goruntu_yok"] += 1
                continue
            d = np.load(os.path.join(dk, f))
            if birlesik(d, "floor", *bgr.shape[:2]).mean() < ALAN_MIN:
                say["yol_yok"] += 1
                continue
            kucuk = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (64, 36), interpolation=cv2.INTER_AREA).astype(np.float32)
            if onceki is not None and np.abs(kucuk - onceki).mean() < BENZER_ESIK:
                say["durgun"] += 1
                continue
            onceki = kucuk
            m, _ = o1_harita(bgr, d)
            ad = on + f[:-4]
            cv2.imwrite(os.path.join(a.cikti, "goruntu", ad + ".png"), bgr)
            cv2.imwrite(os.path.join(a.cikti, "maske", ad + ".png"), m)
            piksel += np.bincount(m.ravel(), minlength=256)
            say["yazildi"] += 1
            say["hemzemin_kare"] += int((m == 5).any())
            yazilan_o1.append(ad)
        ozet["o1"][kayit] = say
        print(f"O1 {kayit:16s} " + " ".join(f"{k}={v}" for k, v in say.items()), flush=True)

    eski_g = os.path.join(a.eski_set, "goruntu")
    eski_m = os.path.join(a.eski_set, "maske")
    duzeltilen = 0
    for f in sorted(os.listdir(eski_m)):
        bgr = cv2.imread(os.path.join(eski_g, f))
        m = cv2.imread(os.path.join(eski_m, f), cv2.IMREAD_GRAYSCALE)
        if bgr is None or m is None:
            continue
        m2, n = eski_bant_duzelt(bgr, m)
        duzeltilen += n
        cv2.imwrite(os.path.join(a.cikti, "goruntu", f), bgr)
        cv2.imwrite(os.path.join(a.cikti, "maske", f), m2)
        piksel += np.bincount(m2.ravel(), minlength=256)
    ozet["eski"] = {"kare": len(os.listdir(eski_m)), "banttan_255_yapilan_piksel": duzeltilen}

    adlar = {0: "arka", 1: "yol", 2: "cizgi", 3: "kesikli", 4: "yaya", 5: "hemzemin", 6: "tumsek", 255: "yok_say"}
    ozet["piksel_orani"] = {adlar[s]: round(float(piksel[s] / piksel.sum()), 4) for s in adlar}
    with open(os.path.join(a.cikti, "ozet.json"), "w") as fh:
        json.dump(ozet, fh, ensure_ascii=False, indent=1)
    print("eski set:", ozet["eski"])
    print("piksel orani:", ozet["piksel_orani"])

    # onizleme: rastgele O1 kareleri (dogrulama dahil), solda goruntu sagda harita
    random.seed(0)
    sec = sorted(random.sample(yazilan_o1, min(a.onizleme, len(yazilan_o1))))
    satir = []
    for ad in sec:
        g = cv2.imread(os.path.join(a.cikti, "goruntu", ad + ".png"))
        m = cv2.imread(os.path.join(a.cikti, "maske", ad + ".png"), cv2.IMREAD_GRAYSCALE)
        r = cv2.addWeighted(g, 0.35, renkle(m), 0.65, 0)
        cv2.putText(g, ad, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        satir.append(np.hstack([g, r]))
    if satir:
        yarim = (len(satir) + 1) // 2
        sutunlar = [np.vstack(satir[:yarim]), np.vstack(satir[yarim:] + [np.zeros_like(satir[0])] * (2 * yarim - len(satir)))]
        on = np.hstack([sutunlar[0], np.zeros((sutunlar[0].shape[0], 8, 3), np.uint8), sutunlar[1]])
        on = cv2.resize(on, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        cv2.imwrite(os.path.join(a.cikti, "onizleme.jpg"), on, [cv2.IMWRITE_JPEG_QUALITY, 85])


if __name__ == "__main__":
    main()
