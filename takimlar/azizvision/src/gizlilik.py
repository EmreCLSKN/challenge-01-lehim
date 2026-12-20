"""Canli gorselde yuz ve plaka gizleme (mozaik / piksellestirme).

Yarisma sartnamesi md. 8: depoda, test setinde ve demo videosunda tanimlanabilir yuz ya da plaka
bulunmamali. Canli panel / kayit ciktisinda yuzler poz modelinin bas eklemlerinden (burun, gozler,
kulaklar; yoksa omuzlardan, o da yoksa kisi kutusunun ustunden), plakalar arac kutusunun alt
bolumunden kestirilen dikdortgenlerde mozaiklenir. Ek model calismaz: poz ve arac tespiti zaten
yapiliyor. Her c x c hucreden yalniz merkez pikseli kalir (geri dondurulemez); yuzlerde bu ornekler
kare mozaik (INTER_NEAREST), plakalarda yumusak bulaniklik (INTER_LINEAR) olarak buyutulur: iri bloklar
aracta cirkin duruyordu.

Kart (Cortex-A53) olcumleri, 18 kutu (16 yuz + 2 plaka), 640x360:
  kutu basina cv2 kucult + buyut + atama ......... ~3.0 ms
  tum kutular icin vektorel piksel dizini (numpy) .. ~9.4 ms uygula + ~2.8 ms kur (A53'te cok yavas)
  kutu basina TEK cv2.resize (bu modul) ........... ~1.05 ms
Bu yuzden her kutu hucre boyunun katina buyutulur; hucre merkezleri numpy diliminden (kopyasiz
gorunum) alinir ve tek ``cv2.resize(..., dst=kutu_bolgesi, INTER_NEAREST)`` ile tam c x c hucrelere
yerinde yazilir.

Bu bir ek guvenlik katmanidir, rizanin yerini tutmaz: tespit edilemeyen kisi/arac gizlenmez.
"""

from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

YUZ_GUVEN = 0.30          # bas eklemi bu guvenin ustundeyse yuz kutusu eklemlerden kurulur
YUZ_HUCRE_SAYISI = 5      # yuz kutusunun kisa kenari en fazla bu kadar hucre (kaba mozaik)
PLAKA_HUCRE_SAYISI = 20   # arac genisligi bu kadar hucre: plaka (~0.29 x genislik) ~6 hucre, harf < 1 hucre
MIN_HUCRE = 4             # piksel
# Plaka bandi: arac kutusu yuksekliginin (bas, son) orani arasi, tam genislik. On/arka gorunumde plaka
# tampon / bagaj hizasinda, capraz gorunumde kutunun bir ucunda bu bantta kalir; en alttaki teker-yol
# seridi ve ust govde/cam gizlenmez.
PLAKA_BANT = {"car": (0.60, 0.92), "bus": (0.68, 0.95), "truck": (0.62, 0.95), "motorcycle": (0.50, 0.92)}

MozaikKutusu = Tuple[int, int, int, int, int, bool]  # (x1, y1, x2, y2, c, yumusak); boyutlar c'nin kati


def yuz_kutusu(kutu, eklem, guven, esik: float = YUZ_GUVEN) -> Tuple[float, float, float, float]:
    """Tek kisi: kisi kutusu (x1, y1, x2, y2), (17, 2) eklem, (17,) guven -> yuz/bas kutusu.

    Yalniz YUZ gizlenir (sac, boyun, omuz degil): pay r = govde boyunun 0.22'si (en az kutu boyunun
    0.05'i, en fazla 0.12'si, en az 4 px). Guvenli bas eklemi varsa kutu bu eklemlerin sarmalayicisi;
    yanlara ve alna r, cene icin asagiya 1.3 r. Bas eklemi yoksa omuz ortasinin 2 r ustu merkezli,
    omuzlar da guvensizse kisi kutusunun ust kismi merkezli 2.2r x 2.2r kare. (Onceki 0.32 / 0.25 pay
    bas + boyun + omuzlari da kapatiyor, kalabalikta karenin ~%9'u pikselleniyordu.)
    Az kisi icin duz Python: A53'te numpy cagri ek yuku kisi basina hesaptan pahali.
    """
    bx1, by1, bx2, by2 = (float(v) for v in kutu)
    k = eklem.tolist() if hasattr(eklem, "tolist") else eklem
    g = guven.tolist() if hasattr(guven, "tolist") else guven
    bh = max(by2 - by1, 1.0)
    ox, oy = 0.5 * (k[5][0] + k[6][0]), 0.5 * (k[5][1] + k[6][1])
    govde = math.hypot(ox - 0.5 * (k[11][0] + k[12][0]), oy - 0.5 * (k[11][1] + k[12][1]))
    r = min(max(0.22 * govde, 0.05 * bh, 4.0), max(0.12 * bh, 4.0))
    yuz = [k[i] for i in range(5) if g[i] >= esik]
    if yuz:
        xs = [p[0] for p in yuz]
        ys = [p[1] for p in yuz]
        return (min(xs) - r, min(ys) - r, max(xs) + r, max(ys) + 1.3 * r)
    if g[5] >= esik and g[6] >= esik:
        mx, my = ox, oy - 2.0 * r
    else:
        mx, my = 0.5 * (bx1 + bx2), by1 + 1.1 * r
    return (mx - 1.1 * r, my - 1.1 * r, mx + 1.1 * r, my + 1.1 * r)


def yuz_kutulari(kutular, eklemler, guven, esik: float = YUZ_GUVEN) -> np.ndarray:
    """(P, 4) kisi kutusu, (P, 17, 2) eklem, (P, 17) guven -> (P, 4) yuz/bas kutusu; bkz. ``yuz_kutusu``."""
    out = [yuz_kutusu(b, k, g, esik) for b, k, g in zip(kutular, eklemler, guven)]
    return np.asarray(out, dtype=np.float32).reshape(-1, 4)


def plakali(sinif: str) -> bool:
    return str(sinif) in PLAKA_BANT  # bisikletin plakasi yok


def plaka_kutulari(kutular, siniflar: Sequence[str]) -> np.ndarray:
    """(V, 4) arac kutusu + sinif adlari -> (V, 4) plaka bandi. Siniflar ``plakali`` olmali (cagiran suzer)."""
    out = []
    for (x1, y1, x2, y2), s in zip(kutular, siniflar):
        x1, y1, x2, y2 = float(x1), float(y1), float(x2), float(y2)
        bas, son = PLAKA_BANT.get(str(s), PLAKA_BANT["car"])
        out.append((x1, y1 + bas * (y2 - y1), x2, y1 + son * (y2 - y1)))
    return np.asarray(out, dtype=np.float32).reshape(-1, 4)


def hucre_boyu(kutular: np.ndarray, plaka) -> np.ndarray:
    """Her kutu icin mozaik hucre boyu (px): yuzde kisa kenar / YUZ_HUCRE_SAYISI, plakada genislik /
    PLAKA_HUCRE_SAYISI; en az MIN_HUCRE, ikinin kuvvetine YUKARI yuvarlanir (en fazla ~5 / ~20 hucre,
    daha kaba = daha guvenli)."""
    K = np.asarray(kutular, dtype=np.float32).reshape(-1, 4)
    if len(K) == 0:
        return np.zeros((0,), dtype=np.int32)
    bw, bh = K[:, 2] - K[:, 0], K[:, 3] - K[:, 1]
    c = np.where(np.asarray(plaka, dtype=bool), bw / PLAKA_HUCRE_SAYISI, np.minimum(bw, bh) / YUZ_HUCRE_SAYISI)
    return np.left_shift(1, np.ceil(np.log2(np.maximum(c, MIN_HUCRE))).astype(np.int32)).astype(np.int32)


def mozaik_kutulari(kutular, hucre_px, h: int, w: int, yumusak=None) -> List[MozaikKutusu]:
    """Kayan noktali kutular -> tam sayi mozaik bolgeleri (x1, y1, x2, y2, c, yumusak).

    Bolge kutuyu tam kapsar (en fazla c-1 px tasar), genisligi ve yuksekligi c'nin katidir ve kare
    icinde kalacak bicimde kaydirilir. Kare kenarina sigmayan iri hucre ikiye bolunerek kuculur.
    Kare tamamen disinda kalan ya da 2 px'ten kucuk kutu atlanir. Duz Python: kutu basina birkac tam
    sayi islemi, numpy cagrisi yok."""
    out: List[MozaikKutusu] = []
    K = np.asarray(kutular, dtype=np.float32).reshape(-1, 4).tolist()
    C = np.asarray(hucre_px).reshape(-1).tolist()
    Y = [False] * len(K) if yumusak is None else [bool(v) for v in yumusak]
    for (a, b, c_, d), c, yu in zip(K, C, Y):
        x1, y1 = max(math.floor(a), 0), max(math.floor(b), 0)
        x2, y2 = min(math.ceil(c_), w), min(math.ceil(d), h)
        bw, bh = x2 - x1, y2 - y1
        if bw < 2 or bh < 2:
            continue
        c = max(int(c), 1)
        nw, nh = -(-bw // c), -(-bh // c)
        while c > 1 and (nw * c > w or nh * c > h):  # kareden genis izgara: hucreyi kucult
            c >>= 1
            nw, nh = -(-bw // c), -(-bh // c)
        x1, y1 = min(x1, w - nw * c), min(y1, h - nh * c)
        out.append((x1, y1, x1 + nw * c, y1 + nh * c, c, yu))
    return out


_DST_YERINDE: Optional[bool] = None


def _dst_yerinde() -> bool:
    """Bu OpenCV, numpy gorunumune ``dst=`` ile yerinde yaziyor mu? (Bir kez denenir.) Yazmiyorsa
    sonuc atama ile kopyalanir (~%25 daha yavas, ayni sonuc)."""
    global _DST_YERINDE
    if _DST_YERINDE is None:
        try:
            a = np.arange(8 * 8 * 3, dtype=np.uint8).reshape(8, 8, 3)
            b = a.copy()
            b[2:6, 2:6] = cv2.resize(a[3:6:2, 3:6:2], (4, 4), interpolation=cv2.INTER_NEAREST)
            cv2.resize(a[3:6:2, 3:6:2], (4, 4), dst=a[2:6, 2:6], interpolation=cv2.INTER_NEAREST)
            _DST_YERINDE = bool(np.array_equal(a, b))
        except cv2.error:
            _DST_YERINDE = False
    return _DST_YERINDE


def mozaikle(kare: np.ndarray, bolgeler: Sequence[MozaikKutusu]) -> None:
    """``mozaik_kutulari`` bolgelerini kareye yerinde uygular.

    Hucre merkez pikselleri numpy diliminden (kopyasiz gorunum) alinir ve kutu basina tek cv2 cagrisiyla
    bolgeye yazilir (kaynak dilimi cv2 icinde kopyalanir, hedefle cakismaz). Kare mozaik: INTER_NEAREST,
    hucrenin tum pikselleri merkez pikselini alir. Yumusak: INTER_LINEAR, merkezler arasi dogrusal gecis."""
    if not bolgeler:
        return
    yerinde = kare.flags.c_contiguous and _dst_yerinde()
    for x1, y1, x2, y2, c, yu in bolgeler:
        boyut = (x2 - x1, y2 - y1)
        o = c >> 1
        kaynak = kare[y1 + o:y2:c, x1 + o:x2:c]
        yontem = cv2.INTER_LINEAR if yu else cv2.INTER_NEAREST
        if yerinde:
            cv2.resize(kaynak, boyut, dst=kare[y1:y2, x1:x2], interpolation=yontem)
        else:
            kare[y1:y2, x1:x2] = cv2.resize(kaynak, boyut, interpolation=yontem)


def gizle(kare: np.ndarray, kutular, hucre_px, yumusak=None) -> None:
    """Kutulari (kayan noktali, kare disina tasabilir) ``hucre_px`` hucre boyuyla yerinde gizler;
    ``yumusak[i]`` dogruysa i. kutu kare mozaik yerine yumusak bulaniklik (plaka)."""
    h, w = kare.shape[:2]
    mozaikle(kare, mozaik_kutulari(kutular, hucre_px, h, w, yumusak))
