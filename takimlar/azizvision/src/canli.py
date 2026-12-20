"""AzizVision canli kamera / video / test-seti uygulamasi: yesil hayalet iskelet + TTC HUD + web panel.

Kullanim:
    python3 src/canli.py --kaynak 0 --model-dir model --web-port 8080
    python3 src/canli.py --kaynak sokak.mp4 --model-dir model --cikti demo_out.mp4 --headless
    python3 src/canli.py --test-seti test-seti --model-dir model --web-port 8080 --dongu
"""

from __future__ import annotations

import argparse
import json
import math
import signal
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import cv2
import numpy as np

import gizlilik
from arac_motoru import AracMotoru
from guvenlik import GuvenlikMotoru
from kamera_hareketi import KameraHareketi
from ongoru import COCO_KEMIKLER, PozOngorucu, makul_gelecek, makul_gelecek_toplu
from poz_motoru import PozMotoru
from takipci import CokluTakipci, gecmis_yeniden_toplu
from web_panel import WebPanelSunucu


def iskelet_ciz(
    kare: np.ndarray,
    eklemler: np.ndarray,
    renk: Tuple[int, int, int],
    kalinlik: int = 2,
    yari_saydam: float = 1.0,
) -> np.ndarray:
    katman = kare.copy() if yari_saydam < 1.0 else kare
    pts = np.asarray(eklemler, dtype=np.float32)
    for a, b in COCO_KEMIKLER:
        pa = (int(round(pts[a, 0])), int(round(pts[a, 1])))
        pb = (int(round(pts[b, 0])), int(round(pts[b, 1])))
        cv2.line(katman, pa, pb, renk, kalinlik, cv2.LINE_AA)
    for x, y in pts:
        cv2.circle(katman, (int(round(x)), int(round(y))), kalinlik + 1, renk, -1, cv2.LINE_AA)
    if yari_saydam < 1.0:
        cv2.addWeighted(katman, yari_saydam, kare, 1.0 - yari_saydam, 0.0, kare)
    return kare



_GOVDE_UZUVLARI = (
    (5, 7, 0.17),   # sol ust kol
    (7, 9, 0.13),   # sol on kol
    (6, 8, 0.17),   # sag ust kol
    (8, 10, 0.13),  # sag on kol
    (11, 13, 0.22), # sol uyluk
    (13, 15, 0.16), # sol alt bacak
    (12, 14, 0.22), # sag uyluk
    (14, 16, 0.16), # sag alt bacak
)


def _anatomik_maske_roi(
    eklemler: np.ndarray,
    roi_x1: int,
    roi_y1: int,
    roi_w: int,
    roi_h: int,
) -> np.ndarray:
    """17 eklemden yumusak kenarli insansi vucut siluet maskesi (0..1 float32) uretir."""
    return _anatomik_maske_u8(eklemler, roi_x1, roi_y1, roi_w, roi_h).astype(np.float32) / 255.0


def _govde_boyu(p: np.ndarray) -> float:
    return float(np.linalg.norm(0.5 * (p[5] + p[6]) - 0.5 * (p[11] + p[12])))


def _anatomik_maske_u8(
    eklemler: np.ndarray,
    roi_x1: int,
    roi_y1: int,
    roi_w: int,
    roi_h: int,
    yumusat: bool = True,
    deger: int = 255,
) -> np.ndarray:
    """``_anatomik_maske_roi`` ile ayni siluet, yumusak kenarli uint8 (0..255) olarak.

    Kenar yumusatma sondaki Gauss bulanikligiyla yapildigindan sekiller LINE_8 ile cizilir ve
    tum koordinatlar tek vektor islemiyle yuvarlanir (Cortex-A53'te Python ek yukunu azaltir).
    """
    maske = np.zeros((roi_h, roi_w), dtype=np.uint8)
    pts = np.asarray(eklemler, dtype=np.float32) - np.array([roi_x1, roi_y1], dtype=np.float32)

    omuz_ort = 0.5 * (pts[5] + pts[6])
    kalca_ort = 0.5 * (pts[11] + pts[12])
    olcek = max(float(np.hypot(*(omuz_ort - kalca_ort))), 10.0)
    if float(np.hypot(*(pts[0] - omuz_ort))) < 1.2 * olcek:
        bas_merkez = pts[0]
    else:
        bas_merkez = omuz_ort + np.array([0.0, -0.36 * olcek], dtype=np.float32)
    P = np.rint(np.vstack([pts, omuz_ort[None], bas_merkez[None]])).astype(np.int32).tolist()
    OMUZ, BAS = 17, 18
    L8 = cv2.LINE_8

    # Bas ve boyun
    cv2.circle(maske, tuple(P[BAS]), max(3, int(0.25 * olcek + 0.5)), deger, -1, L8)
    cv2.line(maske, tuple(P[OMUZ]), tuple(P[BAS]), deger, max(2, int(0.18 * olcek + 0.5)), L8)

    # Govde poligonu (omuzlar + kalcalar)
    govde = np.array([P[5], P[6], P[12], P[11]], dtype=np.int32)
    cv2.fillConvexPoly(maske, govde, deger, L8)
    cv2.polylines(maske, [govde], True, deger, max(2, int(0.16 * olcek + 0.5)), L8)

    # Kollar ve bacaklar (anatomik kalinlikta yuvarlak kapsuller)
    for a, b, oran in _GOVDE_UZUVLARI:
        cv2.line(maske, tuple(P[a]), tuple(P[b]), deger, max(2, int(oran * olcek + 0.5)), L8)

    # Ayaklar
    ayak_r = max(2, int(0.10 * olcek + 0.5))
    cv2.circle(maske, tuple(P[15]), ayak_r, deger, -1, L8)
    cv2.circle(maske, tuple(P[16]), ayak_r, deger, -1, L8)

    # Yumusak kenar (halusinasyon gecisi)
    return cv2.GaussianBlur(maske, (5, 5), 0) if yumusat else maske


_TON_ONBELLEK: Dict[Tuple[int, int, Tuple[int, int, int]], np.ndarray] = {}


def _ton_tuvali(h: int, w: int, ton_bgr: Tuple[int, int, int]) -> np.ndarray:
    """Tam kare boyutunda sabit renkli tuval (her hayalette yeniden ayirmamak icin onbellekli)."""
    anahtar = (h, w, tuple(int(c) for c in ton_bgr))
    tuval = _TON_ONBELLEK.get(anahtar)
    if tuval is None:
        if len(_TON_ONBELLEK) > 8:
            _TON_ONBELLEK.clear()
        tuval = np.empty((h, w, 3), dtype=np.uint8)
        tuval[:] = anahtar[2]
        _TON_ONBELLEK[anahtar] = tuval
    return tuval


def _hayalet_kisi_ciz(
    kare: np.ndarray,
    ham_kare: np.ndarray,
    mevcut_poz: np.ndarray,
    gelecek_poz: np.ndarray,
    alpha: float = 0.50,
    ton_bgr: Tuple[int, int, int] = (90, 245, 120),
) -> None:
    """Kisinin kendi goruntusunu gelecek pozuna yari seffaf hayalet/halusinasyon olarak yansitir."""
    h, w = kare.shape[:2]
    m_pts = np.asarray(mevcut_poz, dtype=np.float32)
    g_pts = np.asarray(gelecek_poz, dtype=np.float32)

    omuz_m = 0.5 * (m_pts[5] + m_pts[6])
    kalca_m = 0.5 * (m_pts[11] + m_pts[12])
    olcek = max(float(np.hypot(*(omuz_m - kalca_m))), 10.0)
    pad = int(round(0.55 * olcek)) + 8

    # Hedef (gelecek) ROI
    (mn_x, mn_y), (mx_x, mx_y) = g_pts.min(axis=0).tolist(), g_pts.max(axis=0).tolist()
    gx1 = max(0, math.floor(mn_x) - pad)
    gy1 = max(0, math.floor(mn_y) - pad)
    gx2 = min(w, math.ceil(mx_x) + pad)
    gy2 = min(h, math.ceil(mx_y) + pad)
    rw, rh = gx2 - gx1, gy2 - gy1
    if rw < 6 or rh < 6:
        return

    # Saf, titresimsiz oteleme (omuz noktasi titremesinden kaynakli kesme/egilme yok).
    # Tamsayi piksel kaydirma: yama dogrudan ham kareden dilimlenir (warpAffine'e gore ~10x hizli).
    kalca_g = 0.5 * (g_pts[11] + g_pts[12])
    sx = int(round(float(kalca_g[0] - kalca_m[0])))
    sy = int(round(float(kalca_g[1] - kalca_m[1])))
    kx1, ky1, kx2, ky2 = gx1 - sx, gy1 - sy, gx2 - sx, gy2 - sy
    if kx1 >= 0 and ky1 >= 0 and kx2 <= w and ky2 <= h:
        kisi_yamasi = ham_kare[ky1:ky2, kx1:kx2]
    else:  # kenara tasan nadir durum: kenar cogaltmali oteleme
        M = np.array([[1.0, 0.0, float(sx - gx1)], [0.0, 1.0, float(sy - gy1)]], dtype=np.float32)
        kisi_yamasi = cv2.warpAffine(ham_kare, M, (rw, rh), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE)

    # Gelecek pozu icin anatomik vucut maskesi (uint8)
    m_u8 = _anatomik_maske_u8(g_pts, gx1, gy1, rw, rh)
    if int(m_u8.max()) < 13:  # ~0.05
        return

    # Hologram / halusinasyon gorunumu: kisinin gercek pikseli + hafif yesil parilti + dis hale
    ton_img = _ton_tuvali(h, w, ton_bgr)[:rh, :rw]
    hayalet = cv2.addWeighted(kisi_yamasi, 0.62, ton_img, 0.38, 0.0)

    # Parlak yesil dis siluet cizgisi (rim glow)
    kenar = cv2.subtract(cv2.dilate(m_u8, np.ones((3, 3), np.uint8), iterations=1), m_u8)

    hedef = kare[gy1:gy2, gx1:gx2]
    w_ic = m_u8.astype(np.float32) * (alpha / 255.0)
    karisim = cv2.blendLinear(hayalet, hedef, w_ic, 1.0 - w_ic)
    w_kenar = kenar.astype(np.float32) * (min(alpha * 1.35, 0.85) / 255.0)
    kare[gy1:gy2, gx1:gx2] = cv2.blendLinear(ton_img, karisim, w_kenar, 1.0 - w_kenar)


# Kalabalikta tam hayalet siluet cizilecek en fazla kisi (en buyuk/kameraya en yakin olanlar).
# Ongoru ve TTC herkes icin calisir; digerlerine yalniz +1.0 s ayak yorunge cizgisi cizilir. 0 = sinirsiz.
HAYALET_MAX = 0
# Kalabalikta (ML_KALABALIK'tan fazla yaya) DCT-MLP her yaya icin ML_ARALIK karede bir calisir.
ML_ARALIK = 2
# Soluk +0.5 s hayalet katmani en fazla bu kadar siluette cizilir; daha kalabalikta yalniz +1.0 s hayalet
# cizilir (kartta 12 yayada siluet basina iki katman kurmak ~20 ms/tam kare tutuyordu).
SOLUK_HAYALET_MAX = 3
ML_KALABALIK = 4
# Canli hatta her yayanin tam ongorusu (Kalman + DCT-MLP + kemik) ONGORU_ARALIK karede bir hesaplanir;
# aradaki karelerde son ongoru bir kare kaydirilarak kullanilir. Yayalar kare numarasina gore kaydirildigi
# icin yuk karelere esit dagilir. 1 = her karede (degerlendir.py bu yolu hic kullanmaz).
ONGORU_ARALIK = 2
# Bir tam karede tam ongorusu yeniden hesaplanacak en fazla yaya (0 = sinirsiz); bkz. --ongoru-butce.
ONGORU_BUTCE = 3
# Ongoru modelinin (DCT-MLP + kok ongoru agi) egitildigi ve resmi olarak olculdugu hiz. Canli hatta gecmis,
# tespit hizi ne olursa olsun (10 Hz seyrek tespit, 30 Hz kamera) zaman damgalarindan bu hiza yeniden
# orneklenir. Gercek JAAD dizilerinde taklitle olculdu: 10 Hz gecmisi dogrudan vermek @1.0s 0.649,
# 20 Hz'e yeniden orneklemek 0.590 (her karede tespit referansi 0.555).
TAHMIN_FPS = 20.0
# Takipci tamponu: 30 Hz'de de >= 1 s gecmis tutsun (yeniden ornekleme (T-1)/20 = 0.95 s ister)
IZ_PENCERE = 32
# TTC'nin bakdigi gelecek adimlari (20 Hz; 0.25..2.0 s). Gorsel emniyet (makul_gelecek) yalniz bu adimlarda ve
# hayaletin +0.5/+1.0 s adimlarinda hesaplanir: canli hat gelecek dizisinin baska adimini okumaz.
TTC_ADIMLARI = (4, 9, 14, 19, 29, 39)
# Hayalet ancak bu kadar tespitlik gecmisi olan izde cizilir (yeni izin hizi gurultulu, hayalet "ucuyordu").
HAYALET_MIN_GECMIS = 8
# HUD/telemetride gosterilecek saglayici: tespit modelleri (poz + arac) neyde calisiyorsa o. Canli hatta ongoru
# CPU'ya alinabildigi icin (--ongoru-cpu) ongorucunun saglayicisi tespitin C7x'te oldugunu gizliyordu.
# Canli ciktida (panel, kayit, pencere) yuz ve plaka piksellestirme (sartname md. 8); bkz. gizlilik.py, --gizlilik.
GIZLILIK = True
TESPIT_SAGLAYICI: Optional[str] = None   # or. "TIDLExecutionProvider" (telemetri, panel C7x gostergesi)
HUD_SAGLAYICI: Optional[str] = None      # or. "TIDL C7x x2" (HUD metni)


def _saglayici(ongorucu: PozOngorucu, hud: bool = False) -> str:
    if hud and HUD_SAGLAYICI:
        return HUD_SAGLAYICI
    return TESPIT_SAGLAYICI or ongorucu.aktif_saglayici


def _kaydir(g: np.ndarray, k: int) -> np.ndarray:
    """(N, ...) gelecek dizisini k kare ileri kaydirir; sona son kare tekrarlanir."""
    if k <= 0:
        return g
    k = min(k, len(g) - 1)
    return np.concatenate([g[k:], np.repeat(g[-1:], k, axis=0)], axis=0)


class HayaletKatmani:
    """Bir karedeki tum hayaletleri tek katmanda toplayip tek seferde karistirir.

    ``_hayalet_kisi_ciz`` ile ayni gorunum: kisinin kendi pikselleri gelecek pozuna otelenir,
    anatomik siluet maskesiyle yari seffaf yesil hologram + dis hale olarak cizilir. Fark:
    Gauss yumusatma ve iki karistirma kisi basina degil, tum hayaletleri kapsayan bolgede bir
    kez yapilir; kisi basina yalniz siluet cizimi ve yama kopyasi kalir (A53'te ~5x hizli).
    Once dusuk alfali (+0.5 s), sonra yuksek alfali (+1.0 s) hayaletler eklenmelidir.
    """

    def __init__(self, ham_kare: np.ndarray, ton_bgr: Tuple[int, int, int] = (90, 245, 120)) -> None:
        self.ham = ham_kare
        self.h, self.w = ham_kare.shape[:2]
        self.ton_bgr = ton_bgr
        self.M: Optional[np.ndarray] = None  # (H, W) uint8 alfa*255
        self.G: Optional[np.ndarray] = None  # (H, W, 3) otelenmis kisi pikselleri
        self.kutu = [self.w, self.h, 0, 0]
        self.kutular: List[Tuple[int, int, int, int]] = []  # her hayaletin bolgesi (uygula'da kumelenir)
        self.sayi = 0

    def ekle(self, mevcut_poz: np.ndarray, gelecek_poz: np.ndarray, alpha: float) -> None:
        if alpha <= 0.0:
            return
        h, w = self.h, self.w
        m_pts = np.asarray(mevcut_poz, dtype=np.float32)
        g_pts = np.asarray(gelecek_poz, dtype=np.float32)
        omuz_m = 0.5 * (m_pts[5] + m_pts[6])
        kalca_m = 0.5 * (m_pts[11] + m_pts[12])
        olcek = max(float(np.hypot(*(omuz_m - kalca_m))), 10.0)
        pad = int(round(0.55 * olcek)) + 8
        (mn_x, mn_y), (mx_x, mx_y) = g_pts.min(axis=0).tolist(), g_pts.max(axis=0).tolist()
        gx1 = max(0, math.floor(mn_x) - pad)
        gy1 = max(0, math.floor(mn_y) - pad)
        gx2 = min(w, math.ceil(mx_x) + pad)
        gy2 = min(h, math.ceil(mx_y) + pad)
        rw, rh = gx2 - gx1, gy2 - gy1
        if rw < 6 or rh < 6:
            return

        kalca_g = 0.5 * (g_pts[11] + g_pts[12])
        sx = int(round(float(kalca_g[0] - kalca_m[0])))
        sy = int(round(float(kalca_g[1] - kalca_m[1])))
        kx1, ky1, kx2, ky2 = gx1 - sx, gy1 - sy, gx2 - sx, gy2 - sy
        if kx1 >= 0 and ky1 >= 0 and kx2 <= w and ky2 <= h:
            yama = self.ham[ky1:ky2, kx1:kx2]
        else:
            Mt = np.array([[1.0, 0.0, float(sx - gx1)], [0.0, 1.0, float(sy - gy1)]], dtype=np.float32)
            yama = cv2.warpAffine(self.ham, Mt, (rw, rh), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE)

        deger = int(round(min(alpha, 1.0) * 255.0))
        sil = _anatomik_maske_u8(g_pts, gx1, gy1, rw, rh, yumusat=False, deger=deger)
        if self.M is None:
            self.M = np.zeros((h, w), dtype=np.uint8)
            self.G = np.zeros((h, w, 3), dtype=np.uint8)
        M_roi = self.M[gy1:gy2, gx1:gx2]
        np.maximum(M_roi, sil, out=M_roi)
        # Yama dikdortgen olarak kopyalanir: siluetin yumusak kenari da gercek kisi/arka plan
        # pikseli gorur (ayri kenar doldurma gerekmez). Ortusen kisilerde sonraki ustte kalir.
        self.G[gy1:gy2, gx1:gx2] = yama
        # Gauss yumusatmanin tasacagi kenar payi
        k = self.kutu
        k[0], k[1] = min(k[0], gx1), min(k[1], gy1)
        k[2], k[3] = max(k[2], gx2), max(k[3], gy2)
        self.kutular.append((gx1, gy1, gx2, gy2))
        self.sayi += 1

    def _kumeler(self) -> List[Tuple[int, int, int, int]]:
        """Hayalet bolgelerini 4 px payla genisletip ortusenleri birlestirir. Kalabalikta tek bir birlesim
        dikdortgeni neredeyse tum kareyi kapliyordu (kartta ~15 ms/kare); kume bolgeleri yalniz hayalet
        alanini isler. M bolge disinda sifir ve pay (4) bulaniklastirma (2) + genisletme (1) yaricapindan
        buyuk oldugu icin sonuc tek birlesim bolgesiyle ayni."""
        r = [[max(0, a - 4), max(0, b - 4), min(self.w, c + 4), min(self.h, d + 4)] for a, b, c, d in self.kutular]
        birlesti = True
        while birlesti and len(r) > 1:
            birlesti = False
            yeni: List[List[int]] = []
            for q in r:
                for p in yeni:
                    if q[0] < p[2] and p[0] < q[2] and q[1] < p[3] and p[1] < q[3]:
                        p[0], p[1], p[2], p[3] = min(p[0], q[0]), min(p[1], q[1]), max(p[2], q[2]), max(p[3], q[3])
                        birlesti = True
                        break
                else:
                    yeni.append(q)
            r = yeni
        return [tuple(q) for q in r]

    def uygula(self, kare: np.ndarray) -> None:
        if self.M is None or self.sayi == 0:
            return
        self.sonuclar: List[Tuple[int, int, int, int, np.ndarray, np.ndarray]] = []
        for x1, y1, x2, y2 in self._kumeler():
            if x2 - x1 >= 2 and y2 - y1 >= 2:
                self._bolge_uygula(kare, x1, y1, x2, y2)

    def yapistir(self, kare: np.ndarray) -> bool:
        """Ara kare icin: son ``uygula`` sonucunun hayalet (ve hale) piksellerini yeni kareye kopyalar.

        Harmanlamayi yeniden yapmak kalabalikta ~17 ms/kare tutuyordu; maskeli kopya ~1-2 ms. Hayaletin
        altinda kalan arka plan, tam kareden en fazla tespit_aralik-1 kare (3'te 66 ms) eski olur.
        ``uygula`` hic calismadiysa False doner (cagiran harmanlamayi kendisi yapar)."""
        sonuclar = getattr(self, "sonuclar", None)
        if sonuclar is None:
            return False
        for x1, y1, x2, y2, sonuc, maske in sonuclar:
            # cv2.copyTo ROI gorunumune yerinde yazar; np.copyto(where=) kartta ~9 ms/kare tutuyordu
            cv2.copyTo(sonuc, maske, kare[y1:y2, x1:x2])
        return True

    def _bolge_uygula(self, kare: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> None:
        m = cv2.GaussianBlur(self.M[y1:y2, x1:x2], (5, 5), 0)
        G = self.G[y1:y2, x1:x2]
        ton = _ton_tuvali(self.h, self.w, self.ton_bgr)[: y2 - y1, : x2 - x1]
        hayalet = cv2.addWeighted(G, 0.62, ton, 0.38, 0.0)
        hedef = kare[y1:y2, x1:x2]
        # Agirliklar yerinde (in-place) hesaplanir: ayni deger, daha az ara dizi (A53'te belirgin)
        w_ic = m.astype(np.float32)
        w_ic *= (1.0 / 255.0)
        ters = np.subtract(1.0, w_ic, dtype=np.float32)
        karisim = cv2.blendLinear(hayalet, hedef, w_ic, ters)
        # Dis hale: kenar yogunlugu alfa ile olceklidir; eski ``min(alpha * 1.35, 0.85)`` agirligi
        kenar = cv2.subtract(cv2.dilate(m, np.ones((3, 3), np.uint8), iterations=1), m)
        w_kenar = kenar.astype(np.float32)
        w_kenar *= (1.35 / 255.0)
        np.minimum(w_kenar, 0.85, out=w_kenar)
        np.subtract(1.0, w_kenar, out=ters)
        sonuc = cv2.blendLinear(ton, karisim, w_kenar, ters)
        kare[y1:y2, x1:x2] = sonuc
        # Ara kareler icin: degisen pikseller (hayalet ici veya hale) ve sonuclari. cv2.copyTo sifirdan
        # farkli her degeri maske sayar: (m > 0) | (kenar > 0) ile ayni secim, tek cagri.
        maske = cv2.bitwise_or(m, kenar)
        self.sonuclar.append((x1, y1, x2, y2, sonuc, maske))


def _kutu_eklemlerden(eklemler: np.ndarray) -> np.ndarray:
    xs = eklemler[:, 0]
    ys = eklemler[:, 1]
    return np.array([xs.min(), ys.min(), xs.max(), ys.max()], dtype=np.float32)


def _test_seti_akisi(
    test_seti: Path,
    dongu: bool = False,
) -> Iterator[Tuple[np.ndarray, List[Tuple[np.ndarray, np.ndarray, np.ndarray]], List[Tuple[np.ndarray, str]], str, bool]]:
    """test-seti/diziler/dizi_* karelerini ve etiketlerini sirali olarak uretir."""
    dizi_klasorleri = sorted((test_seti / "diziler").glob("dizi_*"))
    if not dizi_klasorleri:
        raise FileNotFoundError(f"{test_seti}/diziler altinda dizi_* klasoru bulunamadi")

    while True:
        for d_dir in dizi_klasorleri:
            veri = json.loads((d_dir / "etiketler.json").read_text(encoding="utf-8"))
            senaryo = str(veri.get("senaryo", d_dir.name))
            for idx, k in enumerate(veri.get("kareler", [])):
                img_path = d_dir / str(k["dosya"])
                kare = cv2.imread(str(img_path))
                if kare is None:
                    continue
                poz_list = []
                for y in k.get("yayalar", []):
                    ek = np.asarray(y["eklemler"], dtype=np.float32)
                    guven = np.ones((ek.shape[0],), dtype=np.float32)
                    poz_list.append((_kutu_eklemlerden(ek), ek, guven))
                arac_list = []
                for a in k.get("araclar", []):
                    arac_list.append((np.asarray(a["bbox"], dtype=np.float32), str(a.get("sinif", "car"))))
                yield kare, poz_list, arac_list, f"{d_dir.name} ({senaryo})", idx == 0
        if not dongu:
            break


def _hud_ve_panel_isle(
    kare: np.ndarray,
    kare_no: int,
    t_sn: float,
    poz_list: List[Tuple[np.ndarray, np.ndarray, np.ndarray]],
    arac_list: List[Tuple[np.ndarray, str]],
    takipci: CokluTakipci,
    ongorucu: PozOngorucu,
    guvenlik: GuvenlikMotoru,
    fps: float,
    kaynak_etiketi: str,
    t0: float,
    kamera: Optional[KameraHareketi] = None,
    arac_aralik: int = 1,
    kare_adim: int = 1,
    cikis_fps: Optional[float] = None,
    ertelenen: Optional[List] = None,
) -> Tuple[np.ndarray, Dict[str, object]]:
    """arac_list None ise bu karede arac tespiti calistirilmamistir (``arac_aralik`` > 1).

    ``kare_adim``: tespit kac video karesinde bir calisiyor (``--tespit-aralik``). ``fps`` tespit/ongoru
    ornekleme hizidir (video fps / kare_adim); izlerin gecmisi bu hizda orneklendigi icin ongoru bu hizla
    cagrilir. Kayip kare kaydirmalari ise video karesi suresiyle (1 / (fps * kare_adim)) yapilir.
    Sonunda ara karelerde kullanilacak cizim onbellegi takipci uzerine yazilir.

    ``ertelenen`` bir liste verilirse GIL'i birakan OpenCV cizimleri (hayalet harmanlama, arac kutulari,
    HUD seridi) burada yapilmaz; sirayla ``f(gosterim_fps)`` cagrilacak islevler olarak listeye eklenir ve
    yayin is parcaciginda calistirilir (cizim sirasi ve sonuc ayni). None ise hemen cizilir.
    """
    isle = ertelenen.append if ertelenen is not None else (lambda f: f(None))
    # Kamera titremesi telafisi: arka plan optik akisindan onceki->simdiki donusum; yalniz
    # titreme algilandiginda (uyarlamali esik) izler simdiki kare koordinatlarina tasinir.
    titreme_px = 0.0
    if kamera is not None:
        kutular = [p[0] for p in poz_list] + [a[0] for a in (arac_list or [])]
        M = kamera.guncelle(kare, kutular)
        titreme_px = kamera.titreme_rms_px
        if kamera.titreme_var:
            takipci.kamera_hareketi_uygula(M)
    y_izler, a_izler = takipci.guncelle(t_sn, kare_no, poz_list, arac_list)
    kare_adim = max(1, int(kare_adim))
    dt_kare = 1.0 / max(fps, 1.0)        # tespit adimi suresi (tespit hizi)
    dt_vid = dt_kare / float(kare_adim)  # video karesi suresi

    # Aktif araclarin simdiki kutusu (arac tespiti atlanan karede Singer Kalman ile simdiki zamana
    # ilerletilir); cizim, TTC ve plaka gizleme bunu kullanir.
    arac_aktif = []
    for aid, aiz in a_izler.items():
        a_kayip = kare_no - aiz.son_gorulme
        if a_kayip > arac_aralik - 1:
            continue
        a_off = a_kayip * dt_vid
        arac_aktif.append((aid, aiz, a_off, aiz.gelecek_kutu(a_off)[0] if a_kayip > 0 else aiz.son_bbox))
    # Yuz/plaka gizleme hayalet katmanindan ONCE: hayalet kisinin kendi pikselinden kurulur
    gizli = (_gizle_tam(kare, kare_no, poz_list, y_izler, a_izler, arac_aktif, kare_adim, arac_aralik, dt_vid)
             if GIZLILIK else None)

    ham_kare = kare.copy()
    katman = HayaletKatmani(ham_kare)
    hayalet_isleri: List[Tuple[np.ndarray, np.ndarray, np.ndarray, float]] = []
    hayalet_hizlari: List[np.ndarray] = []
    cizgi_isleri: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    arac_isleri: List[Tuple[Tuple[float, float, float, float], Tuple[float, float], np.ndarray]] = []
    yaya_ong = {}
    aktif_yaya = 0
    adim_no = kare_no // kare_adim       # tespit adimi sayaci (ongoru onbellegi bu birimde)
    # Ongoru, tespit hizindan bagimsiz olarak modelin egitildigi/olculdugu 20 Hz'de calisir: gecmis
    # zaman damgalarindan 20 Hz'e yeniden orneklenir; cikti adimi dt_t. (Kok ongoru agi da yalniz 20 Hz'de.)
    dt_t = 1.0 / TAHMIN_FPS
    adim_t = dt_kare / dt_t              # bir tespit adimi kac ongoru adimi eder (10 Hz tespitte 2)
    ufuk_05s_idx = min(max(int(round(0.5 * TAHMIN_FPS)) - 1, 0), ongorucu.N - 1)
    ufuk_1s_idx = min(max(int(round(TAHMIN_FPS)) - 1, 1), ongorucu.N - 1)

    # 1. gecis: aktif izleri ve gecmislerini topla; tum yayalar tek toplu ongoru cagrisinda
    #    islenir (Kalman/medyan/kemik projeksiyonu kisi ekseninde vektorize).
    adaylar = []
    for yid, iz in y_izler.items():
        kayip = kare_no - iz.son_gorulme  # video karesi cinsinden
        if kayip > 3 * kare_adim:
            iz.yumusak_alfa = 0.0
            continue
        if kayip == 0:
            aktif_yaya += 1
        if len(iz.poz_tampon) >= 5:
            adaylar.append((yid, iz, kayip, None))  # gecmis dizisi yalniz ongorusu hesaplanacaklar icin kurulur
    # Kalabalikta DCT-MLP (C7x) her yaya icin ML_ARALIK karede bir calisir; arada onceki karenin
    # lokal ongorusu bir adim kaydirilarak kullanilir. Kalman kok ongorusu ve TTC her karede calisir.
    # Bu karede tam ongorusu hesaplanacak yayalar: sirasi gelenler, onbellegi olmayanlar ya da eskiyenler.
    def _hesapla_mi(a) -> bool:
        ob = a[1].ongoru_onbellek
        return (ONGORU_ARALIK <= 1 or ob is None or getattr(a[1], "ongoru_gecici", False)
                or (adim_no + a[0]) % ONGORU_ARALIK == 0 or not (0 <= adim_no - ob[2] < ONGORU_ARALIK))
    hesap = [a for a in adaylar if _hesapla_mi(a)]
    if ONGORU_BUTCE > 0 and len(hesap) > ONGORU_BUTCE:
        # Kalabalikta kare basi ongoru butcesi: once onbellegi olmayan (yeni) yayalar, sonra onbellegi en
        # eski olanlar. Boylece maliyet kisi sayisiyla buyumez; her yaya sirayla tazelenir. Butceye sigmayan
        # yeni yayaya gecici Kalman kok tahmini verilir (iskelet takipci Kalman'iyla kaydirilir) ve
        # ``ongoru_gecici`` bayragiyla isaretlenir: bir sonraki tam karede ilk sirada tam ongoru alir.
        yeni = [a for a in hesap if a[1].ongoru_onbellek is None]
        sirali = sorted((a for a in hesap if a[1].ongoru_onbellek is not None),
                        key=lambda a: (not getattr(a[1], "ongoru_gecici", False), a[1].ongoru_onbellek[2]))
        hesap = (yeni + sirali)[:ONGORU_BUTCE]
        dts_g = (np.arange(ongorucu.N) + 1) * dt_t
        for a in yeni[ONGORU_BUTCE:]:
            p = a[1].poz_tampon[-1]
            kok = 0.5 * (p[11] + p[12])
            kok_kf = a[1].kok_filtre.konum_dizi(dts_g).astype(np.float32)  # (N, 2)
            g_gecici = (p[None] + (kok_kf - kok)[:, None, :]).astype(np.float32)
            olc = max(_govde_boyu(p), 1.0)
            a[1].ongoru_onbellek = (g_gecici, ongorucu._belirsizlik_piksel(olc), adim_no)
            a[1].ongoru_gecici = True  # bir sonraki tam karede oncelikli tam ongoru
    for a in hesap:
        a[1].ongoru_gecici = False
    def _adim(k0: int) -> int:  # k0'dan bu yana gecen ongoru adimi (20 Hz)
        return int(round((adim_no - k0) * adim_t))

    onbellek = None
    if ML_ARALIK > 1 and len(adaylar) > ML_KALABALIK:
        # DCT-MLP lokal ongorusu onbellekten: gecen sure kadar (ongoru adimi) kaydirilarak
        onbellek = [
            _kaydir(a[1].ml_onbellek[0], _adim(a[1].ml_onbellek[1]))
            if (a[1].ml_onbellek is not None and (adim_no + a[0]) % ML_ARALIK != 0) else None
            for a in hesap
        ]
    if hesap:
        hesap_sonuc = ongorucu.ongor_toplu(
            gecmis_yeniden_toplu([a[1] for a in hesap], T=ongorucu.T, hz=TAHMIN_FPS),
            fps=TAHMIN_FPS, ml_onbellek=onbellek)
        for a, lok in zip(hesap, ongorucu.son_lokal_ml):
            a[1].ml_onbellek = (lok, adim_no)
        for a, (g, b) in zip(hesap, hesap_sonuc):
            a[1].ongoru_onbellek = (g, b, adim_no)
    toplu_sonuc = []
    for a in adaylar:
        g, b, k0 = a[1].ongoru_onbellek
        toplu_sonuc.append((_kaydir(g, _adim(k0)), b))

    # Tam hayalet yalniz en buyuk HAYALET_MAX kisiye (CPU cizim maliyeti kisi sayisiyla buyumesin)
    if HAYALET_MAX > 0 and len(adaylar) > HAYALET_MAX:
        def _boy(iz) -> float:
            (x5, y5), (x6, y6), (x11, y11), (x12, y12) = iz.poz_tampon[-1][[5, 6, 11, 12]].tolist()
            return math.hypot(0.5 * (x5 + x6) - 0.5 * (x11 + x12), 0.5 * (y5 + y6) - 0.5 * (y11 + y12))
        hayalet_izin = {a[0] for a in sorted(adaylar, key=lambda a: _boy(a[1]), reverse=True)[:HAYALET_MAX]}
    else:
        hayalet_izin = None

    # 1. gecis: mevcut poz, Kalman ile duzeltilmis gelecek ve olcek; makul_gelecek toplu (tek cagri)
    hazirlik = []
    for (yid, iz, kayip, _), (gel_poz, bel) in zip(adaylar, toplu_sonuc):
        mevcut_poz = iz.poz_tampon[-1]
        # 1-3 karelik kisa tespit kacirmasinda konumu Singer Kalman ile yumusak surdur (flicker yok)
        if kayip > 0:
            (cx, cy), _ = iz.kok_filtre.ongor(kayip * dt_vid)
            eski_kok = 0.5 * (mevcut_poz[11] + mevcut_poz[12])
            mevcut_poz = mevcut_poz + (np.array([cx, cy], dtype=np.float32) - eski_kok)
        # Kisa gecmiste (1 s'den az) canli Singer Kalman hizini koru
        if not iz.hazir_yeniden(ongorucu.T, TAHMIN_FPS):
            dts = (np.arange(ongorucu.N) + 1) * dt_t + kayip * dt_vid
            kok_kf = iz.kok_filtre.konum_dizi(dts).astype(np.float32)  # (N, 2)
            gel_kok = 0.5 * (gel_poz[:, 11] + gel_poz[:, 12])  # (N, 2)
            gel_poz = gel_poz + (kok_kf - gel_kok)[:, None, :]
        # Gorsel emniyet olcegi: son 5 pozun govde boyu medyani (_govde_boyu ile ayni deger)
        son5 = np.stack(list(iz.poz_tampon)[-5:])
        boylar = np.linalg.norm(0.5 * (son5[:, 5] + son5[:, 6]) - 0.5 * (son5[:, 11] + son5[:, 12]), axis=-1).tolist()
        # Tek sayida degerin medyani = siralanmis ortadaki (np.median ile ayni); np.median A53'te ~0.6 ms/cagri
        olcek_g = float(sorted(boylar)[len(boylar) // 2]) if len(boylar) % 2 == 1 else float(np.median(boylar))
        hazirlik.append((mevcut_poz, np.asarray(gel_poz, dtype=np.float32), olcek_g))
    if hazirlik:
        # Gorsel emniyet: kok hizi <= 3 govde/sn (dikeyde <= 1.2), iskelet boyu simdikinin x0.8..x1.25'i (kisi ekseninde toplu),
        # bacak katlanmaz (kemik boylari korunarak)
        makul_hepsi = makul_gelecek_toplu(np.stack([h[1] for h in hazirlik]), np.stack([h[0] for h in hazirlik]),
                                          dt_t, np.array([h[2] for h in hazirlik]),
                                          satirlar=TTC_ADIMLARI + (ufuk_05s_idx, ufuk_1s_idx))

    # Zamansal EMA yumusatma (kareler arasi hayalet sicramasini/titremesini bastirir), tum yayalar icin toplu:
    # kisi basina ayni float32 islemi (0.28*yeni + 0.72*eski); kalabalikta onlarca kucuk numpy cagrisi yerine bir.
    if hazirlik:
        yumusak_hepsi = makul_hepsi.copy()
        var = [j for j, a in enumerate(adaylar)
               if a[1].yumusak_gel_poz is not None and a[1].yumusak_gel_poz.shape == makul_hepsi.shape[1:]]
        if var:
            onceki = np.stack([adaylar[j][1].yumusak_gel_poz for j in var])
            yumusak_hepsi[var] = 0.28 * makul_hepsi[var] + 0.72 * onceki
    kh, kw = kare.shape[:2]

    for i, ((yid, iz, kayip, _), (_g, bel)) in enumerate(zip(adaylar, toplu_sonuc)):
        mevcut_poz = hazirlik[i][0]
        iz.yumusak_gel_poz = yumusak_hepsi[i]
        gel_ciz = iz.yumusak_gel_poz
        yaya_ong[yid] = (gel_ciz, bel)

        # Yumusak belirme/sonme alfasi (ani belirip kaybolma yok)
        kayip_adim = kayip / float(kare_adim)
        hedef_alfa = 1.0 if kayip == 0 else max(0.25, 1.0 - 0.25 * kayip_adim)
        iz.yumusak_alfa = 0.25 * hedef_alfa + 0.75 * iz.yumusak_alfa if iz.yumusak_alfa > 0.0 else 0.25 * hedef_alfa
        a_carpan = min(max(float(iz.yumusak_alfa), 0.0), 1.0)
        # Ara karelerde cizimi kaydirmak icin kok hizi (piksel / video karesi)
        hx, hy = iz.kok_filtre.hiz
        v_kare = np.array([hx * dt_vid, hy * dt_vid], dtype=np.float32)

        # Kisinin kendi goruntusunden yari seffaf hayalet/halusinasyon (+0.5s iz + +1.0s ana hayalet)
        ayak_mevcut = 0.5 * (mevcut_poz[15] + mevcut_poz[16])
        ayak_1s = 0.5 * (gel_ciz[ufuk_1s_idx, 15] + gel_ciz[ufuk_1s_idx, 16])
        if math.hypot(float(ayak_1s[0] - ayak_mevcut[0]), float(ayak_1s[1] - ayak_mevcut[1])) >= 6.0:
            cizgi_isleri.append((ayak_mevcut, ayak_1s, v_kare))
            _ayak_cizgisi_ciz(kare, ayak_mevcut, ayak_1s)

        # Kadraj kenarinda kesik ya da cok eklemi guvensiz vucutta siluet ongorusu guvenilmez:
        # yalniz yon cizgisi kalir (hayalet "yukari uzama"/cubuk bozulmasinin yarisi buradan).
        (mn_x, _mn_y), (mx_x, mx_y) = mevcut_poz.min(axis=0).tolist(), mevcut_poz.max(axis=0).tolist()
        kesik = mn_x < 4 or mx_x > kw - 4 or mx_y > kh - 4
        guvensiz = len(iz.guven_tampon) > 0 and int((iz.guven_tampon[-1] < 0.30).sum()) >= 6
        # Yeni beliren yayada (kisa, gurultulu gecmis) hiz kestirimi oturmamistir: hayalet HAYALET_MIN_GECMIS
        # tespitten sonra cizilir (TTC ve yon cizgisi bu arada calismaya devam eder).
        yeni_iz = len(iz.poz_tampon) < HAYALET_MIN_GECMIS
        if (hayalet_izin is None or yid in hayalet_izin) and not kesik and not guvensiz and not yeni_iz:
            hayalet_isleri.append((mevcut_poz, gel_ciz[ufuk_05s_idx], gel_ciz[ufuk_1s_idx], a_carpan))
            hayalet_hizlari.append(v_kare)

    _hayaletleri_kur(katman, hayalet_isleri)
    isle(lambda _f, _k=katman, _kare=kare: _k.uygula(_kare))

    arac_fn = {}
    aktif_arac = 0
    for aid, aiz, a_off, mevcut_kutu in arac_aktif:
        aktif_arac += 1
        arac_fn[aid] = (lambda dt, _a=aiz, _o=a_off: _a.gelecek_kutu(dt + _o))
        (gx1, gy1, gx2, gy2), _ = arac_fn[aid](1.0)
        ok_ucu = (0.5 * (gx1 + gx2), float(gy2))
        arac_isleri.append((tuple(mevcut_kutu), ok_ucu, np.asarray(aiz.filtre.hiz, dtype=np.float32) * float(dt_vid)))
        isle(lambda _f, _kare=kare, _ku=tuple(mevcut_kutu), _ok=ok_ucu: _arac_ciz(_kare, _ku, _ok))

    uyarilar = guvenlik.degerlendir(yaya_ong, arac_fn, ufuk_adimlari=TTC_ADIMLARI)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    # cikis_fps: son karelerin cikis zamanlarindan kayan verim (seyrek tespitte tam/ara kare sureleri cok
    # farkli oldugu icin tek kare araligi yaniltici olur). Verilmezse eski tek-kare hesabi.
    anlik_fps = float(cikis_fps) if cikis_fps else 1000.0 / max(dt_ms, 0.1)
    durum_etiket = "GUVENLI"
    hud_renk = (60, 235, 80)
    hud_metin = f"AzizVision | {_fps_metni(anlik_fps, kare_adim)} | {_saglayici(ongorucu, hud=True)} | GUVENLI"
    ttc_en_yakin: Optional[float] = None

    if uyarilar:
        u = uyarilar[0]
        durum_etiket = u.seviye
        ttc_en_yakin = float(u.ttc_s)
        hud_renk = (40, 40, 240) if u.seviye == "TEHLIKE" else (0, 180, 255)
        hud_metin = f"UYARI [{u.seviye}] TTC: {u.ttc_s:.2f}s (Yaya #{u.yaya_id} - Arac #{u.arac_id})"

    uyari_metni = hud_metin if uyarilar else None
    _sag = _saglayici(ongorucu, hud=True)

    def _hud_ciz(gosterim_fps, _kare=kare, _uy=uyari_metni, _renk=hud_renk, _yedek=anlik_fps, _adim=kare_adim):
        metin = _uy if _uy else f"AzizVision | {_fps_metni(gosterim_fps or _yedek, _adim)} | {_sag} | GUVENLI"
        _hud_seridi_ciz(_kare, metin, _renk)

    isle(_hud_ciz)

    durum = {
        "durum": durum_etiket,
        "fps": round(anlik_fps, 2),
        "gecikme_ms": round(dt_ms, 2),
        "saglayici": _saglayici(ongorucu),
        "kare_no": kare_no,
        "yaya_sayisi": aktif_yaya,
        "arac_sayisi": aktif_arac,
        "ttc_s": round(ttc_en_yakin, 3) if ttc_en_yakin is not None else None,
        "uyarilar": [
            {
                "seviye": u.seviye,
                "ttc_s": round(float(u.ttc_s), 3),
                "yaya_id": int(u.yaya_id),
                "arac_id": int(u.arac_id),
            }
            for u in uyarilar[:5]
        ],
        "kaynak": kaynak_etiketi,
        "kamera_titreme_px": round(titreme_px, 2),
        "titreme_telafisi": bool(kamera is not None and kamera.titreme_var),
        "tespit_aralik": kare_adim,
        "tespit_hz": round(anlik_fps / kare_adim, 2),
    }
    # Ara karelerde (tespit/ongoru yapilmayan) ayni cizimi kok hiziyla kaydirarak yeniden kullanmak icin
    takipci.cizim_onbellek = {
        "kare_no": kare_no,
        "kare_adim": kare_adim,
        "katman": katman,  # ara karede maske + kisi pikselleri yeniden kurulmaz, yalniz harmanlanir
        "hayalet": list(zip(hayalet_isleri, hayalet_hizlari)),
        "cizgi": cizgi_isleri,
        "arac": arac_isleri,
        "uyari_metni": uyari_metni,
        "hud_renk": hud_renk,
        "saglayici": _saglayici(ongorucu, hud=True),  # ara kare HUD metni icin
        "durum": durum,
        "gizli": gizli,  # ara karelerde yuz/plaka kutulari kok hiziyla kaydirilip yine piksellestirilir
    }
    return kare, durum


def _gizle_tam(kare: np.ndarray, kare_no: int, poz_list, y_izler, a_izler, arac_aktif,
               kare_adim: int, arac_aralik: int, dt_vid: float) -> Optional[Dict[str, object]]:
    """Tam karede yuz ve plaka bolgelerini yerinde mozaikler; ara kareler icin kutulari dondurur.

    Yuzler: bu karenin tum poz tespitleri (ham eklemler) + kisa sure kacirilan izler (Singer Kalman ile
    simdiki konuma). Plakalar: aktif araclar + kisa sure kacirilanlar. Tespit edilemeyen gizlenemez.
    Ara karelerde kutular kok hiziyla kaydirilir ve kare basina kisa kenarin yuzde %8'i, plakada %4'u
    (arac rijit, Kalman hizi guvenilir) + 1 px genisletilir (bkz. ``_gizle_ara``); hucre boyu sabit."""
    izler = {id(iz.son_bbox): iz for iz in y_izler.values() if iz.son_gorulme == kare_no}
    kutular, V = [], []
    for b, k, g in poz_list:
        kutular.append(gizlilik.yuz_kutusu(b, k, g))
        iz = izler.get(id(b))  # takipci tespit kutusunu ayni nesne olarak saklar
        V.append(iz.kok_filtre.hiz if iz is not None else (0.0, 0.0))
    for iz in y_izler.values():
        kayip = kare_no - iz.son_gorulme
        if 0 < kayip <= 3 * kare_adim and len(iz.poz_tampon) > 0:
            (cx, cy), _ = iz.kok_filtre.ongor(kayip * dt_vid)
            p = iz.poz_tampon[-1]
            dx, dy = cx - 0.5 * float(p[11, 0] + p[12, 0]), cy - 0.5 * float(p[11, 1] + p[12, 1])
            b = iz.son_bbox
            kutular.append(gizlilik.yuz_kutusu((b[0] + dx, b[1] + dy, b[2] + dx, b[3] + dy),
                                               p + np.array([dx, dy], dtype=np.float32), iz.guven_tampon[-1]))
            V.append(iz.kok_filtre.hiz)
    n_yuz = len(kutular)

    a_kutu, a_sinif = [], []
    for _aid, aiz, _off, ku in arac_aktif:
        if gizlilik.plakali(aiz.sinif_adi):
            a_kutu.append(ku)
            a_sinif.append(aiz.sinif_adi)
            V.append(aiz.filtre.hiz)
    for aiz in a_izler.values():
        a_kayip = kare_no - aiz.son_gorulme
        if arac_aralik - 1 < a_kayip <= 3 * max(arac_aralik, kare_adim) and gizlilik.plakali(aiz.sinif_adi):
            a_kutu.append(aiz.gelecek_kutu(a_kayip * dt_vid)[0])
            a_sinif.append(aiz.sinif_adi)
            V.append(aiz.filtre.hiz)
    if a_kutu:
        kutular.extend(gizlilik.plaka_kutulari(a_kutu, a_sinif).tolist())
    if not kutular:
        return None

    K0 = np.asarray(kutular, dtype=np.float32)
    plaka = [False] * n_yuz + [True] * (len(K0) - n_yuz)  # plaka: yumusak bulaniklik
    hucre = gizlilik.hucre_boyu(K0, plaka)
    gizlilik.gizle(kare, K0, hucre, plaka)
    hiz = np.asarray(V, dtype=np.float32).reshape(-1, 2) * np.float32(dt_vid)       # px / video karesi
    oran = np.where(np.asarray(plaka), np.float32(0.04), np.float32(0.08))
    pay = oran * np.minimum(K0[:, 2] - K0[:, 0], K0[:, 3] - K0[:, 1]) + 1.0         # px / video karesi
    return {"kare_no": kare_no, "kutular": K0, "hucre": hucre, "hiz": hiz, "pay": pay, "plaka": plaka}


def _gizli_kutu_kaydir(K0: np.ndarray, hiz: np.ndarray, pay: np.ndarray, n: float,
                       birlesim: bool = False) -> np.ndarray:
    """Kutulari n video karesi sonrasina kaydirir (kok hizi) ve n * pay genisletir. ``birlesim``: 0..n
    arasindaki tum konumlari kapsayan kutu (dogrusal hareket: uc konumlarin birlesimi yeter)."""
    if n <= 0:
        return K0
    d = hiz * np.float32(n)
    p = (pay * np.float32(n))[:, None]
    Ks = K0 + np.concatenate([d - p, d + p], axis=1)
    if not birlesim:
        return Ks
    return np.concatenate([np.minimum(K0[:, :2], Ks[:, :2]), np.maximum(K0[:, 2:], Ks[:, 2:])], axis=1)


def _gizle_ara(kare: np.ndarray, kare_no: int, g: Optional[Dict[str, object]]) -> None:
    """Ara kare: tam karenin kutulari n kare sonrasina kaydirilir; tam kare konumu ile kaydirilmis
    konumun birlesimi mozaiklenir (hiz kestirimi yanilsa da kisi iki ucun arasinda kalir)."""
    if g is None:
        return
    n = max(kare_no - int(g["kare_no"]), 0)
    gizlilik.gizle(kare, _gizli_kutu_kaydir(g["kutular"], g["hiz"], g["pay"], n, birlesim=True), g["hucre"],
                   g["plaka"])


def _kamera_ac(indeks: int, aday_sayisi: int = 10):
    """Kamera indeksini acar; acilmazsa ya da kare vermezse kare veren ilk kamerayi arar.

    T3-GEM-O1'de /dev/video0 ve /dev/video1 donanim video cozucusudur (yakalama aygiti degil); USB kamera
    genellikle /dev/video2 ve sonrasina duser. Boylece ``--kaynak 0`` kartta da calisir. Donus: (cap, indeks)
    ya da hicbiri acilmazsa (None, indeks)."""
    for i in [indeks] + [j for j in range(aday_sayisi) if j != indeks]:
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            ok, _ = cap.read()
            if ok:
                if i != indeks:
                    print(f"[AzizVision] kamera {indeks} acilamadi; kare veren /dev/video{i} kullaniliyor", flush=True)
                return cap, i
        cap.release()
    return None, indeks


def _fps_metni(cikis_fps: float, kare_adim: int) -> str:
    """HUD FPS metni; seyrek tespitte tespit/ongoru hizi da acikca yazilir (cikis FPS ile karismasin)."""
    if kare_adim > 1:
        return f"{cikis_fps:.1f} FPS (tespit {cikis_fps / kare_adim:.1f} Hz)"
    return f"{cikis_fps:.1f} FPS"


def _ayak_cizgisi_ciz(kare: np.ndarray, ayak_mevcut: np.ndarray, ayak_1s: np.ndarray) -> None:
    p_m = (int(round(float(ayak_mevcut[0]))), int(round(float(ayak_mevcut[1]))))
    p_g = (int(round(float(ayak_1s[0]))), int(round(float(ayak_1s[1]))))
    cv2.line(kare, p_m, p_g, (70, 240, 110), 2, cv2.LINE_AA)
    cv2.circle(kare, p_g, 4, (70, 240, 110), -1, cv2.LINE_AA)


def _hayaletleri_kur(katman: "HayaletKatmani",
                     hayalet_isleri: List[Tuple[np.ndarray, np.ndarray, np.ndarray, float]]) -> None:
    """Hayaletler tek katmanda: once soluk +0.5 s, sonra belirgin +1.0 s (ustte kalir). Yalniz katmani
    kurar (maske + kisi pikselleri); kareye harmanlama ``katman.uygula`` ile ayri yapilir."""
    if len(hayalet_isleri) <= SOLUK_HAYALET_MAX:  # kalabalikta soluk (%20) +0.5 s katmani atlanir
        for mevcut_poz, g05, _, a_carpan in hayalet_isleri:
            katman.ekle(mevcut_poz, g05, alpha=0.20 * a_carpan)
    for mevcut_poz, _, g10, a_carpan in hayalet_isleri:
        katman.ekle(mevcut_poz, g10, alpha=0.52 * a_carpan)


def _hayaletleri_ciz(katman: "HayaletKatmani", kare: np.ndarray,
                     hayalet_isleri: List[Tuple[np.ndarray, np.ndarray, np.ndarray, float]]) -> None:
    _hayaletleri_kur(katman, hayalet_isleri)
    katman.uygula(kare)


def _arac_ciz(kare: np.ndarray, kutu, ok_ucu) -> None:
    x1, y1, x2, y2 = [int(round(float(v))) for v in kutu]
    cv2.rectangle(kare, (x1, y1), (x2, y2), (255, 160, 40), 2)
    cv2.arrowedLine(kare, (int(0.5 * (x1 + x2)), y2), (int(ok_ucu[0]), int(ok_ucu[1])), (0, 180, 255), 2)


_HUD_SERIT_ONBELLEK: Dict[Tuple[str, Tuple[int, int, int], int], np.ndarray] = {}


def _hud_seridi_ciz(kare: np.ndarray, metin: str, renk: Tuple[int, int, int]) -> None:
    """Ust HUD seridi. Kenar yumusatmali putText kartta ~4.6 ms/kare tutuyordu; metin ayni kaldikca
    hazir serit goruntusu kopyalanir (canli hatta FPS metni saniyede ~2 kez degisir)."""
    w = int(kare.shape[1])
    anahtar = (metin, tuple(int(x) for x in renk), w)
    serit = _HUD_SERIT_ONBELLEK.get(anahtar)
    if serit is None:
        serit = np.empty((36, w, 3), dtype=np.uint8)
        serit[:] = (18, 20, 26)
        cv2.putText(serit, metin, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, renk, 2, cv2.LINE_AA)
        if len(_HUD_SERIT_ONBELLEK) > 64:
            _HUD_SERIT_ONBELLEK.clear()
        _HUD_SERIT_ONBELLEK[anahtar] = serit
    h = min(36, kare.shape[0])
    kare[:h] = serit[:h]


def _ara_kare_isle(kare: np.ndarray, kare_no: int, takipci: CokluTakipci, t0: float,
                   kaynak_etiketi: str, cikis_fps: Optional[float] = None,
                   ertelenen: Optional[List] = None) -> Tuple[np.ndarray, Dict[str, object]]:
    """Tespit/ongoru yapilmayan ara kare: son tam karenin cizimi, her izin Kalman kok hiziyla
    gecen kare sayisi kadar kaydirilarak yeni karenin uzerine cizilir. Takipci ve ongoru durumuna
    dokunulmaz (gecmise uydurma eklem girmez). ``ertelenen``: bkz. ``_hud_ve_panel_isle``."""
    isle = ertelenen.append if ertelenen is not None else (lambda f: f(None))
    c = getattr(takipci, "cizim_onbellek", None)
    if c is not None and GIZLILIK:
        _gizle_ara(kare, kare_no, c.get("gizli"))  # hayalet katmani/yapistirmadan once
    if c is not None:
        n = float(kare_no - int(c["kare_no"]))
        for am, ag, v in c["cizgi"]:
            _ayak_cizgisi_ciz(kare, am + v * n, ag + v * n)
        katman = c.get("katman")
        # Ayni tespit dongusundeki tum ara karelerde (n < tespit_aralik) tam karenin katmani kullanilir
        if katman is None or n >= float(c.get("kare_adim", 2)):
            katman = HayaletKatmani(kare.copy())
            _hayaletleri_kur(katman, [(m + v * n, g05 + v * n, g10 + v * n, a)
                                      for (m, g05, g10, a), v in c["hayalet"]])
        # Tam karenin hayalet katmani (maske + kisi pikselleri) yeni kareye yalniz harmanlanir; kalabalikta
        # katman kurulumu ~18 ms tutuyordu. Hayalet en fazla tespit_aralik-1 kare (3'te 66 ms) eski kalir.
        # Tam karede harmanlanmis hayalet pikselleri varsa yalniz kopyalanir; yoksa harmanlanir
        isle(lambda _f, _k=katman, _kare=kare: _k.yapistir(_kare) or _k.uygula(_kare))
        for kutu, ok_ucu, v in c["arac"]:
            dx, dy = float(v[0]) * n, float(v[1]) * n
            yeni = (kutu[0] + dx, kutu[1] + dy, kutu[2] + dx, kutu[3] + dy)
            isle(lambda _f, _kare=kare, _ku=yeni, _ok=ok_ucu: _arac_ciz(_kare, _ku, _ok))
    dt_ms = (time.perf_counter() - t0) * 1000.0
    anlik_fps = float(cikis_fps) if cikis_fps else 1000.0 / max(dt_ms, 0.1)
    uyari = str(c["uyari_metni"]) if (c is not None and c["uyari_metni"]) else None
    renk = c["hud_renk"] if uyari else (60, 235, 80)
    saglayici = c["saglayici"] if c is not None else "-"
    adim = int(c["durum"].get("tespit_aralik", 1)) if c is not None else 1

    def _hud_ciz(gosterim_fps, _kare=kare):
        metin = uyari if uyari else f"AzizVision | {_fps_metni(gosterim_fps or anlik_fps, adim)} | {saglayici} | GUVENLI"
        _hud_seridi_ciz(_kare, metin, renk)

    isle(_hud_ciz)
    durum = dict(c["durum"]) if c is not None else {"durum": "GUVENLI", "kaynak": kaynak_etiketi}
    durum["fps"] = round(anlik_fps, 2)
    durum["tespit_hz"] = round(anlik_fps / max(int(durum.get("tespit_aralik", 1)), 1), 2)
    durum["gecikme_ms"] = round(dt_ms, 2)
    durum["kare_no"] = kare_no
    return kare, durum


class KareOkuyucu:
    """Video/kamera karelerini ayri is parcaciginda okur (ve gerekirse kucultur).

    Kartta 720p dosya cozme ana is parcaciginda ~6 ms/kare tutuyordu; cv2 okuma/kucultme GIL'i
    biraktigi icin bu is diger A53 cekirdeginde paralel yurur. Olaylar sirayla verilir:
    ("kare", bgr), ("sar", None) = dosya basa sarildi, ("yeni", None) = kaynak degisti, ("son", None).
    Dosyada hic kare atlanmaz (kuyruk dolunca okuyucu bekler); canli kamerada en yeni kare tutulur.
    """

    def __init__(self, cap: "cv2.VideoCapture", dongu: bool, genislik: int, atla: int, canli: bool) -> None:
        import queue as _queue
        self._queue_mod = _queue
        self.cap = cap
        self.dongu = dongu
        self.genislik = int(genislik)
        self.atla = int(atla)
        self.canli = canli
        self.q: "_queue.Queue" = _queue.Queue(maxsize=1 if canli else 3)
        self._kilit = threading.Lock()
        self._yeni: Optional[Tuple[object, int, bool]] = None
        self._dur = False
        self._is = threading.Thread(target=self._calis, name="kare-okuyucu", daemon=True)
        self._is.start()

    def _koy(self, olay: Tuple[str, Optional[np.ndarray]]) -> None:
        Full = self._queue_mod.Full
        while not self._dur:
            try:
                self.q.put(olay, timeout=0.2)
                return
            except Full:
                if self.canli and olay[0] == "kare":
                    try:  # canli kamera: eski kareyi at, en yeniyi koy (gecikme birikmesin)
                        self.q.get_nowait()
                    except self._queue_mod.Empty:
                        pass

    def _calis(self) -> None:
        while not self._dur:
            with self._kilit:
                yeni, self._yeni = self._yeni, None
            if yeni is not None:
                self.cap.release()
                self.cap, self.atla, self.canli = yeni
                self._koy(("yeni", None))
            ok, kare = self.cap.read()
            if ok and self.atla > 1:
                self.cap.grab()
            if not ok:
                if self.dongu and not self.canli:
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    self._koy(("sar", None))
                    continue
                self._koy(("son", None))
                return
            if self.genislik > 0 and kare.shape[1] > self.genislik:
                olcek = float(self.genislik) / float(kare.shape[1])
                # INTER_LINEAR: kartta INTER_AREA'dan belirgin hizli; okuyucu ana is parcacigini bekletiyordu
                kare = cv2.resize(kare, (self.genislik, max(2, int(round(kare.shape[0] * olcek)))),
                                  interpolation=cv2.INTER_LINEAR)
            self._koy(("kare", kare))

    def al(self) -> Tuple[str, Optional[np.ndarray]]:
        return self.q.get()

    def degistir(self, cap: "cv2.VideoCapture", atla: int, canli: bool = False) -> None:
        with self._kilit:
            self._yeni = (cap, int(atla), canli)

    def durdur(self) -> None:
        self._dur = True
        try:
            while True:
                self.q.get_nowait()
        except self._queue_mod.Empty:
            pass
        self._is.join(timeout=2.0)
        self.cap.release()


class ArkaPlanYayin:
    """Panel JPEG kodlamasini ana is parcacigindan alir (kartta ~11 ms/kare).

    Ana is parcacigi kareyi kuyruga birakir ve devam eder; ayri bir is parcacigi kodlayip panele verir.
    Seyrek tespitte kareler gruplar halinde gelir (tam kare ~100 ms, ardindan ara kareler ~4 ms):
    tek yuvali kodlayici bu gruplarda kare atliyordu (kartta 894 karenin 641'i teslim). Kucuk kuyruk
    + esit aralikli teslim, kare atlamadan akici yayin verir (bedeli 1-2 kare gecikme). Kuyruk
    dolarsa en eski kare atlanir. cv2.imencode GIL'i birakir.
    """

    KUYRUK_MAX = 4  # 8 denendi: atlanan kare azalmadi, kalabalikta en kotu pencere dustu

    def __init__(self, panel: WebPanelSunucu) -> None:
        self.panel = panel
        self._kosul = threading.Condition()
        self._kuyruk: "deque" = deque()
        self._gelis: "deque" = deque(maxlen=30)  # karelerin geldigi anlar (ortalama aralik icin)
        self._son_teslim_t = 0.0
        self._kapali = False
        # Teslim edilen (izleyiciye giden) kare zamanlari: HUD/telemetri FPS'i bunlardan hesaplanir.
        self._teslim: "deque" = deque(maxlen=30)
        self._gosterim_fps: Optional[float] = None
        self._gosterim_t = 0.0
        self.teslim_sayisi = 0
        self.atlanan_sayisi = 0
        self._is = threading.Thread(target=self._dongu, name="panel-jpeg", daemon=True)
        self._is.start()

    @property
    def gosterim_fps(self) -> Optional[float]:
        return self._gosterim_fps

    def guncelle(self, kare: np.ndarray, durum: Dict[str, object], ertelenen: Optional[List] = None) -> None:
        with self._kosul:
            self._gelis.append(time.perf_counter())
            self._kuyruk.append((kare, durum, ertelenen))
            while len(self._kuyruk) > self.KUYRUK_MAX:
                self._kuyruk.popleft()
                self.atlanan_sayisi += 1  # kodlayici yetismedi: en eski kare izleyiciye gitmeden atlandi
            self._kosul.notify()

    def _dongu(self) -> None:
        while True:
            with self._kosul:
                while not self._kuyruk and not self._kapali:
                    self._kosul.wait()
                if self._kapali:
                    return
                # Esit aralikli teslim: son karelerin ortalama gelis araliginin ~%90'i kadar bekle
                # (kuyruk birikmesin diye biraz hizli); kuyruk dolmak uzereyse beklemeden devam et.
                if len(self._gelis) >= 5 and len(self._kuyruk) < self.KUYRUK_MAX:
                    aralik = (self._gelis[-1] - self._gelis[0]) / (len(self._gelis) - 1)
                    bekle = self._son_teslim_t + 0.9 * aralik - time.perf_counter()
                    if bekle > 0:
                        self._kosul.wait(timeout=min(bekle, 0.1))
                        if self._kapali:
                            return
                kare, durum, ertelenen = self._kuyruk.popleft()
            if ertelenen:
                for f in ertelenen:  # hayalet harmanlama, arac kutulari, HUD (cv2: GIL'i birakir)
                    f(self._gosterim_fps)
            if self._gosterim_fps is not None:
                durum = dict(durum)
                durum["fps"] = round(self._gosterim_fps, 2)
                adim = max(int(durum.get("tespit_aralik", 1) or 1), 1)
                durum["tespit_hz"] = round(self._gosterim_fps / adim, 2)
                durum["atlanan_kare"] = self.atlanan_sayisi
            self.panel.guncelle(kare, durum)
            self.teslim_sayisi += 1
            simdi = time.perf_counter()
            self._son_teslim_t = simdi
            self._teslim.append(simdi)
            if len(self._teslim) >= 5 and simdi - self._gosterim_t >= 0.5:
                self._gosterim_t = simdi
                self._gosterim_fps = (len(self._teslim) - 1) / max(self._teslim[-1] - self._teslim[0], 1e-3)

    def durdur(self) -> None:
        with self._kosul:
            self._kapali = True
            self._kosul.notify()
        self._is.join(timeout=2.0)


def _sigterm_yakala() -> None:
    """SIGTERM'i (systemctl stop, kill) KeyboardInterrupt'a cevirir: normal kapanis yolu calisir,
    ONNX Runtime/TIDL oturumlari duzgun kapanir ve C7x bir sonraki calistirmada yeniden acilabilir.

    TI kutuphanesi oturum acilirken kendi SIGTERM isleyicisini kurar ve rpmsg cihazlarini acik
    birakabilir; bu yuzden tum model oturumlari olusturulduktan SONRA cagrilmalidir.
    """
    def _isle(signum, frame):  # noqa: ARG001
        raise KeyboardInterrupt

    try:
        signal.signal(signal.SIGTERM, _isle)
    except ValueError:  # ana is parcacigi disinda cagrildiysa
        pass


def main() -> None:
    ap = argparse.ArgumentParser(description="AzizVision canli sokak TTC uyari sistemi")
    ap.add_argument("--kaynak", default="0", help="Kamera indeksi (0) veya video yolu")
    ap.add_argument("--test-seti", type=Path, default=None, help="Opsiyonel test-seti/ dizini (kamerasiz demo)")
    ap.add_argument("--dongu", action="store_true", help="--test-seti modunda surekli basa sar")
    ap.add_argument("--model-dir", type=Path, default=Path("model"))
    ap.add_argument("--cikti", type=Path, default=None, help="Opsiyonel kayit video yolu")
    ap.add_argument("--fps", type=float, default=20.0)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--web-port", type=int, default=0, help="Canli MJPEG web panel portu (orn. 8080; 0=kapali)")
    ap.add_argument("--web-host", default="0.0.0.0", help="Web panel dinleme adresi (varsayilan: 0.0.0.0)")
    ap.add_argument("--yukleme-dir", type=Path, default=None, help="Opsiyonel web panelinden video yukleme dizini")
    ap.add_argument("--titreme-telafi", choices=["otomatik", "kapali"], default="otomatik",
                    help="Kamera titremesi telafisi (otomatik: yalniz titreme algilaninca devreye girer)")
    ap.add_argument("--arac-aralik", type=int, default=2,
                    help="Arac tespiti her N karede bir (aradaki karelerde Singer Kalman ilerletir)")
    ap.add_argument("--seri", action="store_true",
                    help="Iki asamali boru hattini kapat (tespit ile ongoru/cizim ayni is parcaciginda)")
    ap.add_argument("--hayalet-max", type=int, default=5,
                    help="Kalabalikta tam hayalet (siluet) cizilecek en fazla kisi (kameraya en yakinlar; 0=sinirsiz). "
                         "Ongoru, TTC ve ayak yon cizgisi herkes icindir. Kartta 12 yayada siluet kurulum + "
                         "harmanlama ~33 ms/kare tutuyordu.")
    ap.add_argument("--ongoru-butce", type=int, default=3,
                    help="Bir tam karede tam ongorusu yeniden hesaplanacak en fazla yaya (onbellegi en eski olanlar "
                         "once; yeni yayalar her zaman hesaplanir). Digerleri kaydirilmis onbellegi kullanir. 0=sinirsiz.")
    ap.add_argument("--ml-aralik", type=int, default=2,
                    help="4'ten fazla yayada DCT-MLP her yaya icin kac karede bir calissin (1=her kare)")
    ap.add_argument("--cv-is-parcacigi", type=int, default=-1,
                    help="OpenCV is parcacigi sayisi (-1 = OpenCV varsayilani; boru hattiyla cekismeyi azaltmak icin 1-2)")
    ap.add_argument("--max-kare", type=int, default=0, help="Test icin: bu kadar kareden sonra dur (0=sinirsiz)")
    ap.add_argument("--arac-kapali", action="store_true",
                    help="Arac tespitini tamamen kapat (model yuklenmez; TTC uyarisi uretilmez, yalniz yaya ongorusu)")
    ap.add_argument("--c7x-cekirdek", default="1,2",
                    help="Tespit icin kullanilacak C7x cekirdekleri (TIDL core_number). '1,2': her cekirdekte bir "
                         "poz(+arac) oturumu, kareler sirayla dagitilir (~2x verim). '1': tek cekirdek (eski davranis).")
    ap.add_argument("--panel-genislik", type=int, default=640,
                    help="Web panelinde islenen kare genisligi (daha genis kareler kucultulur). 640: poz girdisiyle "
                         "ayni genislik, letterbox kucultme gerektirmez.")
    ap.add_argument("--tespit-aralik", type=int, default=1,
                    help="Poz (+arac) tespiti, takip ve ongoru kac video karesinde bir calissin. Ara karelerde son "
                         "cizim Kalman kok hiziyla kaydirilip yeni kareye cizilir (gecmise uydurma eklem girmez). "
                         "Cikis FPS'i artar; tespit/ongoru hizi = video fps / bu deger. 1 = her kare.")
    ap.add_argument("--ongoru-aralik", type=int, default=2,
                    help="Her yayanin tam ongorusu kac karede bir hesaplansin (arada kaydirilir). 1 = her karede.")
    ap.add_argument("--cizim-ertele", choices=["acik", "kapali"], default="kapali",
                    help="Panel yayininda cv2 cizimlerini (hayalet harmanlama, arac, HUD) yayin is parcacigina ertele. "
                         "Kartta olculdu: acik iken yayin is parcacigi yetismeyip kare atliyor (teslim ~23 FPS, "
                         "kapali ~30 FPS); bu yuzden varsayilan kapali.")
    ap.add_argument("--gil-aralik-ms", type=float, default=0.0,
                    help="Python GIL degistirme araligi (ms; 0 = Python varsayilani 5 ms). Okuyucu, tespit ve "
                         "yayin is parcaciklari cogunlukla C (cv2/ORT) icinde calisir; kisa aralik onlarin GIL "
                         "bekleme gecikmesini azaltir.")
    ap.add_argument("--ongoru-cpu", action="store_true",
                    help="DCT-MLP ongoru modelini CPU'da (FP32) calistir; C7x tamamen tespite kalir.")
    ap.add_argument("--gizlilik", choices=["acik", "kapali"], default="acik",
                    help="Ciktida yuzleri (poz bas eklemlerinden) ve plakalari (arac kutusunun alt bandi) "
                         "piksellestir. Ek model yok; arac tespiti kapaliysa plaka gizlenmez. Rizanin yerini tutmaz.")
    args = ap.parse_args()
    globals()["GIZLILIK"] = args.gizlilik == "acik"
    globals()["HAYALET_MAX"] = max(0, int(args.hayalet_max))
    globals()["ML_ARALIK"] = max(1, int(args.ml_aralik))
    globals()["ONGORU_ARALIK"] = max(1, int(args.ongoru_aralik))
    globals()["ONGORU_BUTCE"] = max(0, int(args.ongoru_butce))
    if args.gil_aralik_ms > 0:
        import sys as _sys
        _sys.setswitchinterval(float(args.gil_aralik_ms) / 1000.0)
    if args.cv_is_parcacigi >= 0:
        cv2.setNumThreads(int(args.cv_is_parcacigi))
    args.arac_aralik = max(1, int(args.arac_aralik))

    def _yeni_kamera() -> Optional[KameraHareketi]:
        return KameraHareketi(izleme_aralik=3) if args.titreme_telafi == "otomatik" else None

    headless = args.headless or args.web_port > 0

    ongorucu = PozOngorucu(
        onnx_yolu=args.model_dir / "simlpe_2d.onnx",
        tidl_dizin=args.model_dir / "simlpe_2d_tidl",
        kalibrasyon_yolu=args.model_dir / "kalibrasyon.json",
        cpu_only=args.cpu or args.ongoru_cpu,
        fps=args.fps,
        cpu_is_parcacigi=1 if args.ongoru_cpu else None,
    )
    takipci = CokluTakipci(pencere=IZ_PENCERE, iou_esigi=0.18)
    guvenlik = GuvenlikMotoru(fps=TAHMIN_FPS)  # ongoru ufuklari 20 Hz adimlarla

    panel: Optional[WebPanelSunucu] = None
    if args.web_port > 0:
        panel = WebPanelSunucu(host=args.web_host, port=args.web_port, yukleme_dizini=args.yukleme_dir)
        panel.baslat()
        print(
            f"[AzizVision] Web paneli acik: http://{args.web_host}:{panel.gercek_port}/ "
            f"(akış: /stream.mjpg, telemetri: /api/durum)",
            flush=True,
        )

    yazici: Optional[cv2.VideoWriter] = None
    kare_no = 0
    hedef_sure = 1.0 / max(args.fps, 1.0)

    try:
        if args.test_seti is not None:
            _sigterm_yakala()  # ongorucu (simlpe_2d) oturumu yukarida olusturuldu
            for kare, poz_list, arac_list, kaynak_etiketi, yeni_dizi in _test_seti_akisi(
                args.test_seti, dongu=args.dongu
            ):
                if yeni_dizi:
                    takipci = CokluTakipci(pencere=IZ_PENCERE, iou_esigi=0.18)
                    kare_no = 0
                t0 = time.perf_counter()
                kare, durum = _hud_ve_panel_isle(
                    kare,
                    kare_no,
                    kare_no / args.fps,
                    poz_list,
                    arac_list,
                    takipci,
                    ongorucu,
                    guvenlik,
                    args.fps,
                    kaynak_etiketi,
                    t0,
                )
                if panel is not None:
                    panel.guncelle(kare, durum)
                if args.cikti is not None:
                    if yazici is None:
                        h, w = kare.shape[:2]
                        yazici = cv2.VideoWriter(str(args.cikti), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (w, h))
                    yazici.write(kare)
                if not headless:
                    cv2.imshow("AzizVision — Proaktif TTC", kare)
                    if cv2.waitKey(1) & 0xFF == 27:
                        break
                if panel is not None:
                    kalan = hedef_sure - (time.perf_counter() - t0)
                    if kalan > 0:
                        time.sleep(kalan)
                kare_no += 1
        else:
            # Her C7x cekirdegi icin bir poz (+arac) oturumu. Kareler cekirdeklere sirayla dagitilir;
            # boylece iki C7x paralel calisir. Ikinci cekirdek acilamazsa tek cekirdekle devam edilir.
            istenen = [] if args.cpu else [int(c) for c in str(args.c7x_cekirdek).split(",") if c.strip()]
            tespit_birimleri: List[Tuple[PozMotoru, Optional[AracMotoru], threading.Lock]] = []
            for cek in (istenen or [None]):
                pm = PozMotoru(
                    onnx_yolu=args.model_dir / "yolox_s_pose_640.onnx",
                    tidl_dizin=args.model_dir / "yolox_pose_tidl",
                    cpu_only=args.cpu,
                    c7x_cekirdek=cek if len(istenen) > 1 else None,
                )
                if cek is not None and tespit_birimleri and pm.aktif_saglayici != "TIDLExecutionProvider":
                    print(f"[AzizVision] C7x cekirdek {cek} acilamadi; tek cekirdekle devam", flush=True)
                    break
                am = None if args.arac_kapali else AracMotoru(
                    onnx_yolu=args.model_dir / "yolox_nano_veh_416.onnx",
                    tidl_dizin=args.model_dir / "yolox_veh_tidl",
                    cpu_only=args.cpu,
                    c7x_cekirdek=cek if len(istenen) > 1 else None,
                )
                tespit_birimleri.append((pm, am, threading.Lock()))
            poz_motor, arac_motor, _ = tespit_birimleri[0]
            print(f"[AzizVision] tespit birimi (C7x cekirdegi) sayisi: {len(tespit_birimleri)}", flush=True)
            n_tidl = sum(1 for b in tespit_birimleri if b[0].aktif_saglayici == "TIDLExecutionProvider")
            globals()["TESPIT_SAGLAYICI"] = poz_motor.aktif_saglayici
            globals()["HUD_SAGLAYICI"] = f"TIDL C7x x{n_tidl}" if n_tidl else poz_motor.aktif_saglayici
            _sigterm_yakala()
            # cikarim_kilidi: C7x tespit modelleri; ongoru_kilidi: takip/ongoru/cizim. Web istemci yolu
            # ikisini de (sirayla) alir; video yolu boru hattinda tespit ile ongoruyu ayri tutar.
            cikarim_kilidi = tespit_birimleri[0][2]  # web istemci yolu ilk birimi video hattiyla paylasir
            ongoru_kilidi = threading.RLock()
            if panel is not None:
                istemciler: Dict[str, Dict[str, object]] = {}

                def _istemci_kare_isle(istemci_id: str, bgr: np.ndarray) -> Tuple[np.ndarray, Dict[str, object]]:
                    simdi = time.perf_counter()
                    if bgr.shape[1] > 640:
                        olcek = 640.0 / float(bgr.shape[1])
                        bgr = cv2.resize(
                            bgr,
                            (640, max(2, int(round(bgr.shape[0] * olcek)))),
                            interpolation=cv2.INTER_AREA,
                        )
                    with cikarim_kilidi:
                        # 60 sn bos kalan istemcileri temizle
                        for k_id in [k for k, v in istemciler.items() if (simdi - float(v["son_t"])) > 60.0]:
                            istemciler.pop(k_id, None)
                        st = istemciler.get(istemci_id)
                        if st is None:
                            st = {
                                "takipci": CokluTakipci(pencere=IZ_PENCERE, iou_esigi=0.18),
                                "kare_no": 0,
                                "bas_t": simdi,
                                "son_t": simdi,
                                "fps": 10.0,
                                "kamera": _yeni_kamera(),
                            }
                            istemciler[istemci_id] = st
                        dt = max(simdi - float(st["son_t"]), 1e-3)
                        st["son_t"] = simdi
                        anlik_fps = float(np.clip(1.0 / dt, 4.0, 30.0))
                        st["fps"] = 0.3 * anlik_fps + 0.7 * float(st["fps"])
                        k_no = int(st["kare_no"])
                        t0_c = time.perf_counter()
                        with ongoru_kilidi:
                            pozlar_c = poz_motor.tespit_et(bgr)
                            araclar_c = (arac_motor.tespit_et(bgr)
                                         if arac_motor is not None and k_no % args.arac_aralik == 0 else None)
                            out_kare, out_durum = _hud_ve_panel_isle(
                                bgr,
                                k_no,
                                simdi - float(st["bas_t"]),
                                [(p.bbox, p.eklemler, p.eklem_guven) for p in pozlar_c],
                                None if araclar_c is None else [(a.bbox, a.sinif_adi) for a in araclar_c],
                                st["takipci"],
                                ongorucu,
                                guvenlik,
                                float(st["fps"]),
                                "canli-kamera",
                                t0_c,
                                kamera=st["kamera"],
                                arac_aralik=args.arac_aralik,
                            )
                        st["kare_no"] = k_no + 1
                        return out_kare, out_durum

                panel.kare_isleyici_ayarla(_istemci_kare_isle)
            kaynak: object = int(args.kaynak) if args.kaynak.isdigit() else args.kaynak
            if isinstance(kaynak, int):
                cap, kaynak = _kamera_ac(kaynak)
                if cap is None:
                    raise RuntimeError(f"Kamera acilamadi: {args.kaynak} (kare veren V4L2 kamera bulunamadi; "
                                       f"USB kamera takili mi?)")
            else:
                cap = cv2.VideoCapture(kaynak)
                if not cap.isOpened():
                    raise RuntimeError(f"Video kaynagi acilamadi: {args.kaynak}")
            aktif_kaynak_adi = Path(args.kaynak).name if not isinstance(kaynak, int) else f"kamera:{kaynak}"
            if isinstance(kaynak, int) and panel is not None:
                # USB kamerada islenecek boyutu dogrudan iste: buyuk kare cozme + kucultme maliyeti olmasin
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.panel_genislik)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(round(args.panel_genislik * 0.75)))
            vid_fps = float(cap.get(cv2.CAP_PROP_FPS) or args.fps)
            if vid_fps < 5.0 or vid_fps > 120.0:
                vid_fps = float(args.fps)
            kamera = _yeni_kamera()

            def _tespit(k_bgr: np.ndarray, k_no: int):
                """C7x asamasi: poz + (her arac_aralik karede bir) arac tespiti.
                Kare, k_no'ya gore bir C7x cekirdegine (tespit birimine) atanir."""
                n_b = len(tespit_birimleri)
                if tespit_aralik > 1:
                    # Seyrek tespitte arac her tespit karesinde calisir; tespit kareleri birimlere sirayla gider.
                    indeks = (k_no // tespit_aralik) % n_b
                else:
                    # Arac tespiti arac_aralik karede bir calisir. arac_aralik birim sayisinin kati ise duz
                    # k_no % n_b hep ayni birime arac yukler (olculdu: bir cekirdek ~101 ms, digeri ~74 ms);
                    # kaydirilmis atama arac karelerini birimler arasinda sirayla dagitir.
                    indeks = (k_no + k_no // arac_aralik) % n_b if arac_aralik % n_b == 0 else k_no % n_b
                pm, am, kilit = tespit_birimleri[indeks]
                with kilit:
                    pz = pm.tespit_et(k_bgr)
                    ar = am.tespit_et(k_bgr) if am is not None and k_no % arac_aralik == 0 else None
                return pz, ar

            # Boru hatti: C7x cekirdekleri sonraki karelerin tespitini paralel yaparken CPU en eski
            # karenin takip + ongoru + cizimini yapar. Kuyruk derinligi = tespit birimi sayisi; sonuclar
            # kare sirasiyla tuketilir (takipci sirali kare bekler).
            tespit_aralik = max(1, int(args.tespit_aralik))
            # Seyrek tespitte arac her tespit karesinde (tespit_aralik video karesinde bir) calisir.
            arac_aralik = tespit_aralik if tespit_aralik > 1 else args.arac_aralik
            # Kuyrukta tespit birimi kadar tespit isi ucusta olabilsin (ara kareler de kuyrukta bekler)
            derinlik = len(tespit_birimleri) * tespit_aralik
            havuz = None if args.seri else ThreadPoolExecutor(max_workers=len(tespit_birimleri),
                                                              thread_name_prefix="tespit")
            bekleyenler: "deque" = deque()  # (kare, kare_no, etkin_fps, gelecek_tespit)
            son_cikis_t = time.perf_counter()
            cikis_zamanlari: "deque" = deque(maxlen=30)  # HUD/panel FPS = son 30 karenin cikis verimi
            fps_guncel_t: List = [0.0, None]  # [son guncelleme zamani, gosterilen FPS]
            yayin = ArkaPlanYayin(panel) if panel is not None else None

            def _sifirla() -> None:
                nonlocal takipci, kare_no, kamera
                takipci = CokluTakipci(pencere=IZ_PENCERE, iou_esigi=0.18)
                kamera = _yeni_kamera()
                kare_no = 0
                for b in bekleyenler:  # yarim kalan tespitleri bekle (C7x oturumu yarida kesilmesin)
                    if havuz is not None and b[3] is not None:
                        b[3].result()
                bekleyenler.clear()

            def _adim_hesapla() -> int:
                return 2 if (args.cpu and panel is not None and not isinstance(kaynak, int) and vid_fps >= 24.0) else 1

            adim = _adim_hesapla()
            okuyucu = KareOkuyucu(cap, dongu=args.dongu, genislik=args.panel_genislik if panel is not None else 0,
                                  atla=adim, canli=isinstance(kaynak, int))
            try:
                while True:
                    if panel is not None:
                        yeni_vid = panel.bekleyen_video_al()
                        if yeni_vid is not None:
                            yeni_cap = cv2.VideoCapture(str(yeni_vid))
                            if yeni_cap.isOpened():
                                kaynak = str(yeni_vid)
                                aktif_kaynak_adi = yeni_vid.name
                                vid_fps = float(yeni_cap.get(cv2.CAP_PROP_FPS) or args.fps)
                                if vid_fps < 5.0 or vid_fps > 120.0:
                                    vid_fps = float(args.fps)
                                adim = _adim_hesapla()
                                okuyucu.degistir(yeni_cap, adim, canli=False)  # okuyucu "yeni" olayi verince sifirlanir
                    olay, kare = okuyucu.al()
                    if olay in ("sar", "yeni"):
                        _sifirla()
                        continue
                    if olay == "son" or (args.max_kare and kare_no >= args.max_kare):
                        break
                    etkin_fps = vid_fps / float(adim)
                    if kare_no % tespit_aralik == 0:
                        is_ = havuz.submit(_tespit, kare, kare_no) if havuz is not None else _tespit(kare, kare_no)
                    else:
                        is_ = None  # ara kare: tespit/takip/ongoru yok, son cizim kaydirilir
                    simdiki = (kare, kare_no, etkin_fps, is_)
                    kare_no += 1
                    if havuz is not None:
                        bekleyenler.append(simdiki)
                        if len(bekleyenler) <= derinlik:
                            continue  # boru hatti doluyor
                        onceki = bekleyenler.popleft()
                    else:
                        onceki = simdiki
                    o_kare, o_no, o_fps, o_is = onceki
                    cikis_zamanlari.append(time.perf_counter())
                    if len(cikis_zamanlari) >= 5 and cikis_zamanlari[-1] - fps_guncel_t[0] >= 0.5:
                        # Gosterilen FPS saniyede 2 kez guncellenir (okunakli; HUD seridi onbellekten gelir)
                        fps_guncel_t[0] = cikis_zamanlari[-1]
                        fps_guncel_t[1] = ((len(cikis_zamanlari) - 1)
                                           / max(cikis_zamanlari[-1] - cikis_zamanlari[0], 1e-3))
                    cikis_fps = fps_guncel_t[1]
                    if yayin is not None and yayin.gosterim_fps is not None:
                        cikis_fps = yayin.gosterim_fps  # HUD = telemetri = izleyiciye teslim edilen kare hizi
                    # Panel yayini varsa (kayit/pencere yoksa) cv2 cizimleri yayin is parcacigina ertelenir
                    ertelenen = ([] if (yayin is not None and args.cikti is None and headless
                                        and args.cizim_ertele == "acik") else None)
                    if o_is is None:
                        with ongoru_kilidi:
                            o_kare, durum = _ara_kare_isle(o_kare, o_no, takipci, son_cikis_t, aktif_kaynak_adi,
                                                           cikis_fps=cikis_fps, ertelenen=ertelenen)
                    else:
                        pozlar, araclar = o_is.result() if havuz is not None else o_is
                        with ongoru_kilidi:
                            o_kare, durum = _hud_ve_panel_isle(
                                o_kare,
                                o_no,
                                o_no / max(o_fps, 1.0),
                                [(p.bbox, p.eklemler, p.eklem_guven) for p in pozlar],
                                None if araclar is None else [(a.bbox, a.sinif_adi) for a in araclar],
                                takipci,
                                ongorucu,
                                guvenlik,
                                o_fps / float(tespit_aralik),  # ongoru, izlerin ornekleme (tespit) hizinda
                                aktif_kaynak_adi,
                                son_cikis_t,  # HUD FPS = cikis verimi (boru hattinda gecikme degil)
                                kamera=kamera,
                                arac_aralik=arac_aralik,
                                kare_adim=tespit_aralik,
                                cikis_fps=cikis_fps,
                                ertelenen=ertelenen,
                            )
                    son_cikis_t = time.perf_counter()
                    if yayin is not None:
                        yayin.guncelle(o_kare, durum, ertelenen)
                    if args.cikti is not None:
                        if yazici is None:
                            h, w = o_kare.shape[:2]
                            yazici = cv2.VideoWriter(str(args.cikti), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (w, h))
                        yazici.write(o_kare)
                    if not headless:
                        cv2.imshow("AzizVision — Proaktif TTC", o_kare)
                        if cv2.waitKey(1) & 0xFF == 27:
                            break
            finally:
                if yayin is not None:
                    yayin.durdur()
                if havuz is not None:
                    havuz.shutdown(wait=True)
                okuyucu.durdur()
    except KeyboardInterrupt:
        pass
    finally:
        if panel is not None:
            panel.durdur()
        if yazici is not None:
            yazici.release()
        if not headless:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
