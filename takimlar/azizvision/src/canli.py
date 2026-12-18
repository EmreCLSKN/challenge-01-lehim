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
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import cv2
import numpy as np

from arac_motoru import AracMotoru
from guvenlik import GuvenlikMotoru
from kamera_hareketi import KameraHareketi
from ongoru import COCO_KEMIKLER, PozOngorucu, makul_gelecek
from poz_motoru import PozMotoru
from takipci import CokluTakipci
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
# Soluk +0.5 s hayalet katmani en fazla bu kadar kiside cizilir (+1.0 s hayalet herkese cizilir).
SOLUK_HAYALET_MAX = 6
ML_KALABALIK = 4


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
        self.sayi += 1

    def uygula(self, kare: np.ndarray) -> None:
        if self.M is None or self.sayi == 0:
            return
        x1, y1 = max(0, self.kutu[0] - 4), max(0, self.kutu[1] - 4)
        x2, y2 = min(self.w, self.kutu[2] + 4), min(self.h, self.kutu[3] + 4)
        if x2 - x1 < 2 or y2 - y1 < 2:
            return
        m = cv2.GaussianBlur(self.M[y1:y2, x1:x2], (5, 5), 0)
        G = self.G[y1:y2, x1:x2]
        ton = _ton_tuvali(self.h, self.w, self.ton_bgr)[: y2 - y1, : x2 - x1]
        hayalet = cv2.addWeighted(G, 0.62, ton, 0.38, 0.0)
        hedef = kare[y1:y2, x1:x2]
        w_ic = m.astype(np.float32) * (1.0 / 255.0)
        karisim = cv2.blendLinear(hayalet, hedef, w_ic, 1.0 - w_ic)
        # Dis hale: kenar yogunlugu alfa ile olceklidir; eski ``min(alpha * 1.35, 0.85)`` agirligi
        kenar = cv2.subtract(cv2.dilate(m, np.ones((3, 3), np.uint8), iterations=1), m)
        w_kenar = np.minimum(kenar.astype(np.float32) * (1.35 / 255.0), 0.85)
        kare[y1:y2, x1:x2] = cv2.blendLinear(ton, karisim, w_kenar, 1.0 - w_kenar)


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
) -> Tuple[np.ndarray, Dict[str, object]]:
    """arac_list None ise bu karede arac tespiti calistirilmamistir (``arac_aralik`` > 1)."""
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

    ham_kare = kare.copy()
    katman = HayaletKatmani(ham_kare)
    hayalet_isleri: List[Tuple[np.ndarray, np.ndarray, np.ndarray, float]] = []
    yaya_ong = {}
    aktif_yaya = 0
    dt_kare = 1.0 / max(fps, 1.0)
    ufuk_05s_idx = min(max(int(round(0.5 * fps)) - 1, 0), ongorucu.N - 1)
    ufuk_1s_idx = min(max(int(round(fps)) - 1, 1), ongorucu.N - 1)

    # 1. gecis: aktif izleri ve gecmislerini topla; tum yayalar tek toplu ongoru cagrisinda
    #    islenir (Kalman/medyan/kemik projeksiyonu kisi ekseninde vektorize).
    adaylar = []
    for yid, iz in y_izler.items():
        kayip = kare_no - iz.son_gorulme
        if kayip > 3:
            iz.yumusak_alfa = 0.0
            continue
        if kayip == 0:
            aktif_yaya += 1
        if len(iz.poz_tampon) >= 5:
            adaylar.append((yid, iz, kayip, iz.gecmis_dizi() if iz.hazir_mi else iz.gecmis_dizi_doldur()))
    # Kalabalikta DCT-MLP (C7x) her yaya icin ML_ARALIK karede bir calisir; arada onceki karenin
    # lokal ongorusu bir adim kaydirilarak kullanilir. Kalman kok ongorusu ve TTC her karede calisir.
    onbellek = None
    if ML_ARALIK > 1 and len(adaylar) > ML_KALABALIK:
        onbellek = [
            a[1].ml_onbellek if (a[1].ml_onbellek is not None and (kare_no + a[0]) % ML_ARALIK != 0) else None
            for a in adaylar
        ]
    toplu_sonuc = ongorucu.ongor_toplu([a[3] for a in adaylar], fps=fps, ml_onbellek=onbellek)
    for a, lok in zip(adaylar, ongorucu.son_lokal_ml):
        a[1].ml_onbellek = np.concatenate([lok[1:], lok[-1:]], axis=0)  # bir sonraki kareye kaydir

    # Tam hayalet yalniz en buyuk HAYALET_MAX kisiye (CPU cizim maliyeti kisi sayisiyla buyumesin)
    if HAYALET_MAX > 0 and len(adaylar) > HAYALET_MAX:
        def _boy(iz) -> float:
            p = iz.poz_tampon[-1]
            return float(np.linalg.norm(0.5 * (p[5] + p[6]) - 0.5 * (p[11] + p[12])))
        hayalet_izin = {a[0] for a in sorted(adaylar, key=lambda a: _boy(a[1]), reverse=True)[:HAYALET_MAX]}
    else:
        hayalet_izin = None

    for (yid, iz, kayip, _), (gel_poz, bel) in zip(adaylar, toplu_sonuc):
        mevcut_poz = iz.poz_tampon[-1]
        # 1-3 karelik kisa tespit kacirmasinda konumu Singer Kalman ile yumusak surdur (flicker yok)
        if kayip > 0:
            (cx, cy), _ = iz.kok_filtre.ongor(kayip * dt_kare)
            eski_kok = 0.5 * (mevcut_poz[11] + mevcut_poz[12])
            mevcut_poz = mevcut_poz + (np.array([cx, cy], dtype=np.float32) - eski_kok)
        # Kisa gecmiste (5..19 kare) canli Singer Kalman hizini koru
        if not iz.hazir_mi:
            dts = (np.arange(ongorucu.N) + 1 + kayip) * dt_kare
            kok_kf = iz.kok_filtre.konum_dizi(dts).astype(np.float32)  # (N, 2)
            gel_kok = 0.5 * (gel_poz[:, 11] + gel_poz[:, 12])  # (N, 2)
            gel_poz = gel_poz + (kok_kf - gel_kok)[:, None, :]
        # Gorsel emniyet: kok hizi <= 4 govde/sn, iskelet boyu simdikinin x0.8..x1.25'i
        olcek_g = float(np.median([_govde_boyu(x) for x in list(iz.poz_tampon)[-5:]]))
        gel_poz = makul_gelecek(gel_poz, mevcut_poz, dt_kare, olcek_g)

        # Zamansal EMA yumusatma: kareler arasi hayalet sicramasini/titremesini bastirir
        if iz.yumusak_gel_poz is None or iz.yumusak_gel_poz.shape != gel_poz.shape:
            iz.yumusak_gel_poz = gel_poz.copy()
        else:
            iz.yumusak_gel_poz = 0.28 * gel_poz + 0.72 * iz.yumusak_gel_poz
        gel_ciz = iz.yumusak_gel_poz
        yaya_ong[yid] = (gel_ciz, bel)

        # Yumusak belirme/sonme alfasi (ani belirip kaybolma yok)
        hedef_alfa = 1.0 if kayip == 0 else max(0.25, 1.0 - 0.25 * kayip)
        iz.yumusak_alfa = 0.25 * hedef_alfa + 0.75 * iz.yumusak_alfa if iz.yumusak_alfa > 0.0 else 0.25 * hedef_alfa
        a_carpan = float(np.clip(iz.yumusak_alfa, 0.0, 1.0))

        # Kisinin kendi goruntusunden yari seffaf hayalet/halusinasyon (+0.5s iz + +1.0s ana hayalet)
        ayak_mevcut = 0.5 * (mevcut_poz[15] + mevcut_poz[16])
        ayak_1s = 0.5 * (gel_ciz[ufuk_1s_idx, 15] + gel_ciz[ufuk_1s_idx, 16])
        if float(np.linalg.norm(ayak_1s - ayak_mevcut)) >= 6.0:
            p_m = (int(round(ayak_mevcut[0])), int(round(ayak_mevcut[1])))
            p_g = (int(round(ayak_1s[0])), int(round(ayak_1s[1])))
            cv2.line(kare, p_m, p_g, (70, 240, 110), 2, cv2.LINE_AA)
            cv2.circle(kare, p_g, 4, (70, 240, 110), -1, cv2.LINE_AA)

        # Kadraj kenarinda kesik ya da cok eklemi guvensiz vucutta siluet ongorusu guvenilmez:
        # yalniz yon cizgisi kalir (hayalet "yukari uzama"/cubuk bozulmasinin yarisi buradan).
        kh, kw = kare.shape[:2]
        kesik = (float(mevcut_poz[:, 0].min()) < 4 or float(mevcut_poz[:, 0].max()) > kw - 4
                 or float(mevcut_poz[:, 1].max()) > kh - 4)
        guvensiz = len(iz.guven_tampon) > 0 and int((iz.guven_tampon[-1] < 0.30).sum()) >= 6
        if (hayalet_izin is None or yid in hayalet_izin) and not kesik and not guvensiz:
            hayalet_isleri.append((mevcut_poz, gel_ciz[ufuk_05s_idx], gel_ciz[ufuk_1s_idx], a_carpan))

    # Hayaletler tek katmanda: once soluk +0.5 s, sonra belirgin +1.0 s (ustte kalir)
    if len(hayalet_isleri) <= SOLUK_HAYALET_MAX:  # kalabalikta soluk (%20) +0.5 s katmani atlanir
        for mevcut_poz, g05, _, a_carpan in hayalet_isleri:
            katman.ekle(mevcut_poz, g05, alpha=0.20 * a_carpan)
    for mevcut_poz, _, g10, a_carpan in hayalet_isleri:
        katman.ekle(mevcut_poz, g10, alpha=0.52 * a_carpan)
    katman.uygula(kare)

    arac_fn = {}
    aktif_arac = 0
    for aid, aiz in a_izler.items():
        a_kayip = kare_no - aiz.son_gorulme
        if a_kayip > arac_aralik - 1:
            continue
        aktif_arac += 1
        # Arac tespiti atlanan karede kutu Singer Kalman ile simdiki zamana ilerletilir
        a_off = a_kayip * dt_kare
        if a_kayip > 0:
            mevcut_kutu, _ = aiz.gelecek_kutu(a_off)
        else:
            mevcut_kutu = aiz.son_bbox
        x1, y1, x2, y2 = [int(round(v)) for v in mevcut_kutu]
        cv2.rectangle(kare, (x1, y1), (x2, y2), (255, 160, 40), 2)
        arac_fn[aid] = (lambda dt, _a=aiz, _o=a_off: _a.gelecek_kutu(dt + _o))
        (gx1, gy1, gx2, gy2), _ = arac_fn[aid](1.0)
        cv2.arrowedLine(
            kare,
            (int(0.5 * (x1 + x2)), y2),
            (int(0.5 * (gx1 + gx2)), int(gy2)),
            (0, 180, 255),
            2,
        )

    uyarilar = guvenlik.degerlendir(yaya_ong, arac_fn)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    anlik_fps = 1000.0 / max(dt_ms, 0.1)
    durum_etiket = "GUVENLI"
    hud_renk = (60, 235, 80)
    hud_metin = f"AzizVision | {anlik_fps:.1f} FPS | {ongorucu.aktif_saglayici} | GUVENLI"
    ttc_en_yakin: Optional[float] = None

    if uyarilar:
        u = uyarilar[0]
        durum_etiket = u.seviye
        ttc_en_yakin = float(u.ttc_s)
        hud_renk = (40, 40, 240) if u.seviye == "TEHLIKE" else (0, 180, 255)
        hud_metin = f"UYARI [{u.seviye}] TTC: {u.ttc_s:.2f}s (Yaya #{u.yaya_id} - Arac #{u.arac_id})"

    cv2.rectangle(kare, (0, 0), (kare.shape[1], 36), (18, 20, 26), -1)
    cv2.putText(kare, hud_metin, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, hud_renk, 2, cv2.LINE_AA)

    durum = {
        "durum": durum_etiket,
        "fps": round(anlik_fps, 2),
        "gecikme_ms": round(dt_ms, 2),
        "saglayici": ongorucu.aktif_saglayici,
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
    }
    return kare, durum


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
    ap.add_argument("--hayalet-max", type=int, default=0,
                    help="Kalabalikta tam hayalet cizilecek en fazla kisi (en yakinlar; 0=sinirsiz)")
    ap.add_argument("--ml-aralik", type=int, default=2,
                    help="4'ten fazla yayada DCT-MLP her yaya icin kac karede bir calissin (1=her kare)")
    ap.add_argument("--cv-is-parcacigi", type=int, default=-1,
                    help="OpenCV is parcacigi sayisi (-1 = OpenCV varsayilani; boru hattiyla cekismeyi azaltmak icin 1-2)")
    ap.add_argument("--max-kare", type=int, default=0, help="Test icin: bu kadar kareden sonra dur (0=sinirsiz)")
    args = ap.parse_args()
    globals()["HAYALET_MAX"] = max(0, int(args.hayalet_max))
    globals()["ML_ARALIK"] = max(1, int(args.ml_aralik))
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
        cpu_only=args.cpu,
        fps=args.fps,
    )
    takipci = CokluTakipci(pencere=20, iou_esigi=0.18)
    guvenlik = GuvenlikMotoru(fps=args.fps)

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
                    takipci = CokluTakipci(pencere=20, iou_esigi=0.18)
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
            poz_motor = PozMotoru(
                onnx_yolu=args.model_dir / "yolox_s_pose_640.onnx",
                tidl_dizin=args.model_dir / "yolox_pose_tidl",
                cpu_only=args.cpu,
            )
            arac_motor = AracMotoru(
                onnx_yolu=args.model_dir / "yolox_nano_veh_416.onnx",
                tidl_dizin=args.model_dir / "yolox_veh_tidl",
                cpu_only=args.cpu,
            )
            _sigterm_yakala()
            # cikarim_kilidi: C7x tespit modelleri; ongoru_kilidi: takip/ongoru/cizim. Web istemci yolu
            # ikisini de (sirayla) alir; video yolu boru hattinda tespit ile ongoruyu ayri tutar.
            cikarim_kilidi = threading.Lock()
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
                                "takipci": CokluTakipci(pencere=20, iou_esigi=0.18),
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
                            araclar_c = arac_motor.tespit_et(bgr) if k_no % args.arac_aralik == 0 else None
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
            aktif_kaynak_adi = Path(args.kaynak).name if not isinstance(kaynak, int) else f"kamera:{kaynak}"
            cap = cv2.VideoCapture(kaynak)
            if not cap.isOpened():
                raise RuntimeError(f"Video kaynagi acilamadi: {args.kaynak}")
            vid_fps = float(cap.get(cv2.CAP_PROP_FPS) or args.fps)
            if vid_fps < 5.0 or vid_fps > 120.0:
                vid_fps = float(args.fps)
            kamera = _yeni_kamera()

            def _tespit(k_bgr: np.ndarray, k_no: int):
                """C7x asamasi: poz + (her arac_aralik karede bir) arac tespiti."""
                with cikarim_kilidi:
                    pz = poz_motor.tespit_et(k_bgr)
                    ar = arac_motor.tespit_et(k_bgr) if k_no % args.arac_aralik == 0 else None
                return pz, ar

            # Iki asamali boru hatti: C7x sonraki karenin tespitini yaparken CPU bu karenin
            # takip + ongoru + cizimini yapar (verim ~max(asama) olur, toplam yerine).
            havuz = None if args.seri else ThreadPoolExecutor(max_workers=1, thread_name_prefix="tespit")
            bekleyen = None  # (kare, kare_no, etkin_fps, gelecek_tespit)
            son_cikis_t = time.perf_counter()

            def _sifirla() -> None:
                nonlocal takipci, kare_no, bekleyen, kamera
                takipci = CokluTakipci(pencere=20, iou_esigi=0.18)
                kamera = _yeni_kamera()
                kare_no = 0
                bekleyen = None

            try:
                while True:
                    if panel is not None:
                        yeni_vid = panel.bekleyen_video_al()
                        if yeni_vid is not None:
                            yeni_cap = cv2.VideoCapture(str(yeni_vid))
                            if yeni_cap.isOpened():
                                cap.release()
                                cap = yeni_cap
                                kaynak = str(yeni_vid)
                                aktif_kaynak_adi = yeni_vid.name
                                vid_fps = float(cap.get(cv2.CAP_PROP_FPS) or args.fps)
                                if vid_fps < 5.0 or vid_fps > 120.0:
                                    vid_fps = float(args.fps)
                                _sifirla()
                    adim = 2 if (args.cpu and panel is not None and not isinstance(kaynak, int) and vid_fps >= 24.0) else 1
                    ok, kare = cap.read()
                    if args.max_kare and kare_no >= args.max_kare:
                        ok = False
                    if ok and adim > 1:
                        cap.grab()
                    if not ok:
                        if args.dongu and not isinstance(kaynak, int):
                            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                            _sifirla()
                            continue
                        break
                    if panel is not None and kare.shape[1] > 720:
                        olcek = 720.0 / float(kare.shape[1])
                        kare = cv2.resize(
                            kare,
                            (720, max(2, int(round(kare.shape[0] * olcek)))),
                            interpolation=cv2.INTER_AREA,
                        )
                    etkin_fps = vid_fps / float(adim)
                    is_ = havuz.submit(_tespit, kare, kare_no) if havuz is not None else _tespit(kare, kare_no)
                    simdiki = (kare, kare_no, etkin_fps, is_)
                    kare_no += 1
                    if havuz is not None:
                        onceki, bekleyen = bekleyen, simdiki
                        if onceki is None:
                            continue  # boru hatti doluyor
                    else:
                        onceki = simdiki
                    o_kare, o_no, o_fps, o_is = onceki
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
                            o_fps,
                            aktif_kaynak_adi,
                            son_cikis_t,  # HUD FPS = cikis verimi (boru hattinda gecikme degil)
                            kamera=kamera,
                            arac_aralik=args.arac_aralik,
                        )
                    son_cikis_t = time.perf_counter()
                    if panel is not None:
                        panel.guncelle(o_kare, durum)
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
                if havuz is not None:
                    havuz.shutdown(wait=True)
                cap.release()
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
