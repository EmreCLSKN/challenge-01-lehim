"""Coklu yaya ve arac takipci (IoU eslestirme + T=20 kayan pencere tamponu)."""

from __future__ import annotations

import bisect
import math
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ongoru import SingerKalman2D


def _afin(M: np.ndarray, p: np.ndarray) -> np.ndarray:
    """(..., 2) noktalara 2x3 afin donusum (kamera hareketi telafisi)."""
    p = np.asarray(p, dtype=np.float32)
    return (p @ M[:, :2].T.astype(np.float32) + M[:, 2].astype(np.float32)).astype(np.float32)


def _kutu_afin(M: np.ndarray, k: Tuple[float, float, float, float]) -> Tuple[float, float, float, float]:
    kose = _afin(M, np.array([[k[0], k[1]], [k[2], k[1]], [k[0], k[3]], [k[2], k[3]]], dtype=np.float32))
    return (float(kose[:, 0].min()), float(kose[:, 1].min()), float(kose[:, 0].max()), float(kose[:, 1].max()))


def kutu_iou(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    kes = iw * ih
    if kes <= 0.0:
        return 0.0
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ab = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return kes / max(aa + ab - kes, 1e-6)


# gecmis_yeniden: zaman damgalari -> (indis, agirlik) onbellegi (ayni karelerde gorulen yayalar paylasir)
_YENIDEN_ONBELLEK: Dict[Tuple[Tuple[float, ...], int, float], Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}


def _yeniden_agirlik(z: Tuple[float, ...], T: int, hz: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """``z`` zaman damgali ornekten son (T-1)/hz s'yi ``hz``'de dogrusal ara degerle almak icin (i_d, i_s, w_d, w_t).

    Ayni tespit karelerinde gorulen yayalarin zaman damgalari aynidir: sonuc onbellekte paylasilir."""
    anahtar = (z, int(T), float(hz))
    iw = _YENIDEN_ONBELLEK.get(anahtar)
    if iw is None:
        # T hedef zamanin indis/agirligi Python'da (searchsorted(side='right') ile ayni aritmetik)
        son, hzf, ust = z[-1], float(hz), len(z) - 2
        iler, wler = [], []
        for k in range(T):
            h = son - (T - 1 - k) / hzf
            i = min(max(bisect.bisect_right(z, h) - 1, 0), ust)
            iler.append(i)
            wler.append(min(max((h - z[i]) / max(z[i + 1] - z[i], 1e-9), 0.0), 1.0))
        i_d = np.asarray(iler, dtype=np.int64)
        w_d = np.asarray(wler, dtype=np.float32)[:, None, None]
        iw = (i_d, i_d + 1, w_d, (1.0 - w_d).astype(np.float32))
        if len(_YENIDEN_ONBELLEK) > 256:
            _YENIDEN_ONBELLEK.clear()
        _YENIDEN_ONBELLEK[anahtar] = iw
    return iw


def gecmis_yeniden_toplu(izler: Sequence["YayaIzi"], T: int = 20, hz: float = 20.0) -> np.ndarray:
    """Birden cok iz icin ``YayaIzi.gecmis_yeniden``: (B, T, 17, 2); her satir tekil cagriyla bit bit ayni.

    Ayni zaman damgali (ayni tespit karelerinde gorulen) izler tek dizide harmanlanir. Kartta ana is
    parcacigindaki her kucuk numpy cagrisi GIL beklemesiyle pahaliya (gercek videoda tekil cagri ~1.5 ms)
    geliyordu; kisi basina ~7 cagri yerine grup basina ~5 cagri kalir."""
    out = np.empty((len(izler), T, 17, 2), dtype=np.float32)
    gruplar: Dict[Tuple[float, ...], List[Tuple[int, List[np.ndarray]]]] = {}
    hzf = float(hz)
    for j, iz in enumerate(izler):
        zl = list(iz.zaman_tampon)
        if len(zl) == 1:
            out[j] = iz.poz_tampon[-1]
            continue
        bas_t = zl[-1] - (T - 1) / hzf
        i0 = len(zl) - 1
        while i0 > 0 and zl[i0] > bas_t:
            i0 -= 1
        pozlar = list(iz.poz_tampon)[i0:]
        if len(pozlar) == 1:
            out[j] = pozlar[0]
            continue
        gruplar.setdefault(tuple(zl[i0:]), []).append((j, pozlar))
    for z, uyeler in gruplar.items():
        i_d, i_s, w_d, w_t = _yeniden_agirlik(z, T, hzf)
        P = np.stack([p for _, pozlar in uyeler for p in pozlar])
        if P.dtype != np.float32:
            P = P.astype(np.float32)
        P = P.reshape(len(uyeler), len(z), 17, 2)
        R = P[:, i_d] * w_t + P[:, i_s] * w_d
        if len(uyeler) == len(izler):
            return R
        for (j, _), r in zip(uyeler, R):
            out[j] = r
    return out

# Ardisik iki karede kokun en fazla kac govde boyu yer degistirebilecegi (30 FPS'te kosu ~0.2)
SIZINTI_KOK_GOVDE = 0.6
SIZINTI_GOVDE_ORAN = (0.65, 1.55)


def _govde(p: np.ndarray) -> float:
    # Python sayilariyla (kalabalikta her iz icin her karede cagrilir; kucuk numpy cagrilari A53'te pahali)
    (x5, y5), (x6, y6), (x11, y11), (x12, y12) = p[[5, 6, 11, 12]].tolist()
    return math.hypot(0.5 * (x5 + x6) - 0.5 * (x11 + x12), 0.5 * (y5 + y6) - 0.5 * (y11 + y12))


def _sureksizlik(onceki: np.ndarray, yeni: np.ndarray, guven: np.ndarray, bosluk: int = 1) -> bool:
    """Yeni tespit onceki pozdan fiziksel olarak imkansiz uzaktaysa (kok sicramasi/olcek sicramasi) True."""
    if min(guven[[5, 6, 11, 12]].tolist()) < 0.30:
        return False  # govde eklemleri guvensiz: olcum karsilastirilamaz, eski davranis
    g_once = _govde(onceki)
    if g_once < 4.0:
        return False
    g_yeni = _govde(yeni)
    oran = g_yeni / g_once
    if not (SIZINTI_GOVDE_ORAN[0] <= oran <= SIZINTI_GOVDE_ORAN[1]):
        return True
    (yx1, yy1), (yx2, yy2) = yeni[[11, 12]].tolist()
    (ox1, oy1), (ox2, oy2) = onceki[[11, 12]].tolist()
    kayma = math.hypot(0.5 * (yx1 + yx2) - 0.5 * (ox1 + ox2), 0.5 * (yy1 + yy2) - 0.5 * (oy1 + oy2))
    return kayma > SIZINTI_KOK_GOVDE * bosluk * g_once


@dataclass
class YayaIzi:
    iz_id: int
    son_bbox: Tuple[float, float, float, float]
    son_gorulme: int
    pencere_uzunlugu: int = 20
    poz_tampon: Deque[np.ndarray] = field(default_factory=lambda: deque(maxlen=20))
    guven_tampon: Deque[np.ndarray] = field(default_factory=lambda: deque(maxlen=20))
    # Her pozun zaman damgasi (s): gecmis, tespit hizindan bagimsiz olarak 20 Hz'e yeniden orneklenebilsin
    zaman_tampon: Deque[float] = field(default_factory=lambda: deque(maxlen=20))
    kok_filtre: SingerKalman2D = field(default_factory=lambda: SingerKalman2D(alpha=2.2, sigma_a=12.0, r=20.0))
    yumusak_gel_poz: Optional[np.ndarray] = None
    yumusak_alfa: float = 0.0
    # Kalabalikta DCT-MLP her karede calismazsa: onceki karenin lokal ongorusu (bir adim kaydirilmis)
    ml_onbellek: Optional[np.ndarray] = None
    # Canli hatta ongoru her karede hesaplanmazsa: (gelecek_poz (N,17,2), belirsizlik, hesaplandigi kare)
    ongoru_onbellek: Optional[Tuple[np.ndarray, Dict[str, float], int]] = None
    sifirlama_sayisi: int = 0

    def __post_init__(self) -> None:
        self.poz_tampon = deque(maxlen=self.pencere_uzunlugu)
        self.guven_tampon = deque(maxlen=self.pencere_uzunlugu)
        self.zaman_tampon = deque(maxlen=self.pencere_uzunlugu)

    def ekle(self, t: float, kare: int, bbox: Tuple[float, float, float, float], poz: np.ndarray, guven: np.ndarray) -> None:
        bosluk = max(1, min(kare - self.son_gorulme, 4)) if len(self.poz_tampon) > 0 else 1
        self.son_bbox = bbox
        self.son_gorulme = kare
        p = np.asarray(poz, dtype=np.float32).copy()
        g = np.asarray(guven, dtype=np.float32).copy()
        if len(self.poz_tampon) > 0 and _sureksizlik(self.poz_tampon[-1], p, g, bosluk):
            self.sifirla()
        # Eksik/dusuk guvenli eklemleri bir onceki kareden doldur ve hafif EMA ile titremeyi azalt
        # (tek np.where: maskeli atama + maskeli EMA ile ayni sonuc, kalabalikta daha az kucuk numpy cagrisi)
        if len(self.poz_tampon) > 0:
            onceki = self.poz_tampon[-1]
            p = np.where((g < 0.30)[:, None], onceki, 0.65 * p + 0.35 * onceki).astype(np.float32)
        self.poz_tampon.append(p)
        self.guven_tampon.append(g)
        self.zaman_tampon.append(float(t))
        kok = 0.5 * (p[11] + p[12])
        self.kok_filtre.guncelle(t, float(kok[0]), float(kok[1]))

    def sifirla(self) -> None:
        """Iz sureksizligi (kimlik karismasi, yanlis eslesme): eski kisinin gecmisi ongoruye girmesin."""
        self.poz_tampon.clear()
        self.guven_tampon.clear()
        self.zaman_tampon.clear()
        self.kok_filtre = SingerKalman2D(alpha=self.kok_filtre.alpha, sigma_a=self.kok_filtre.sigma_a, r=self.kok_filtre.r)
        self.yumusak_gel_poz = None
        self.ml_onbellek = None
        self.ongoru_onbellek = None
        self.sifirlama_sayisi += 1

    def donustur(self, M: np.ndarray) -> None:
        """Kamera hareketi telafisi: tum gecmisi simdiki kare koordinatlarina tasir."""
        self.poz_tampon = deque((_afin(M, p) for p in self.poz_tampon), maxlen=self.pencere_uzunlugu)
        if self.yumusak_gel_poz is not None:
            self.yumusak_gel_poz = _afin(M, self.yumusak_gel_poz)
        if self.ongoru_onbellek is not None:
            g, b, k0 = self.ongoru_onbellek
            self.ongoru_onbellek = (_afin(M, g), b, k0)
        self.son_bbox = _kutu_afin(M, self.son_bbox)
        self.kok_filtre.donustur(M)

    @property
    def hazir_mi(self) -> bool:
        return len(self.poz_tampon) == self.pencere_uzunlugu

    def gecmis_dizi(self) -> np.ndarray:
        return np.stack(list(self.poz_tampon), axis=0)

    def kapsam_s(self) -> float:
        """Tampondaki gecmisin kapsadigi sure (s)."""
        return float(self.zaman_tampon[-1] - self.zaman_tampon[0]) if len(self.zaman_tampon) >= 2 else 0.0

    def gecmis_yeniden(self, T: int = 20, hz: float = 20.0) -> np.ndarray:
        """Son (T-1)/hz saniyelik gecmisi ``hz``'de (T, 17, 2) yeniden ornekler (dogrusal ara deger).

        Ongoru modeli 20 Hz gecmisle egitildi ve olculdu; seyrek tespitte (or. 30 FPS / 3 = 10 Hz) ya da
        30 Hz kamerada gecmisi oldugu gibi vermek modele hareketi farkli hizda gosteriyordu. Gecmis
        kapsamdan kisaysa eski uc ilk gozlemle sabit tutulur (gecmis_dizi_doldur ile ayni davranis).
        """
        zl = list(self.zaman_tampon)
        if len(zl) == 1:
            return np.repeat(self.poz_tampon[-1][None].astype(np.float32), T, axis=0)
        # Yalniz pencereyi kapsayan kuyruk (pencere basindan onceki son ornek dahil) dizilir; tum tamponu
        # dizmek kartta cagri basina ~2 ms tutuyordu. Ara deger sonucu tum tamponla ayni.
        bas_t = zl[-1] - (T - 1) / float(hz)
        i0 = len(zl) - 1
        while i0 > 0 and zl[i0] > bas_t:
            i0 -= 1
        pozlar = list(self.poz_tampon)[i0:]
        if len(pozlar) == 1:
            return np.repeat(pozlar[0][None].astype(np.float32), T, axis=0)
        P = np.stack(pozlar, axis=0).astype(np.float32)
        i_d, i_s, w_d, w_t = _yeniden_agirlik(tuple(zl[i0:]), T, hz)
        return (P[i_d] * w_t + P[i_s] * w_d).astype(np.float32)

    def hazir_yeniden(self, T: int = 20, hz: float = 20.0) -> bool:
        """Gecmis, yeniden ornekleme icin tam pencereyi ((T-1)/hz s) kapsiyor mu."""
        return self.kapsam_s() >= (T - 1) / float(hz) - 1e-6

    def gecmis_dizi_doldur(self) -> np.ndarray:
        """Tampon T'den kisa ise ilk gozlemle soldan doldurarak (T, 17, 2) dondurur."""
        mevcut = list(self.poz_tampon)
        eksik = self.pencere_uzunlugu - len(mevcut)
        if eksik > 0:
            mevcut = [mevcut[0]] * eksik + mevcut
        return np.stack(mevcut, axis=0)


@dataclass
class AracIzi:
    iz_id: int
    son_bbox: Tuple[float, float, float, float]
    sinif_adi: str
    son_gorulme: int
    filtre: SingerKalman2D = field(default_factory=lambda: SingerKalman2D(alpha=1.5, sigma_a=6.0))

    def ekle(self, t: float, kare: int, bbox: Tuple[float, float, float, float]) -> None:
        self.son_bbox = bbox
        self.son_gorulme = kare
        cx = 0.5 * (bbox[0] + bbox[2])
        cy = float(bbox[3])
        self.filtre.guncelle(t, cx, cy)

    def donustur(self, M: np.ndarray) -> None:
        self.son_bbox = _kutu_afin(M, self.son_bbox)
        self.filtre.donustur(M)

    def gelecek_kutu(self, dt: float) -> Tuple[Tuple[float, float, float, float], Tuple[float, float]]:
        (px, py), (sx, sy) = self.filtre.ongor(dt)
        w = self.son_bbox[2] - self.son_bbox[0]
        h = self.son_bbox[3] - self.son_bbox[1]
        return (px - 0.5 * w, py - h, px + 0.5 * w, py), (sx, sy)


class CokluTakipci:
    """Yaya ve arac izlerini ayni kare zaman damgasiyla gunceller."""

    def __init__(self, pencere: int = 20, iou_esigi: float = 0.25, max_kayip_kare: int = 15) -> None:
        self.pencere = pencere
        self.iou_esigi = iou_esigi
        self.max_kayip_kare = max_kayip_kare
        self.yayalar: Dict[int, YayaIzi] = {}
        self.araclar: Dict[int, AracIzi] = {}
        self._sonraki_yaya_id = 1
        self._sonraki_arac_id = 1

    def kamera_hareketi_uygula(self, M: np.ndarray) -> None:
        """Onceki->simdiki kare 2x3 afin donusumle tum izleri simdiki kare koordinatlarina tasir.

        Boylece kamera titremesi/sallanmasi yaya ve arac hizlarina sahte hareket olarak girmez.
        """
        for iz in self.yayalar.values():
            iz.donustur(M)
        for aiz in self.araclar.values():
            aiz.donustur(M)

    def _eslestir(
        self,
        mevcut_kutular: Dict[int, Tuple[float, float, float, float]],
        yeni_kutular: Sequence[Tuple[float, float, float, float]],
    ) -> Tuple[List[Tuple[int, int]], List[int]]:
        eslesenler: List[Tuple[int, int]] = []
        kullanilan_iz = set()
        kullanilan_tespit = set()
        adaylar = []
        if mevcut_kutular and len(yeni_kutular) > 0:
            # kutu_iou ve merkez mesafesi tum (iz, tespit) ciftleri icin vektorel; formuller ve float64
            # aritmetigi tekil hesapla ayni (kalabalikta ~38 bin Python cagrisi kartta ~9 ms/kare tutuyordu).
            idler = list(mevcut_kutular.keys())
            A = np.array([mevcut_kutular[i] for i in idler], dtype=np.float64).reshape(-1, 4)
            B = np.array(yeni_kutular, dtype=np.float64).reshape(-1, 4)
            iw = np.maximum(0.0, np.minimum(A[:, None, 2], B[None, :, 2]) - np.maximum(A[:, None, 0], B[None, :, 0]))
            ih = np.maximum(0.0, np.minimum(A[:, None, 3], B[None, :, 3]) - np.maximum(A[:, None, 1], B[None, :, 1]))
            kes = iw * ih
            aa = np.maximum(0.0, A[:, 2] - A[:, 0]) * np.maximum(0.0, A[:, 3] - A[:, 1])
            ab = np.maximum(0.0, B[:, 2] - B[:, 0]) * np.maximum(0.0, B[:, 3] - B[:, 1])
            with np.errstate(divide="ignore", invalid="ignore"):
                iou = np.where(kes > 0.0, kes / np.maximum(aa[:, None] + ab[None, :] - kes, 1e-6), 0.0)
            c1x, c1y = 0.5 * (A[:, 0] + A[:, 2]), 0.5 * (A[:, 1] + A[:, 3])
            boy1 = np.maximum(np.maximum(A[:, 2] - A[:, 0], A[:, 3] - A[:, 1]), 20.0)
            c2x, c2y = 0.5 * (B[:, 0] + B[:, 2]), 0.5 * (B[:, 1] + B[:, 3])
            mesafe = np.hypot(c2x[None, :] - c1x[:, None], c2y[None, :] - c1y[:, None])
            esik = 0.55 * boy1[:, None]
            iou_iyi = iou >= self.iou_esigi
            yakin = (~iou_iyi) & (mesafe <= esik)
            for i, j in zip(*np.nonzero(iou_iyi)):
                adaylar.append((1.0 + float(iou[i, j]), idler[int(i)], int(j)))
            for i, j in zip(*np.nonzero(yakin)):
                adaylar.append((0.5 * (1.0 - float(mesafe[i, j]) / float(esik[i, 0])), idler[int(i)], int(j)))
        adaylar.sort(reverse=True)
        for _, iz_id, idx in adaylar:
            if iz_id in kullanilan_iz or idx in kullanilan_tespit:
                continue
            kullanilan_iz.add(iz_id)
            kullanilan_tespit.add(idx)
            eslesenler.append((iz_id, idx))
        yeni_kalan = [i for i in range(len(yeni_kutular)) if i not in kullanilan_tespit]
        return eslesenler, yeni_kalan

    def guncelle(
        self,
        t: float,
        kare: int,
        yaya_tespitleri: Sequence[Tuple[Tuple[float, float, float, float], np.ndarray, np.ndarray]],
        arac_tespitleri: Optional[Sequence[Tuple[Tuple[float, float, float, float], str]]],
    ) -> Tuple[Dict[int, YayaIzi], Dict[int, AracIzi]]:
        # Yayalar
        es_y, yeni_y = self._eslestir(
            {k: v.son_bbox for k, v in self.yayalar.items()},
            [x[0] for x in yaya_tespitleri],
        )
        for iz_id, idx in es_y:
            bbox, poz, guven = yaya_tespitleri[idx]
            self.yayalar[iz_id].ekle(t, kare, bbox, poz, guven)
        for idx in yeni_y:
            bbox, poz, guven = yaya_tespitleri[idx]
            iz = YayaIzi(self._sonraki_yaya_id, bbox, kare, pencere_uzunlugu=self.pencere)
            iz.ekle(t, kare, bbox, poz, guven)
            self.yayalar[self._sonraki_yaya_id] = iz
            self._sonraki_yaya_id += 1
        self.yayalar = {
            k: v for k, v in self.yayalar.items() if (kare - v.son_gorulme) <= self.max_kayip_kare
        }

        # Araclar (None: bu karede arac tespiti calistirilmadi; izler dokunulmadan korunur,
        # ayni kutuyu tekrar vermek Kalman'a sahte "durdu" olcumu olurdu)
        if arac_tespitleri is None:
            return self.yayalar, self.araclar
        es_a, yeni_a = self._eslestir(
            {k: v.son_bbox for k, v in self.araclar.items()},
            [x[0] for x in arac_tespitleri],
        )
        for iz_id, idx in es_a:
            bbox, _ = arac_tespitleri[idx]
            self.araclar[iz_id].ekle(t, kare, bbox)
        for idx in yeni_a:
            bbox, sinif_adi = arac_tespitleri[idx]
            iz = AracIzi(self._sonraki_arac_id, bbox, sinif_adi, kare)
            iz.ekle(t, kare, bbox)
            self.araclar[self._sonraki_arac_id] = iz
            self._sonraki_arac_id += 1
        self.araclar = {
            k: v for k, v in self.araclar.items() if (kare - v.son_gorulme) <= self.max_kayip_kare
        }
        return self.yayalar, self.araclar
