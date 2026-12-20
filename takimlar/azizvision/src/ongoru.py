"""AzizVision Hareket Ongorusu: Singer Kalman + 2B DCT-MLP (ONNX/TIDL) + Kemik Korumasi.

- SingerKalman1D / SingerKalman2D: sonumlu ivmeli (Ornstein-Uhlenbeck) Kalman filtresi
  (da/dt = -alpha * a + w, alpha in [1.5, 2.5] s^-1).
- kemik_uzunlugu_projeksiyonu: agac sirali anatomik kemik uzunlugu korumasi (%0.0 hata).
- PozOngorucu: simlpe_2d.onnx (TIDLExecutionProvider / CPUExecutionProvider) + Singer Kalman
  + kemik projeksiyonu + conformal q90 belirsizlik birlesimi.
- Kalman1D / KisiOngoru: geriye donuk uyumlu temel arayuz.
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

log = logging.getLogger("azizvision.ongoru")

# Agac sirali kemik zincirleri: ebeveyn -> cocuk (kalcadan uclara)
KEMIK_AGACI: Tuple[Tuple[int, int], ...] = (
    (11, 5),   # sol kalca -> sol omuz
    (12, 6),   # sag kalca -> sag omuz
    (5, 7),    # sol omuz -> sol dirsek
    (7, 9),    # sol dirsek -> sol bilek
    (6, 8),    # sag omuz -> sag dirsek
    (8, 10),   # sag dirsek -> sag bilek
    (11, 13),  # sol kalca -> sol diz
    (13, 15),  # sol diz -> sol ayak bilegi
    (12, 14),  # sag kalca -> sag diz
    (14, 16),  # sag diz -> sag ayak bilegi
)

COCO_KEMIKLER: Tuple[Tuple[int, int], ...] = (
    (11, 12),
    (5, 6),
    *KEMIK_AGACI,
)


def _dct_matrisi(M: int = 60, K: int = 24) -> np.ndarray:
    n = np.arange(M, dtype=np.float64)[None, :]
    k = np.arange(K, dtype=np.float64)[:, None]
    C = np.cos(np.pi * (2.0 * n + 1.0) * k / (2.0 * M))
    C[0, :] *= math.sqrt(1.0 / M)
    if K > 1:
        C[1:, :] *= math.sqrt(2.0 / M)
    return C.astype(np.float32)

_KEMIK_A = np.array([a for a, _ in COCO_KEMIKLER])
_KEMIK_B = np.array([b for _, b in COCO_KEMIKLER])


_I3 = np.eye(3)
_E0 = np.array([1.0, 0.0, 0.0])


class SingerKalman1D:
    """Tek eksen icin Singer (sonumlu ivme / Ornstein-Uhlenbeck) Kalman filtresi.

    Durum: [konum, hiz, ivme]^T, da/dt = -alpha * a + w.
    Sabit ivmeli filtrenin aksine 1-2 sn ufukta ivmeyi ustel olarak sonumler ve
    yayalarin/araclarin gercekci olmayan parabolik savrulmasini engeller.
    """

    def __init__(
        self,
        konum: float,
        alpha: float = 2.0,
        sigma_a: float = 2.5,
        r: float = 4.0,
        hiz_belirsizligi: float = 100.0,
    ) -> None:
        self.alpha = max(float(alpha), 1e-3)
        self.sigma_a = float(sigma_a)
        self.r = float(r)
        self.x = np.array([float(konum), 0.0, 0.0], dtype=np.float64)
        self.P = np.diag([self.r, float(hiz_belirsizligi), float(sigma_a ** 2)])

    def _F(self, dt: float) -> np.ndarray:
        a = self.alpha
        e = math.exp(-a * dt)
        f02 = (a * dt - 1.0 + e) / (a * a)
        f12 = (1.0 - e) / a
        return np.array(
            [
                [1.0, dt, f02],
                [0.0, 1.0, f12],
                [0.0, 0.0, e],
            ],
            dtype=np.float64,
        )

    def _Q(self, dt: float) -> np.ndarray:
        a = self.alpha
        q = 2.0 * a * (self.sigma_a ** 2)
        dt2, dt3, dt4, dt5 = dt ** 2, dt ** 3, dt ** 4, dt ** 5
        # Kucuk dt icin kararli Singer surec gurultusu yaklasimi
        return q * np.array(
            [
                [dt5 / 20.0, dt4 / 8.0, dt3 / 6.0],
                [dt4 / 8.0, dt3 / 3.0, dt2 / 2.0],
                [dt3 / 6.0, dt2 / 2.0, dt],
            ],
            dtype=np.float64,
        )

    def tahmin_et(self, dt: float) -> None:
        if dt <= 0.0:
            return
        F = self._F(dt)
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + self._Q(dt)

    def guncelle(self, olcum: float) -> None:
        S = self.P[0, 0] + self.r
        K = self.P[:, 0] / S
        y = float(olcum) - self.x[0]
        self.x = self.x + K * y
        I_KH = np.eye(3) - np.outer(K, np.array([1.0, 0.0, 0.0]))
        self.P = I_KH @ self.P @ I_KH.T + np.outer(K, K) * self.r

    def ileri(self, dt: float) -> Tuple[float, float]:
        """Filtre durumunu degistirmeden dt sn sonraki (konum, 1-sigma) dondurur."""
        if dt <= 0.0:
            return float(self.x[0]), math.sqrt(max(float(self.P[0, 0]), 0.0))
        # Yalniz konum ve varyansi gerektigi icin F'nin ilk satiri f = [1, dt, f02] ile kapali bicim:
        #   x_f[0] = f . x,   P_f[0,0] = f P f^T + Q[0,0]   (F @ x ve F P F^T + Q ile birebir ayni)
        # Canli TTC hatti bunu kare basina onlarca kez cagirir; 3x3 numpy matrisleri kurmak A53'te pahali.
        a = self.alpha
        e = math.exp(-a * dt)
        f02 = (a * dt - 1.0 + e) / (a * a)
        x0, x1, x2 = self.x.tolist()
        (p00, p01, p02), (p10, p11, p12), (p20, p21, p22) = self.P.tolist()
        konum = x0 + dt * x1 + f02 * x2
        var = (p00 + dt * (p01 + p10) + f02 * (p02 + p20)
               + dt * dt * p11 + dt * f02 * (p12 + p21) + f02 * f02 * p22
               + 2.0 * a * (self.sigma_a ** 2) * (dt ** 5) / 20.0)
        return float(konum), math.sqrt(max(var, 0.0))

    @property
    def konum(self) -> float:
        return float(self.x[0])

    @property
    def hiz(self) -> float:
        return float(self.x[1])


# Canli hayalet emniyet sinirlari (govde boyu / sn). Demo videosunda (900 kare) v_max 4 -> 3 ve dikey 1.2
# sinirlari "ucan" hayalet oranini dusurdu; degerlendir.py bunlari kullanmaz.
V_MAX_GORSEL = 3.0
V_DIKEY_GORSEL = 1.2


def makul_gelecek(
    gel: np.ndarray,
    mevcut: np.ndarray,
    dt_kare: float,
    olcek: float,
    v_max: float = V_MAX_GORSEL,
    oran: Tuple[float, float] = (0.8, 1.25),
    bacak_ik: bool = True,
    v_dikey: float = V_DIKEY_GORSEL,
) -> np.ndarray:
    """Canli gorsellestirme emniyeti: ongorulen (N,17,2) gelecegi fiziksel sinirlara ceker.

    - Kok yer degistirmesi en fazla ``v_max`` govde boyu/sn (hizli yuruyus ~3).
    - Dikey (goruntu y) kok hizi ayrica en fazla ``v_dikey`` govde boyu/sn: sokak kamerasinda yaya yerde
      yurur, goruntude dikey hareket yalniz derinlik degisiminden gelir ve yavastir. Gurultulu kisa
      gecmisteki dikey hiz hayaleti "havaya ucuruyordu".
    - Iskelet buyuklugu (kok etrafinda RMS yayilim) simdiki pozun ``oran`` araliginda.
    - Bacak kalcaya katlanmaz (``_bacak_ik_toplu``; kemik boylari korunur).
    Degerlendirme (degerlendir.py) bu fonksiyonu KULLANMAZ; resmi metrik degismez.
    """
    gel = np.asarray(gel, dtype=np.float32)
    kok_m = 0.5 * (mevcut[11] + mevcut[12])
    kok_g = 0.5 * (gel[:, 11] + gel[:, 12])  # (N, 2)
    lokal = gel - kok_g[:, None, :]
    d = kok_g - kok_m
    t = (np.arange(1, len(gel) + 1, dtype=np.float32) * float(dt_kare))
    sinir = float(v_max) * max(float(olcek), 1.0) * t
    norm = np.linalg.norm(d, axis=-1)
    d = d * np.minimum(1.0, sinir / np.maximum(norm, 1e-6))[:, None]
    dsin = float(v_dikey) * max(float(olcek), 1.0) * t
    d[:, 1] = np.clip(d[:, 1], -dsin, dsin)
    yay_m = float(np.sqrt(((mevcut - kok_m) ** 2).sum(-1).mean()))
    if yay_m > 1e-3:
        yay_g = np.sqrt((lokal ** 2).sum(-1).mean(-1))  # (N,)
        r = yay_g / yay_m
        lokal = lokal * (np.clip(r, oran[0], oran[1]) / np.maximum(r, 1e-6))[:, None, None]
    sonuc = (lokal + (kok_m + d)[:, None, :]).astype(np.float32)
    return _bacak_ik_toplu(sonuc[None], np.asarray(mevcut, dtype=np.float32)[None])[0] if bacak_ik else sonuc


BACAK_TABANI = 0.8  # kalca-ayak bilegi mesafesi mevcut durusun bu oranindan kisaya katlanmaz (canli gorsel emniyet)
_IK_KALCA = np.array([11, 12])
_IK_AYAK = np.array([15, 16])


def _bacak_ik_toplu(out: np.ndarray, mevcut: np.ndarray, oran: float = BACAK_TABANI) -> np.ndarray:
    """(B,N,17,2) gelecek, (B,17,2) mevcut: yuruyen yayada ongorulen bacak kalcaya katlanmasin.

    Kalca-ayak bilegi mesafesi mevcut durusun ``oran``'indan kisaysa diz acilir (iki eklemli IK):
    uyluk ve baldir boylari korunur (kemik uzunlugu hatasi artmaz), diz ayni tarafta kalir. Canli
    kalabalik videoda hayaletin "havada asili" gorunmesinin bir kaynagi buydu. Gercek JAAD dizilerinde
    (88 pencere, 10->20 Hz yeniden ornekleme) N-MPJPE@1.0s 0.5896 -> 0.5879; her karede tespitte 0.5552 -> 0.5536.
    """
    out = out.copy()
    # Iki bacak birlikte (son eksen: sol, sag). Sol bacak IK'si yalniz 13/15'i degistirir, sag bacak 12/14/16'yi
    # okur: bacaklar bagimsizdir, sonuc bacak bacak islemeyle bit bit ayni; numpy cagrisi yariya iner (kartta
    # ana is parcacigindaki her kucuk cagri GIL beklemesiyle pahali).
    L0 = np.linalg.norm(mevcut[:, _IK_AYAK] - mevcut[:, _IK_KALCA], axis=-1)       # (B, 2)
    v_t = out[:, :, _IK_AYAK] - out[:, :, _IK_KALCA]
    L_t = np.sqrt((v_t * v_t).sum(-1))                                              # (B, N, 2)
    # Hizli on eleme: taban (oran*L0) altinda kalan oge yoksa bacak degismez. IK yalniz bu ogelerde
    # hesaplanir (tum tabloda hesaplamak kartta ~4.8 ms/tam kare tutuyordu); sonuc ayni.
    aday = (L_t < oran * L0[:, None, :]) & (L_t > 1e-6) & (L0[:, None, :] >= 1.0)
    if not aday.any():
        return out.astype(np.float32, copy=False)
    bi, ni, li = np.nonzero(aday)
    kalca, diz, ayak = li + 11, li + 13, li + 15
    H, K, A = out[bi, ni, kalca], out[bi, ni, diz], out[bi, ni, ayak]              # (k, 2)
    a = np.linalg.norm(K - H, axis=-1); b = np.linalg.norm(A - K, axis=-1)
    v = A - H; L = L_t[bi, ni, li]
    hedef = np.minimum(oran * L0[bi, li], (a + b) * 0.999)
    duz = L < hedef
    if not duz.any():
        return out.astype(np.float32, copy=False)
    bi, ni, diz, ayak = bi[duz], ni[duz], diz[duz], ayak[duz]
    H, K, a, b, v, L, hedef = H[duz], K[duz], a[duz], b[duz], v[duz], L[duz], hedef[duz]
    u = v / np.maximum(L, 1e-6)[:, None]
    x = (a ** 2 - b ** 2 + hedef ** 2) / (2.0 * np.maximum(hedef, 1e-6))
    h = np.sqrt(np.maximum(a ** 2 - x ** 2, 0.0))
    dik = np.stack([-u[:, 1], u[:, 0]], -1)
    isaret = np.sign(((K - H) * dik).sum(-1)); isaret[isaret == 0] = 1.0
    out[bi, ni, diz] = H + u * x[:, None] + dik * (h * isaret)[:, None]
    out[bi, ni, ayak] = H + u * hedef[:, None]
    return out.astype(np.float32, copy=False)


def makul_gelecek_toplu(
    gel: np.ndarray,
    mevcut: np.ndarray,
    dt_kare: float,
    olcek: np.ndarray,
    v_max: float = V_MAX_GORSEL,
    oran: Tuple[float, float] = (0.8, 1.25),
    bacak_ik: bool = True,
    satirlar: Optional[Sequence[int]] = None,
    v_dikey: float = V_DIKEY_GORSEL,
) -> np.ndarray:
    """``makul_gelecek``'in B kisilik surumu: (B,N,17,2), (B,17,2), (B,) -> (B,N,17,2). Ayni islemler kisi
    ekseninde vektorel yapilir (kalabalikta kisi basina cagri kartta ~1.4 ms tutuyordu).

    ``satirlar`` verilirse yalniz o gelecek adimlari islenir, digerleri ham birakilir. Tum islemler adim
    basina bagimsiz oldugundan islenen adimlarda sonuc tam hesapla ayni (canli hat yalniz TTC ve hayalet
    adimlarini okur; 40 adimin 6'si)."""
    if satirlar is not None:
        s = np.asarray(sorted(set(int(x) for x in satirlar)), dtype=np.int64)
        gel = np.asarray(gel, dtype=np.float32)
        tam = gel.copy()
        tam[:, s] = _makul_gelecek_toplu_cekirdek(gel[:, s], mevcut, dt_kare, olcek, v_max, oran, bacak_ik,
                                                 t=((s + 1).astype(np.float32) * float(dt_kare)), v_dikey=v_dikey)
        return tam
    return _makul_gelecek_toplu_cekirdek(gel, mevcut, dt_kare, olcek, v_max, oran, bacak_ik, v_dikey=v_dikey)


def _makul_gelecek_toplu_cekirdek(gel, mevcut, dt_kare, olcek, v_max, oran, bacak_ik, t=None,
                                  v_dikey: float = V_DIKEY_GORSEL) -> np.ndarray:
    gel = np.asarray(gel, dtype=np.float32)
    mevcut = np.asarray(mevcut, dtype=np.float32)
    kok_m = 0.5 * (mevcut[:, 11] + mevcut[:, 12])                  # (B, 2)
    kok_g = 0.5 * (gel[:, :, 11] + gel[:, :, 12])                  # (B, N, 2)
    lokal = gel - kok_g[:, :, None, :]
    d = kok_g - kok_m[:, None, :]
    if t is None:
        t = (np.arange(1, gel.shape[1] + 1, dtype=np.float32) * float(dt_kare))
    # tekil surumdeki gibi: v_max * max(olcek, 1) float64'te hesaplanip float32'ye iner, t ile float32 carpilir
    sinir = (float(v_max) * np.maximum(np.asarray(olcek, dtype=np.float64), 1.0)).astype(np.float32)[:, None] * t
    norm = np.linalg.norm(d, axis=-1)
    d = d * np.minimum(1.0, sinir / np.maximum(norm, 1e-6))[:, :, None]
    dsin = (float(v_dikey) * np.maximum(np.asarray(olcek, dtype=np.float64), 1.0)).astype(np.float32)[:, None] * t
    d[:, :, 1] = np.clip(d[:, :, 1], -dsin, dsin)
    yay_m = np.sqrt(((mevcut - kok_m[:, None, :]) ** 2).sum(-1).mean(-1))  # (B,)
    yay_g = np.sqrt((lokal ** 2).sum(-1).mean(-1))                          # (B, N)
    r = yay_g / np.where(yay_m > 1e-3, yay_m, 1.0)[:, None]
    carpan = np.where((yay_m > 1e-3)[:, None], np.clip(r, oran[0], oran[1]) / np.maximum(r, 1e-6), 1.0)
    lokal = lokal * carpan[:, :, None, None]
    sonuc = (lokal + (kok_m[:, None, :] + d)[:, :, None, :]).astype(np.float32)
    return _bacak_ik_toplu(sonuc, mevcut) if bacak_ik else sonuc


@dataclass
class SingerKalman2D:
    """2B yaya koku veya arac taban-orta noktasi icin Singer Kalman takip/ongorucusu."""

    alpha: float = 2.0
    sigma_a: float = 2.5
    r: float = 4.0
    _fx: Optional[SingerKalman1D] = field(default=None, init=False, repr=False)
    _fy: Optional[SingerKalman1D] = field(default=None, init=False, repr=False)
    _t: Optional[float] = field(default=None, init=False, repr=False)

    def guncelle(self, t: float, x: float, y: float) -> None:
        if self._fx is None:
            self._fx = SingerKalman1D(x, alpha=self.alpha, sigma_a=self.sigma_a, r=self.r)
            self._fy = SingerKalman1D(y, alpha=self.alpha, sigma_a=self.sigma_a, r=self.r)
        else:
            dt = float(t) - float(self._t)
            if dt <= 0.0:
                return
            self._ortak_guncelle(dt, float(x), float(y))
        self._t = float(t)

    def _ortak_guncelle(self, dt: float, x: float, y: float) -> None:
        """Iki eksen tek adimda: x ve y ayni alpha/sigma_a/r ve ayni dt dizisini gordugu icin
        kovaryanslari (P) ozdestir; P bir kez ilerletilir, durumlar (3, 2) matris olarak guncellenir.
        ``tahmin_et`` + ``guncelle`` cagrilarinin eksen basina ayri yapilmasiyla ayni sonuc."""
        fx, fy = self._fx, self._fy
        # F @ X, F P F^T + Q ve Joseph guncellemesinin 3x3 skaler acilimi (numpy surumuyle ayni matematik;
        # canli takipcide her iz icin her karede calisir, A53'te numpy cagri maliyeti baskindi).
        a = fx.alpha
        e = math.exp(-a * dt)
        f01, f02, f12, f22 = dt, (a * dt - 1.0 + e) / (a * a), (1.0 - e) / a, e
        # _Q(dt) ile ayni degerler (q * her eleman), numpy dizisi kurmadan
        q = 2.0 * a * (fx.sigma_a ** 2)
        dt2, dt3, dt4, dt5 = dt ** 2, dt ** 3, dt ** 4, dt ** 5
        q00, q01, q02 = q * (dt5 / 20.0), q * (dt4 / 8.0), q * (dt3 / 6.0)
        q10, q11, q12 = q * (dt4 / 8.0), q * (dt3 / 3.0), q * (dt2 / 2.0)
        q20, q21, q22 = q * (dt3 / 6.0), q * (dt2 / 2.0), q * dt
        (p00, p01, p02), (p10, p11, p12), (p20, p21, p22) = fx.P.tolist()
        ax0, ax1, ax2 = fx.x.tolist()
        ay0, ay1, ay2 = fy.x.tolist()
        ax0, ax1, ax2 = ax0 + f01 * ax1 + f02 * ax2, ax1 + f12 * ax2, f22 * ax2
        ay0, ay1, ay2 = ay0 + f01 * ay1 + f02 * ay2, ay1 + f12 * ay2, f22 * ay2
        g00, g01, g02 = p00 + f01 * p10 + f02 * p20, p01 + f01 * p11 + f02 * p21, p02 + f01 * p12 + f02 * p22
        g10, g11, g12 = p10 + f12 * p20, p11 + f12 * p21, p12 + f12 * p22
        g20, g21, g22 = f22 * p20, f22 * p21, f22 * p22
        p00, p01, p02 = g00 + f01 * g01 + f02 * g02 + q00, g01 + f12 * g02 + q01, f22 * g02 + q02
        p10, p11, p12 = g10 + f01 * g11 + f02 * g12 + q10, g11 + f12 * g12 + q11, f22 * g12 + q12
        p20, p21, p22 = g20 + f01 * g21 + f02 * g22 + q20, g21 + f12 * g22 + q21, f22 * g22 + q22
        r = fx.r
        s = p00 + r
        k0, k1, k2 = p00 / s, p10 / s, p20 / s
        vx, vy = x - ax0, y - ay0
        ax0, ax1, ax2 = ax0 + k0 * vx, ax1 + k1 * vx, ax2 + k2 * vx
        ay0, ay1, ay2 = ay0 + k0 * vy, ay1 + k1 * vy, ay2 + k2 * vy
        b0 = 1.0 - k0
        h00, h01, h02 = b0 * p00, b0 * p01, b0 * p02
        h10, h11, h12 = -k1 * p00 + p10, -k1 * p01 + p11, -k1 * p02 + p12
        h20, h21, h22 = -k2 * p00 + p20, -k2 * p01 + p21, -k2 * p02 + p22
        P = np.array([
            [h00 * b0 + k0 * k0 * r, -k1 * h00 + h01 + k0 * k1 * r, -k2 * h00 + h02 + k0 * k2 * r],
            [h10 * b0 + k1 * k0 * r, -k1 * h10 + h11 + k1 * k1 * r, -k2 * h10 + h12 + k1 * k2 * r],
            [h20 * b0 + k2 * k0 * r, -k1 * h20 + h21 + k2 * k1 * r, -k2 * h20 + h22 + k2 * k2 * r],
        ], dtype=np.float64)
        fx.x = np.array([ax0, ax1, ax2], dtype=np.float64)
        fy.x = np.array([ay0, ay1, ay2], dtype=np.float64)
        fx.P, fy.P = P, P.copy()

    @property
    def konum(self) -> Tuple[float, float]:
        if self._fx is None or self._fy is None:
            return (0.0, 0.0)
        return (self._fx.konum, self._fy.konum)

    @property
    def hiz(self) -> Tuple[float, float]:
        if self._fx is None or self._fy is None:
            return (0.0, 0.0)
        return (self._fx.hiz, self._fy.hiz)

    def donustur(self, M: np.ndarray) -> None:
        """Kamera hareketi telafisi: durumu (konum, hiz, ivme) 2x3 afin M ile yeni kare koordinatlarina tasir.

        Konum afin, hiz ve ivme dogrusal kisimla donusur; kovaryans kucuk donmelerde korunur.
        """
        if self._fx is None or self._fy is None:
            return
        A = np.asarray(M, dtype=np.float64)[:, :2]
        t = np.asarray(M, dtype=np.float64)[:, 2]
        S = np.stack([self._fx.x, self._fy.x])  # (2 eksen, 3 durum)
        yeni = A @ S
        yeni[:, 0] += t
        self._fx.x, self._fy.x = yeni[0].copy(), yeni[1].copy()

    def ongor(self, dt: float) -> Tuple[Tuple[float, float], Tuple[float, float]]:
        """dt sn sonraki ((x, y), (sigma_x, sigma_y)) tahminini dondurur."""
        if self._fx is None or self._fy is None:
            return (0.0, 0.0), (0.0, 0.0)
        (x, sx), (y, sy) = self._fx.ileri(dt), self._fy.ileri(dt)
        return (x, y), (sx, sy)

    def konum_dizi(self, dts: np.ndarray) -> np.ndarray:
        """Bir dizi dt icin (len(dts), 2) konum tahmini; ``ongor(dt)[0]`` ile ayni, tek vektor hesap.

        Singer F matrisinin ilk satiri [1, dt, (a*dt - 1 + e^(-a*dt)) / a^2] oldugundan konum
        tahmini kovaryans hesabi olmadan kapali bicimde vektorlestirilir.
        """
        dts = np.asarray(dts, dtype=np.float64)
        if self._fx is None or self._fy is None:
            return np.zeros((len(dts), 2), dtype=np.float64)
        a = self._fx.alpha
        f02 = (a * dts - 1.0 + np.exp(-a * dts)) / (a * a)
        S = np.stack([self._fx.x, self._fy.x])  # (2 eksen, 3 durum)
        return (S[:, 0][None, :] + dts[:, None] * S[:, 1][None, :] + f02[:, None] * S[:, 2][None, :])


_SINGER_ILERI_ONBELLEK: Dict[Tuple[float, float, int], np.ndarray] = {}


def _singer_F(a: float, dt: float) -> np.ndarray:
    e = math.exp(-a * dt)
    return np.array(
        [[1.0, dt, (a * dt - 1.0 + e) / (a * a)], [0.0, 1.0, (1.0 - e) / a], [0.0, 0.0, e]],
        dtype=np.float64,
    )


def _singer_Q(a: float, sigma_a: float, dt: float) -> np.ndarray:
    q = 2.0 * a * (sigma_a ** 2)
    dt2, dt3, dt4, dt5 = dt ** 2, dt ** 3, dt ** 4, dt ** 5
    return q * np.array(
        [[dt5 / 20.0, dt4 / 8.0, dt3 / 6.0], [dt4 / 8.0, dt3 / 3.0, dt2 / 2.0], [dt3 / 6.0, dt2 / 2.0, dt]],
        dtype=np.float64,
    )


def singer_kok_ongor(
    olcumler: np.ndarray,
    dt: float,
    N: int,
    alpha: float = 2.0,
    sigma_a: float = 2.5,
    r: float = 4.0,
    hiz_belirsizligi: float = 100.0,
) -> np.ndarray:
    """(T, 2) esit aralikli olcumden (N, 2) gelecek konum dondurur.

    SingerKalman2D ile birebir ayni matematik; iki eksen ayni P'yi paylastigi icin
    tek (3, 2) durumda birlikte filtrelenir ve ufuk matrisleri onbellege alinir.
    """
    a = max(float(alpha), 1e-3)
    r = float(r)
    z = np.asarray(olcumler, dtype=np.float64).tolist()
    # Asagidaki dongu F @ X, F P F^T + Q ve Joseph bicimli guncellemenin 3x3 skaler acilimidir
    # (eski numpy surumuyle birebir ayni sonuc). Kucuk matrislerde numpy cagri maliyeti A53'te baskindir.
    e = math.exp(-a * dt)
    f01, f02, f12, f22 = dt, (a * dt - 1.0 + e) / (a * a), (1.0 - e) / a, e
    (q00, q01, q02), (q10, q11, q12), (q20, q21, q22) = _singer_Q(a, float(sigma_a), dt).tolist()
    ax0, ax1, ax2 = z[0][0], 0.0, 0.0  # x ekseni [konum, hiz, ivme]
    ay0, ay1, ay2 = z[0][1], 0.0, 0.0  # y ekseni
    p00, p01, p02 = r, 0.0, 0.0
    p10, p11, p12 = 0.0, float(hiz_belirsizligi), 0.0
    p20, p21, p22 = 0.0, 0.0, float(sigma_a) ** 2
    for i in range(1, len(z)):
        # X = F X  (F ust ucgen: [[1,f01,f02],[0,1,f12],[0,0,f22]])
        ax0, ax1, ax2 = ax0 + f01 * ax1 + f02 * ax2, ax1 + f12 * ax2, f22 * ax2
        ay0, ay1, ay2 = ay0 + f01 * ay1 + f02 * ay2, ay1 + f12 * ay2, f22 * ay2
        # FP = F P
        g00, g01, g02 = p00 + f01 * p10 + f02 * p20, p01 + f01 * p11 + f02 * p21, p02 + f01 * p12 + f02 * p22
        g10, g11, g12 = p10 + f12 * p20, p11 + f12 * p21, p12 + f12 * p22
        g20, g21, g22 = f22 * p20, f22 * p21, f22 * p22
        # P = FP F^T + Q
        p00, p01, p02 = g00 + f01 * g01 + f02 * g02 + q00, g01 + f12 * g02 + q01, f22 * g02 + q02
        p10, p11, p12 = g10 + f01 * g11 + f02 * g12 + q10, g11 + f12 * g12 + q11, f22 * g12 + q12
        p20, p21, p22 = g20 + f01 * g21 + f02 * g22 + q20, g21 + f12 * g22 + q21, f22 * g22 + q22
        # K = P[:,0] / (P00 + r); X += K (z - X0)
        s = p00 + r
        k0, k1, k2 = p00 / s, p10 / s, p20 / s
        vx, vy = z[i][0] - ax0, z[i][1] - ay0
        ax0, ax1, ax2 = ax0 + k0 * vx, ax1 + k1 * vx, ax2 + k2 * vx
        ay0, ay1, ay2 = ay0 + k0 * vy, ay1 + k1 * vy, ay2 + k2 * vy
        # Joseph: P = A P A^T + K K^T r,  A = I - K e0^T = [[1-k0,0,0],[-k1,1,0],[-k2,0,1]]
        b0 = 1.0 - k0
        h00, h01, h02 = b0 * p00, b0 * p01, b0 * p02
        h10, h11, h12 = -k1 * p00 + p10, -k1 * p01 + p11, -k1 * p02 + p12
        h20, h21, h22 = -k2 * p00 + p20, -k2 * p01 + p21, -k2 * p02 + p22
        p00, p01, p02 = h00 * b0 + k0 * k0 * r, -k1 * h00 + h01 + k0 * k1 * r, -k2 * h00 + h02 + k0 * k2 * r
        p10, p11, p12 = h10 * b0 + k1 * k0 * r, -k1 * h10 + h11 + k1 * k1 * r, -k2 * h10 + h12 + k1 * k2 * r
        p20, p21, p22 = h20 * b0 + k2 * k0 * r, -k1 * h20 + h21 + k2 * k1 * r, -k2 * h20 + h22 + k2 * k2 * r
    X = np.array([[ax0, ay0], [ax1, ay1], [ax2, ay2]], dtype=np.float64)  # (3, 2)
    anahtar = (a, round(float(dt), 9), int(N))
    Fs = _SINGER_ILERI_ONBELLEK.get(anahtar)
    if Fs is None:
        Fs = np.stack([_singer_F(a, (j + 1) * dt) for j in range(N)], axis=0)
        _SINGER_ILERI_ONBELLEK[anahtar] = Fs
    return (Fs @ X)[:, 0, :].astype(np.float32)


def olcum_gurultusu_tahmini(olcumler: np.ndarray, carpan: float = 2.0, taban: float = 0.25) -> float:
    """Esit aralikli (T, 2) olcumlerin ikinci farkindan saglam (MAD) olcum gurultusu varyansi.

    Beyaz gurultu icin Var(d2) = 6 * sigma^2. Gercek ivme de d2'ye katkida bulundugu icin
    tahmin muhafazakardir; ``carpan`` ve ``taban`` dogrulama setlerinde secilmistir.
    """
    z = np.asarray(olcumler, dtype=np.float64)
    if z.shape[0] < 4:
        return float(taban) * float(carpan)
    d2 = np.diff(z, n=2, axis=0)
    s = 1.4826 * np.median(np.abs(d2 - np.median(d2, axis=0)), axis=0)
    return float(carpan) * max(float(np.mean(s ** 2)) / 6.0, float(taban))


# Geriye donuk uyumluluk takma adlari
Kalman1D = SingerKalman1D
KisiOngoru = SingerKalman2D


def medyan_kemik_uzunluklari(gecmis_poz: np.ndarray, eps: float = 1e-6) -> Dict[Tuple[int, int], float]:
    """(T, 17, 2) gecmis poz dizisinden her kemik icin medyan uzunlugu hesaplar."""
    p = np.asarray(gecmis_poz, dtype=np.float32)
    d = np.linalg.norm(p[:, _KEMIK_B, :] - p[:, _KEMIK_A, :], axis=-1)  # (T, kemik)
    med = np.median(d, axis=0)
    return {kemik: float(max(m, eps)) for kemik, m in zip(COCO_KEMIKLER, med)}


def kemik_uzunlugu_hatasi_yuzde(
    poz_dizi: np.ndarray, referans_uzunluklar: Dict[Tuple[int, int], float], eps: float = 1e-6
) -> float:
    """Ongorulen poz dizisindeki ortalama goreli kemik uzunlugu hatasini (%) dondurur."""
    p = np.asarray(poz_dizi, dtype=np.float32)
    hatalar = []
    for (a, b), ref in referans_uzunluklar.items():
        if ref <= eps:
            continue
        d = np.linalg.norm(p[:, b, :] - p[:, a, :], axis=-1)
        hatalar.append(float(np.mean(np.abs(d - ref) / ref)) * 100.0)
    return float(np.mean(hatalar)) if hatalar else 0.0


def _kemikleri_kilitle(out: np.ndarray, kemikler: Sequence[Tuple[int, int, float]], eps: float) -> None:
    """KEMIK_AGACI sirasiyla her cocuk eklemi ebeveyninden tam referans uzunluga yansitir (yerinde)."""
    for ebeveyn, cocuk, ref in kemikler:
        vektor = out[:, cocuk, :] - out[:, ebeveyn, :]
        uzun = np.sqrt((vektor * vektor).sum(axis=-1))
        kucuk = uzun <= eps
        olcek = (ref / np.maximum(uzun, eps))[:, None]
        yeni = out[:, ebeveyn, :] + vektor * olcek
        if kucuk.any():
            yeni[kucuk] = out[kucuk, ebeveyn, :] + np.array([0.0, ref], dtype=out.dtype)
        out[:, cocuk, :] = yeni


def kemik_uzunlugu_projeksiyonu(
    poz_dizi: np.ndarray,
    referans_uzunluklar: Dict[Tuple[int, int], float],
    max_eklem_hiz: Optional[float] = None,
    eps: float = 1e-6,
) -> np.ndarray:
    """Agac sirali kinematik kemik uzunlugu projeksiyonu + hiz sinirlama.

    Kalca genisligini (11-12) kok etrafinda simetrik korur, ardindan KEMIK_AGACI
    boyunca her cocuk eklemi ebeveyninden tam referans kemik uzunluguna yansitir.
    Sonuc: agac kemiklerinde %0.0 kemik uzunlugu hatasi.
    """
    out = np.asarray(poz_dizi, dtype=np.float32).copy()
    if out.ndim != 3 or out.shape[1:] != (17, 2):
        raise ValueError(f"Beklenen sekil (F, 17, 2), gelen: {out.shape}")

    F = out.shape[0]
    kalca_ref = referans_uzunluklar.get((11, 12), 0.0)
    if kalca_ref > eps:
        orta = 0.5 * (out[:, 11, :] + out[:, 12, :])
        yon = out[:, 12, :] - out[:, 11, :]
        uzun = np.sqrt((yon * yon).sum(axis=-1))
        birim = yon / np.maximum(uzun, eps)[:, None]
        birim[uzun <= eps] = (1.0, 0.0)
        out[:, 11, :] = orta - 0.5 * kalca_ref * birim
        out[:, 12, :] = orta + 0.5 * kalca_ref * birim

    kemikler = [
        (e, c, float(referans_uzunluklar.get((e, c), 0.0)))
        for e, c in KEMIK_AGACI
        if referans_uzunluklar.get((e, c), 0.0) > eps
    ]
    _kemikleri_kilitle(out, kemikler, eps)

    if max_eklem_hiz is not None and max_eklem_hiz > 0 and F > 1:
        mh = float(max_eklem_hiz)
        ham = np.diff(out, axis=0)
        if not (np.sqrt((ham * ham).sum(axis=-1)) > mh).any():
            # Hicbir eklem siniri asmiyor: sirali sinirlama hicbir seyi degistirmez.
            return out
        for t in range(1, F):
            delta = out[t] - out[t - 1]
            norm = np.sqrt((delta * delta).sum(axis=-1))
            katsayi = np.minimum(1.0, mh / np.maximum(norm, eps))
            out[t] = out[t - 1] + delta * katsayi[:, None]
        # Hiz sinirlamasi sonrasinda kemik uzunlugunu tekrar sifir hataya kilitle
        _kemikleri_kilitle(out, kemikler, eps)

    return out


def singer_kok_ongor_toplu(
    olcumler: np.ndarray,
    dt: float,
    N: int,
    alpha: float,
    sigma_a: np.ndarray,
    r: np.ndarray,
    hiz_belirsizligi: float = 100.0,
) -> np.ndarray:
    """``singer_kok_ongor``un B kisilik toplu (vektorize) surumu: (B, T, 2) -> (B, N, 2).

    Her kisinin kendi sigma_a ve R degeri vardir; F tum kisilerde ortaktir, Q sigma_a^2 ile
    dogrusal olceklenir. Dongu T adim surer ve kisi sayisindan bagimsizdir.
    """
    a = max(float(alpha), 1e-3)
    z = np.asarray(olcumler, dtype=np.float64)
    B = z.shape[0]
    sig = np.asarray(sigma_a, dtype=np.float64).reshape(B)
    rr = np.asarray(r, dtype=np.float64).reshape(B)
    if B <= 16:
        # Kucuk B'de kisi basina skaler acilim (singer_kok_ongor) toplu numpy'dan cok daha hizli
        # (A53'te 3x3 toplu matmul cagri maliyeti baskin). Matematik ayni; fark yalniz yuvarlama duzeyinde.
        return np.stack([
            singer_kok_ongor(z[b], dt, N, alpha=a, sigma_a=float(sig[b]), r=float(rr[b]),
                             hiz_belirsizligi=hiz_belirsizligi)
            for b in range(B)
        ]).astype(np.float32)
    F = _singer_F(a, dt)
    Q = _singer_Q(a, 1.0, dt)[None] * (sig ** 2)[:, None, None]
    X = np.zeros((B, 3, 2), dtype=np.float64)
    X[:, 0] = z[:, 0]
    P = np.zeros((B, 3, 3), dtype=np.float64)
    P[:, 0, 0] = rr
    P[:, 1, 1] = float(hiz_belirsizligi)
    P[:, 2, 2] = sig ** 2
    I3 = np.eye(3)[None]
    FT = F.T
    for i in range(1, z.shape[1]):
        X = F @ X
        P = F @ P @ FT + Q
        K = P[:, :, 0] / (P[:, 0, 0] + rr)[:, None]  # (B, 3)
        X = X + K[:, :, None] * (z[:, i] - X[:, 0])[:, None, :]
        I_KH = I3.repeat(B, 0)
        I_KH[:, :, 0] -= K
        P = I_KH @ P @ I_KH.transpose(0, 2, 1) + K[:, :, None] * K[:, None, :] * rr[:, None, None]
    anahtar = (a, round(float(dt), 9), int(N))
    Fs = _SINGER_ILERI_ONBELLEK.get(anahtar)
    if Fs is None:
        Fs = np.stack([_singer_F(a, (j + 1) * dt) for j in range(N)], axis=0)
        _SINGER_ILERI_ONBELLEK[anahtar] = Fs
    return np.einsum("nk,bkm->bnm", Fs[:, 0, :], X).astype(np.float32)  # yalniz konum satiri


def _kemikleri_kilitle_toplu(out: np.ndarray, ref: np.ndarray, eps: float) -> None:
    """(B, F, 17, 2) uzerinde KEMIK_AGACI sirali kilitleme; ref (B, len(KEMIK_AGACI)), yerinde."""
    for i, (ebeveyn, cocuk) in enumerate(KEMIK_AGACI):
        r_b = ref[:, i]
        gecerli = r_b > eps
        if not gecerli.any():
            continue
        vektor = out[:, :, cocuk, :] - out[:, :, ebeveyn, :]
        uzun = np.sqrt((vektor * vektor).sum(axis=-1))  # (B, F)
        olcek = r_b[:, None] / np.maximum(uzun, eps)
        yeni = out[:, :, ebeveyn, :] + vektor * olcek[..., None]
        kucuk = uzun <= eps
        if kucuk.any():
            dik = np.zeros_like(yeni)
            dik[..., 1] = r_b[:, None]
            yeni = np.where(kucuk[..., None], out[:, :, ebeveyn, :] + dik, yeni)
        out[:, :, cocuk, :] = np.where(gecerli[:, None, None], yeni, out[:, :, cocuk, :])


def kemik_uzunlugu_projeksiyonu_toplu(
    poz: np.ndarray,
    gecmis_norm: np.ndarray,
    max_eklem_hiz: Optional[float] = None,
    eps: float = 1e-6,
) -> np.ndarray:
    """``kemik_uzunlugu_projeksiyonu``nun B kisilik toplu surumu.

    poz: (B, F, 17, 2) ongorulen lokal poz; gecmis_norm: (B, T, 17, 2) referans uzunluklarin
    alindigi normalize gecmis (``medyan_kemik_uzunluklari`` ile ayni tanim).
    """
    out = np.asarray(poz, dtype=np.float32).copy()
    g = np.asarray(gecmis_norm, dtype=np.float32)
    d = np.linalg.norm(g[:, :, _KEMIK_B, :] - g[:, :, _KEMIK_A, :], axis=-1)  # (B, T, kemik)
    med = np.maximum(np.median(d, axis=1), eps).astype(np.float32)  # (B, kemik)
    kalca_ref = med[:, 0]
    agac_ref = med[:, 2:]  # COCO_KEMIKLER = (kalca, omuz, *KEMIK_AGACI)

    kalca_var = kalca_ref > eps
    if kalca_var.any():
        orta = 0.5 * (out[:, :, 11, :] + out[:, :, 12, :])
        yon = out[:, :, 12, :] - out[:, :, 11, :]
        uzun = np.sqrt((yon * yon).sum(axis=-1))
        birim = yon / np.maximum(uzun, eps)[..., None]
        birim[uzun <= eps] = (1.0, 0.0)
        yari = (0.5 * kalca_ref)[:, None, None]
        m = kalca_var[:, None, None]
        out[:, :, 11, :] = np.where(m, orta - yari * birim, out[:, :, 11, :])
        out[:, :, 12, :] = np.where(m, orta + yari * birim, out[:, :, 12, :])

    _kemikleri_kilitle_toplu(out, agac_ref, eps)

    Fk = out.shape[1]
    if max_eklem_hiz is not None and max_eklem_hiz > 0 and Fk > 1:
        mh = float(max_eklem_hiz)
        ham = np.diff(out, axis=1)
        asan = (np.sqrt((ham * ham).sum(axis=-1)) > mh).any(axis=(1, 2))
        if asan.any():
            idx = np.nonzero(asan)[0]
            alt = out[idx]
            for t in range(1, Fk):
                delta = alt[:, t] - alt[:, t - 1]
                norm = np.sqrt((delta * delta).sum(axis=-1))
                katsayi = np.minimum(1.0, mh / np.maximum(norm, eps))
                alt[:, t] = alt[:, t - 1] + delta * katsayi[..., None]
            _kemikleri_kilitle_toplu(alt, agac_ref[idx], eps)
            out[idx] = alt
    return out


class KokAg:
    """Singer Kalman kok ongorusune artik duzeltme yapan kucuk MLP (saf NumPy, kartta CPU, toplu).

    Egitim: training/kok_ag.py (PIE + JAAD gercek yaya kutu izleri, ego arac durgun, 20 FPS).
    Girdi: son T kok (son kareye gore, govde olcegiyle) + Kalman'in N karelik ongorusu; cikti duzeltme.
    """

    FPS = 20.0

    def __init__(self, yol: str | Path) -> None:
        a = np.load(str(yol))
        self.W = [a[f"W{i}"].astype(np.float32) for i in range(3)]
        self.b = [a[f"b{i}"].astype(np.float32) for i in range(3)]
        self.mu, self.sd = a["mu"].astype(np.float32), a["sd"].astype(np.float32)
        self.N = self.W[2].shape[1] // 2

    def duzelt(self, gecmis_kok: np.ndarray, kalman_gel: np.ndarray, olcek: np.ndarray) -> np.ndarray:
        """(B, T, 2) kok gecmisi, (B, N, 2) Kalman ongorusu, (B,) olcek -> (B, N, 2) duzeltilmis ongoru."""
        o3 = np.asarray(olcek, dtype=np.float32).reshape(-1)[:, None, None]
        son = gecmis_kok[:, -1:, :]
        # Once birlestirip sonra normalize etmek, ayri ayri normalize edip birlestirmekle ogeden ogeye ayni
        # (ayni dtype yukseltmesi, ayni sira); kartta daha az kucuk numpy cagrisi.
        x = np.concatenate([gecmis_kok, kalman_gel], 1)
        h = (((x - son) / o3).reshape(len(x), -1).astype(np.float32, copy=False) - self.mu) / self.sd
        for i in range(2):
            h = np.maximum(h @ self.W[i] + self.b[i], 0.0)
        d = (h @ self.W[2] + self.b[2]).reshape(-1, self.N, 2)
        return (kalman_gel + d * o3).astype(np.float32, copy=False)


class PozOngorucu:
    """AzizVision Hibrit 2B Poz Ongorucusu (2B DCT-MLP + Singer Kalman + Kemik Korumasi)."""

    def __init__(
        self,
        onnx_yolu: Optional[str | Path] = None,
        tidl_dizin: Optional[str | Path] = None,
        kalibrasyon_yolu: Optional[str | Path] = None,
        cpu_only: bool = False,
        T: int = 20,
        N: int = 40,
        K: int = 24,
        fps: float = 20.0,
        kok_ag_yolu: Optional[str | Path] = None,
        cpu_is_parcacigi: Optional[int] = None,
    ) -> None:
        # cpu_is_parcacigi: CPU oturumunun intra-op is parcacigi sayisi (None = ONNX Runtime varsayilani).
        # Canli hatta 1 verilir: model kucuk (~1.7 ms) ve varsayilan dort donen (spin) is parcacigi
        # kartin dort A53 cekirdegini tespit/cizim islerinden calar.
        self.cpu_is_parcacigi = cpu_is_parcacigi
        self.T = T
        self.N = N
        self.K = K
        self.fps = fps
        self.C = _dct_matrisi(M=T + N, K=K)          # (K, M)
        self.C_gelecek = self.C[:, T:]               # (K, N)
        self.aktif_saglayici = "none"
        self.sess = None
        self.sess_toplu = None  # CPU'da batch boyutu sembolik kopya (simlpe_2d_toplu.onnx); TIDL batch=1 sabit
        self.girdi_adi = "dct_girdi"

        self.kalibrasyon: Dict[str, object] = {
            "q90_govde_olcek": {"0.5": 0.25, "1.0": 0.45, "2.0": 0.75},
            "singer_alpha_s_inv": 2.0,
        }
        if kalibrasyon_yolu and Path(kalibrasyon_yolu).is_file():
            self.kalibrasyon = json.loads(Path(kalibrasyon_yolu).read_text(encoding="utf-8"))

        if onnx_yolu and Path(onnx_yolu).is_file():
            self._oturum_ac(Path(onnx_yolu), Path(tidl_dizin) if tidl_dizin else None, cpu_only)

        # Ogrenilmis kok duzeltmesi (varsa): model klasorundeki kok_ag.npz; yalniz 20 FPS gecmislerde
        self.kok_ag: Optional[KokAg] = None
        aday = Path(kok_ag_yolu) if kok_ag_yolu else (Path(onnx_yolu).parent / "kok_ag.npz" if onnx_yolu else None)
        if aday is not None and aday.is_file() and bool(self.kalibrasyon.get("kok_ag_aktif", True)):
            self.kok_ag = KokAg(aday)

    def _oturum_ac(self, onnx_yolu: Path, tidl_dizin: Optional[Path], cpu_only: bool) -> None:
        import onnxruntime as ort

        mevcut = set(ort.get_available_providers())
        providers: List[str] = []
        provider_options: List[Dict[str, str]] = []
        if (
            not cpu_only
            and "TIDLExecutionProvider" in mevcut
            and tidl_dizin
            and tidl_dizin.is_dir()
            and (tidl_dizin / "allowedNode.txt").is_file()
        ):
            providers.append("TIDLExecutionProvider")
            provider_options.append(
                {
                    "tidl_tools_path": "",
                    "artifacts_folder": str(tidl_dizin),
                }
            )
        providers.append("CPUExecutionProvider")
        provider_options.append({})
        so = ort.SessionOptions()
        if self.cpu_is_parcacigi is not None:
            so.intra_op_num_threads = max(1, int(self.cpu_is_parcacigi))
            so.inter_op_num_threads = 1
            so.add_session_config_entry("session.intra_op.allow_spinning", "0")
        try:
            self.sess = ort.InferenceSession(
                str(onnx_yolu),
                sess_options=so,
                providers=providers,
                provider_options=provider_options,
            )
        except Exception as hata:  # TIDL acilamadi (ornegin root degil): CPU'ya dus
            if providers[0] != "TIDLExecutionProvider":
                raise
            log.warning("TIDL oturumu acilamadi (%s); CPU'ya dusuluyor", str(hata)[:120])
            self.sess = ort.InferenceSession(str(onnx_yolu), sess_options=so, providers=["CPUExecutionProvider"])
        self.aktif_saglayici = self.sess.get_providers()[0]
        self.girdi_adi = self.sess.get_inputs()[0].name
        log.info("PozOngorucu aktif saglayici: %s (%s)", self.aktif_saglayici, onnx_yolu.name)
        if self.aktif_saglayici == "CPUExecutionProvider":
            self._toplu_oturum_ac(onnx_yolu.with_name(onnx_yolu.stem + "_toplu.onnx"), so)

    def _toplu_oturum_ac(self, yol: Path, so) -> None:
        """CPU'da kisileri tek ``run``'da isleyen oturum. Yalniz toplu sonuc tekli calistirmayla bit bit ayniysa
        kullanilir (acilista sinanir): ongoru sonucu degismez, kisi basina ``run`` (GIL birakip geri alma) azalir."""
        if not yol.is_file():
            return
        import onnxruntime as ort

        try:
            s = ort.InferenceSession(str(yol), sess_options=so, providers=["CPUExecutionProvider"])
            X = np.random.default_rng(0).normal(0.0, 1.0, (3, 34, 1, self.K)).astype(np.float32)
            Y = s.run(None, {s.get_inputs()[0].name: X})[0]
            ayni = all(np.array_equal(self.sess.run(None, {self.girdi_adi: X[i:i + 1]})[0], Y[i:i + 1]) for i in range(3))
        except Exception as hata:  # noqa: BLE001
            log.warning("Toplu DCT-MLP oturumu acilamadi (%s); kisi basina calistirilacak", str(hata)[:120])
            return
        if not ayni:
            log.warning("Toplu DCT-MLP sonucu tekli calistirmayla ayni degil; kisi basina calistirilacak")
            return
        self.sess_toplu = s
        log.info("Toplu DCT-MLP oturumu etkin (%s; tekli calistirmayla bit bit ayni)", yol.name)

    def _ml_dct_girdi(self, p_gecmis: np.ndarray) -> np.ndarray:
        """(T, 17, 2) normalize gecmis -> (1, 34, 1, K) DCT girdisi (son kareyle doldurulmus)."""
        son = np.repeat(p_gecmis[-1:], self.N, axis=0)
        girdi_pad = np.concatenate([p_gecmis, son], axis=0).reshape(self.T + self.N, 34)
        return (self.C @ girdi_pad).T[None, :, None, :].astype(np.float32)  # (1, 34, 1, K)

    def _ml_dct_cikti(self, x_dct: np.ndarray, y_hat: np.ndarray) -> np.ndarray:
        pred_dct = (x_dct + y_hat)[0, :, 0, :]  # (34, K)
        return (pred_dct @ self.C_gelecek).T.reshape(self.N, 17, 2).astype(np.float32)

    def _ml_lokal_ongor(self, p_gecmis: np.ndarray) -> np.ndarray:
        """(T, 17, 2) normalize gecmis pozdan (N, 17, 2) gelecek lokal poz uretir."""
        if self.sess is None:
            return np.repeat(p_gecmis[-1:], self.N, axis=0)
        x_dct = self._ml_dct_girdi(p_gecmis)
        y_hat = self.sess.run(None, {self.girdi_adi: x_dct})[0]
        return self._ml_dct_cikti(x_dct, y_hat)

    def _ml_lokal_ongor_toplu(self, p_listesi: Sequence[np.ndarray]) -> List[np.ndarray]:
        """``_ml_lokal_ongor``'un cok kisilik surumu; sonuc kisi kisi ayni. Toplu oturum varsa tek ``run``."""
        if self.sess_toplu is None or len(p_listesi) < 2:
            return [self._ml_lokal_ongor(p) for p in p_listesi]
        X = np.concatenate([self._ml_dct_girdi(p) for p in p_listesi], axis=0)  # (B, 34, 1, K)
        Y = self.sess_toplu.run(None, {self.girdi_adi: X})[0]
        return [self._ml_dct_cikti(X[b:b + 1], Y[b:b + 1]) for b in range(len(p_listesi))]

    def ongor(
        self,
        gecmis_ham_poz: np.ndarray,
        mod: str = "hibrit",
        fps: Optional[float] = None,
    ) -> Tuple[np.ndarray, Dict[str, float]]:
        """(T, 17, 2) ham 2B poz gecmisinden (N, 17, 2) gelecek 2B poz ve q90 belirsizlik dondurur.

        Modlar (4'lu ablasyon):
            - "zero_vel": son kareyi sabit tutar.
            - "kalman": yalniz Singer Kalman kok otelemesi (lokal poz sabit).
            - "ml_only": yalniz 2B DCT-MLP lokal poz (kok sabit, kemik projeksiyonu yok).
            - "hibrit": Singer Kalman kok (+ varsa ogrenilmis kok duzeltmesi) + 2B DCT-MLP lokal poz
              + kemik projeksiyonu.
            - "kok_ag": Kalman + ogrenilmis kok duzeltmesi (lokal poz sabit; ablasyon icin).
        """
        k = np.asarray(gecmis_ham_poz, dtype=np.float32)
        if k.shape != (self.T, 17, 2):
            raise ValueError(f"Beklenen sekil ({self.T}, 17, 2), gelen: {k.shape}")

        dt_kare = 1.0 / float(fps or self.fps)
        kok = 0.5 * (k[:, 11, :] + k[:, 12, :])
        omuz = 0.5 * (k[:, 5, :] + k[:, 6, :])
        olcek = float(max(np.median(np.linalg.norm(omuz - kok, axis=-1)), 1e-6))
        p_norm = (k - kok[:, None, :]) / olcek

        if mod == "zero_vel":
            gelecek = np.repeat(k[-1:], self.N, axis=0)
            return gelecek, self._belirsizlik_piksel(olcek)

        # Singer Kalman kok tahmini
        alpha = float(self.kalibrasyon.get("singer_alpha_s_inv", 2.0))
        if bool(self.kalibrasyon.get("singer_r_uyarlanir", True)):
            r_kok = olcum_gurultusu_tahmini(
                kok,
                carpan=float(self.kalibrasyon.get("singer_r_carpan", 2.0)),
                taban=float(self.kalibrasyon.get("singer_r_taban_px2", 0.25)),
            )
        else:
            r_kok = max((olcek * 0.04) ** 2, 1.0)
        kok_gel = singer_kok_ongor(
            kok, dt_kare, self.N, alpha=alpha,
            sigma_a=max(olcek * float(self.kalibrasyon.get("singer_sigma_olcek", 0.4)), 2.0), r=r_kok,
        )

        if mod in ("hibrit", "kok_ag") and self._kok_ag_uygun(dt_kare):
            kok_gel = self.kok_ag.duzelt(kok[None], kok_gel[None].astype(np.float32), np.array([olcek]))[0]
        if mod in ("kalman", "kok_ag"):
            lokal_gel = np.repeat(p_norm[-1:], self.N, axis=0)
            gelecek = kok_gel[:, None, :] + lokal_gel * olcek
            return gelecek.astype(np.float32), self._belirsizlik_piksel(olcek)

        lokal_ml = self._ml_lokal_ongor(p_norm)
        self._son_tekil_lokal = lokal_ml
        if mod == "ml_only":
            kok_sabit = np.repeat(kok[-1:], self.N, axis=0)
            gelecek = kok_sabit[:, None, :] + lokal_ml * olcek
            return gelecek.astype(np.float32), self._belirsizlik_piksel(olcek)

        # Varsayilan: "hibrit" (Singer Kalman kok + 2B DCT-MLP + Kemik Projeksiyonu)
        ref_kemikler = medyan_kemik_uzunluklari(p_norm)
        lokal_proj = kemik_uzunlugu_projeksiyonu(lokal_ml, ref_kemikler, max_eklem_hiz=0.65)
        gelecek = kok_gel[:, None, :] + lokal_proj * olcek
        return gelecek.astype(np.float32), self._belirsizlik_piksel(olcek)

    def ongor_toplu(
        self,
        gecmisler: Sequence[np.ndarray],
        fps: Optional[float] = None,
        ml_onbellek: Optional[Sequence[Optional[np.ndarray]]] = None,
    ) -> List[Tuple[np.ndarray, Dict[str, float]]]:
        """Birden cok yaya icin "hibrit" ongoru; ``ongor(.., mod="hibrit")`` ile ayni sonuc.

        Kalman, medyanlar ve kemik projeksiyonu kisi ekseninde vektorize edilir; yalniz DCT-MLP
        (TIDL derlemesi sabit batch=1) kisi basina cagrilir. Kalabalikta CPU suresi kisi
        sayisiyla neredeyse sabit kalir.

        ``ml_onbellek`` verilirse, None olmayan girdiler icin DCT-MLP cagrilmaz; verilen (N, 17, 2)
        normalize lokal ongoru kullanilir (kalabalikta modeli kare atlayarak calistirmak icin).
        Hesaplanan lokal ongoruler ``self.son_lokal_ml`` listesinde dondurulur.
        """
        self.son_lokal_ml: List[np.ndarray] = []
        if len(gecmisler) == 0:
            return []
        if len(gecmisler) == 1 and not (ml_onbellek and ml_onbellek[0] is not None):
            # tek kiside vektorizasyonun sabit maliyeti kazanci asar
            sonuc = self.ongor(gecmisler[0], mod="hibrit", fps=fps)
            self.son_lokal_ml = [self._son_tekil_lokal]
            return [sonuc]
        if isinstance(gecmisler, np.ndarray) and gecmisler.ndim == 4:
            k = np.ascontiguousarray(gecmisler, dtype=np.float32)  # or. takipci.gecmis_yeniden_toplu ciktisi
        else:
            k = np.stack([np.asarray(g, dtype=np.float32) for g in gecmisler])
        if k.shape[1:] != (self.T, 17, 2):
            raise ValueError(f"Beklenen sekil (B, {self.T}, 17, 2), gelen: {k.shape}")
        dt_kare = 1.0 / float(fps or self.fps)
        kok = 0.5 * (k[:, :, 11, :] + k[:, :, 12, :])  # (B, T, 2)
        omuz = 0.5 * (k[:, :, 5, :] + k[:, :, 6, :])
        olcek = np.maximum(np.median(np.linalg.norm(omuz - kok, axis=-1), axis=1), 1e-6)  # (B,)
        p_norm = (k - kok[:, :, None, :]) / olcek[:, None, None, None]

        alpha = float(self.kalibrasyon.get("singer_alpha_s_inv", 2.0))
        if bool(self.kalibrasyon.get("singer_r_uyarlanir", True)):
            carpan = float(self.kalibrasyon.get("singer_r_carpan", 2.0))
            taban = float(self.kalibrasyon.get("singer_r_taban_px2", 0.25))
            z = kok.astype(np.float64)
            if z.shape[1] < 4:
                r_kok = np.full(len(k), taban * carpan)
            else:
                d2 = np.diff(z, n=2, axis=1)
                s = 1.4826 * np.median(np.abs(d2 - np.median(d2, axis=1, keepdims=True)), axis=1)  # (B, 2)
                r_kok = carpan * np.maximum(np.mean(s ** 2, axis=1) / 6.0, taban)
        else:
            r_kok = np.maximum((olcek * 0.04) ** 2, 1.0)
        sigma = np.maximum(olcek * float(self.kalibrasyon.get("singer_sigma_olcek", 0.4)), 2.0)
        kok_gel = singer_kok_ongor_toplu(kok, dt_kare, self.N, alpha, sigma, r_kok)  # (B, N, 2)
        if self._kok_ag_uygun(dt_kare):
            kok_gel = self.kok_ag.duzelt(kok, kok_gel.astype(np.float32), olcek)

        gerek = [b for b in range(len(p_norm)) if not (ml_onbellek is not None and ml_onbellek[b] is not None)]
        hesaplanan = dict(zip(gerek, self._ml_lokal_ongor_toplu([p_norm[b] for b in gerek])))
        lokal_ml = np.stack([hesaplanan[b] if b in hesaplanan else ml_onbellek[b]
                             for b in range(len(p_norm))])  # (B, N, 17, 2)
        self.son_lokal_ml = list(lokal_ml)
        lokal_proj = kemik_uzunlugu_projeksiyonu_toplu(lokal_ml, p_norm, max_eklem_hiz=0.65)
        gelecek = kok_gel[:, :, None, :] + lokal_proj * olcek[:, None, None, None].astype(np.float32)
        return [(gelecek[b].astype(np.float32), self._belirsizlik_piksel(float(olcek[b]))) for b in range(len(k))]

    def _kok_ag_uygun(self, dt_kare: float) -> bool:
        return self.kok_ag is not None and self.kok_ag.N == self.N and abs(1.0 / dt_kare - KokAg.FPS) < 0.5

    def _belirsizlik_piksel(self, olcek: float) -> Dict[str, float]:
        q90 = self.kalibrasyon.get("q90_govde_olcek", {"0.5": 0.25, "1.0": 0.45, "2.0": 0.75})
        return {str(h): float(v) * olcek for h, v in q90.items()}
