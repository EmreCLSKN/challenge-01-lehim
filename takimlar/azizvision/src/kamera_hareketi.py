"""Kamera titremesi / sallanmasi telafisi: arka plan optik akisindan kareler arasi benzerlik donusumu.

Direk ustundeki sabit kamera ruzgarda sallanir veya titrer; bu hareket yaya izlerine "sahte hiz"
olarak girer ve Kalman/ongoru hatasini buyutur. Bu modul her karede:
  1. Goruntuyu kucultup (varsayilan 320 px genislik) griye cevirir,
  2. Yaya/arac kutularini maskeleyerek arka planda kose noktalari secer,
  3. Lucas-Kanade optik akisla bir onceki kareden izler,
  4. RANSAC ile 4 serbestlik dereceli benzerlik donusumu (oteleme + donme + olcek) kestirir.
Donus: onceki kare koordinatlarini simdiki kare koordinatlarina tasiyan 2x3 afin matris (tam cozunurluk).
Ek donanim (jiroskop/IMU) gerektirmez; Cortex-A53'te ~2-4 ms.
"""

from __future__ import annotations

from collections import deque
from typing import Iterable, Optional, Sequence, Tuple

import cv2
import numpy as np

BIRIM = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)


def afin_uygula(M: np.ndarray, noktalar: np.ndarray) -> np.ndarray:
    """(..., 2) noktalara 2x3 afin donusum uygular."""
    p = np.asarray(noktalar, dtype=np.float64)
    out = p @ M[:, :2].T + M[:, 2]
    return out.astype(np.asarray(noktalar).dtype if np.asarray(noktalar).dtype.kind == "f" else np.float32)


def afin_birlestir(M2: np.ndarray, M1: np.ndarray) -> np.ndarray:
    """Once M1 sonra M2 uygulayan 2x3 afin matris."""
    A = np.vstack([M2, [0.0, 0.0, 1.0]]) @ np.vstack([M1, [0.0, 0.0, 1.0]])
    return A[:2]


class KameraHareketi:
    """Ardisik karelerden kamera (ego/titreme) hareketini kestirir."""

    def __init__(
        self,
        olcek_genislik: int = 320,
        max_kose: int = 200,
        min_ic_nokta: int = 12,
        ransac_esik_px: float = 1.5,
        maske_pay: float = 0.15,
        pencere: int = 10,
        esik_oran: float = 0.0008,
        izleme_aralik: int = 1,
    ) -> None:
        self.olcek_genislik = int(olcek_genislik)
        self.max_kose = int(max_kose)
        self.min_ic_nokta = int(min_ic_nokta)
        self.ransac_esik_px = float(ransac_esik_px)
        self.maske_pay = float(maske_pay)
        self._onceki: Optional[np.ndarray] = None
        self._onceki_maske: Optional[np.ndarray] = None
        self._s = 1.0
        self.son_ic_nokta = 0
        self.son_gecerli = False
        self._buyuklukler: "deque[float]" = deque(maxlen=int(pencere))
        self.esik_oran = float(esik_oran)
        self._W = 0
        # Titreme yokken optik akis yalniz her ``izleme_aralik`` karede bir (ardisik iki kare
        # arasinda) olculur; titreme algilaninca her karede olculur. Sabit kamerada donusum zaten
        # uygulanmadigindan sonuc degismez, CPU maliyeti ~1/izleme_aralik olur.
        self.izleme_aralik = max(1, int(izleme_aralik))
        self._sayac = 0

    @staticmethod
    def hareket_buyuklugu(M: np.ndarray, W: int, H: int) -> float:
        """Donusumun goruntu merkezini kac piksel tasidigi."""
        c = np.array([W / 2.0, H / 2.0])
        return float(np.linalg.norm(M[:, :2] @ c + M[:, 2] - c))

    @property
    def titreme_rms_px(self) -> float:
        return float(np.sqrt(np.mean(np.square(self._buyuklukler)))) if self._buyuklukler else 0.0

    @property
    def titreme_var(self) -> bool:
        """Son karelerdeki RMS kamera hareketi esigi (goruntu genisliginin orani) asiyor mu.

        JAAD sabit kamera karelerinde olculen dagilim: p50 0,51 px, p90 1,04 px (1920 px);
        hafif titreme 2,6 px. Esik 0,0008*W (~1,5 px): sabit kamerada telafinin ~%2,5'lik
        bedeli odenmez, titreyen kamerada telafi devreye girer.
        """
        return self._W > 0 and self.titreme_rms_px > self.esik_oran * self._W

    def sifirla(self) -> None:
        self._onceki = None
        self._onceki_maske = None

    def _maske(self, shape: Tuple[int, int], kutular: Optional[Iterable[Sequence[float]]]) -> np.ndarray:
        h, w = shape
        m = np.full((h, w), 255, dtype=np.uint8)
        if kutular is not None:
            for k in kutular:
                x1, y1, x2, y2 = [float(v) * self._s for v in k[:4]]
                px, py = self.maske_pay * (x2 - x1), self.maske_pay * (y2 - y1)
                cv2.rectangle(
                    m,
                    (int(max(0, x1 - px)), int(max(0, y1 - py))),
                    (int(min(w - 1, x2 + px)), int(min(h - 1, y2 + py))),
                    0,
                    -1,
                )
        return m

    def guncelle(self, bgr: np.ndarray, kutular: Optional[Iterable[Sequence[float]]] = None) -> np.ndarray:
        """Yeni kareyi isler; onceki->simdiki 2x3 afin donusumu dondurur (ilk karede birim)."""
        H, W = bgr.shape[:2]
        self._s = min(1.0, self.olcek_genislik / float(W))
        kucuk = cv2.resize(bgr, (max(2, int(round(W * self._s))), max(2, int(round(H * self._s)))),
                           interpolation=cv2.INTER_AREA) if self._s < 1.0 else bgr
        gri = cv2.cvtColor(kucuk, cv2.COLOR_BGR2GRAY) if kucuk.ndim == 3 else kucuk
        maske = self._maske(gri.shape, kutular)
        M = BIRIM.copy()
        self.son_gecerli = False
        self.son_ic_nokta = 0
        self._sayac += 1
        olc = self.izleme_aralik <= 1 or self.titreme_var or (self._sayac % self.izleme_aralik == 0)
        if olc and self._onceki is not None and self._onceki.shape == gri.shape:
            p0 = cv2.goodFeaturesToTrack(self._onceki, self.max_kose, 0.01, 7, mask=self._onceki_maske)
            if p0 is not None and len(p0) >= self.min_ic_nokta:
                p1, st, _ = cv2.calcOpticalFlowPyrLK(self._onceki, gri, p0, None, winSize=(21, 21), maxLevel=3)
                iyi = st.reshape(-1) == 1
                if iyi.sum() >= self.min_ic_nokta:
                    A, ic = cv2.estimateAffinePartial2D(
                        p0[iyi], p1[iyi], method=cv2.RANSAC, ransacReprojThreshold=self.ransac_esik_px,
                        maxIters=500, confidence=0.99,
                    )
                    if A is not None and ic is not None and int(ic.sum()) >= self.min_ic_nokta:
                        M = A.astype(np.float64)
                        M[:, 2] /= self._s  # kucuk goruntu otelemesini tam cozunurluge tasi
                        self.son_ic_nokta = int(ic.sum())
                        self.son_gecerli = True
        self._onceki = gri
        self._onceki_maske = maske
        self._W = W
        if self.son_gecerli:
            self._buyuklukler.append(self.hareket_buyuklugu(M, W, H))
        return M
