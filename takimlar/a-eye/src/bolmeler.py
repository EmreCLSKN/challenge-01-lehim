"""Tepsi gözlerini bulma: segmentasyon maskesinden tepsiyi çıkarır, okul tepsisi şablonunu
üstüne oturtur ve her göz için yemek kaplama oranını hesaplar.

Şablon, okulun 5 gözlü tepsisidir. Tepsi dikey tutulup çatal gözü alta getirildiğinde:
    sol üst küçük göz, sol uzun göz, sağ üst büyük göz, sağ alt büyük göz, altta çatal gözü.
Koordinatlar tepsinin dış dikdörtgenine göre 0-1 aralığındadır (x kısa kenar, y uzun kenar).
Kamera tepsiyi hangi açıyla görürse görsün, en küçük dış dikdörtgen bulunur ve şablonun iki
olası yönünden (0° / 180°) çatal gözünde ve göz duvarlarında en az yemek olanı seçilir.
"""
from __future__ import annotations

import cv2
import numpy as np

TEPSI, YEMEK = 1, 2

# (ad, x0, y0, x1, y1): dikey tepsi, çatal gözü altta
SABLON = [
    ("sol_ust", 0.06, 0.06, 0.36, 0.34),
    ("sol_uzun", 0.05, 0.38, 0.37, 0.82),
    ("sag_ust", 0.41, 0.05, 0.96, 0.41),
    ("sag_alt", 0.41, 0.44, 0.97, 0.82),
    ("catal", 0.04, 0.86, 0.96, 0.98),
]
GOZ_ADLARI = [g[0] for g in SABLON]
SABLON_EN_BOY = 0.68  # tepsi kısa kenar / uzun kenar (test fotoğraflarından)
_KOSE = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])
_ICE = 0.06  # duvarlara değmemek için gözü her yandan bu oranda daralt


def _alan(p: np.ndarray) -> float:
    x, y = p[:, 0], p[:, 1]
    return float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


class GozAnalizi:
    """Kareden kareye yönü koruyan göz analizcisi."""

    def __init__(self, en_az_tepsi: float = 0.06):
        self.en_az_tepsi = en_az_tepsi
        self._onceki_catal = None

    def tepsi_dortgeni(self, maske: np.ndarray):
        ikili = (maske > 0).astype(np.uint8)
        ikili = cv2.morphologyEx(ikili, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        n, cc, st, _ = cv2.connectedComponentsWithStats(ikili)
        if n < 2:
            return None
        en = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
        if st[en, cv2.CC_STAT_AREA] < self.en_az_tepsi * maske.size:
            return None
        kont, _ = cv2.findContours((cc == en).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        kutu = cv2.boxPoints(cv2.minAreaRect(max(kont, key=cv2.contourArea))).astype(np.float32)
        if _alan(kutu) < 0:
            kutu = kutu[::-1].copy()
        return kutu

    def adaylar(self, kutu: np.ndarray):
        """Dört köşe sırası (0/90/180/270°). Kısa kenarı üstte olmayan sıralar, en-boy cezasıyla
        yine denenir: tepsi kadrajda kırpılınca dikdörtgen kareye yaklaşabilir."""
        return [np.roll(kutu, -s, axis=0) for s in range(4)]

    @staticmethod
    def goz_cokgenleri(dortgen: np.ndarray):
        H = cv2.getPerspectiveTransform(_KOSE, dortgen.astype(np.float32))
        cokgenler = []
        for _, x0, y0, x1, y1 in SABLON:
            dx, dy = (x1 - x0) * _ICE, (y1 - y0) * _ICE
            p = np.float32([[x0 + dx, y0 + dy], [x1 - dx, y0 + dy], [x1 - dx, y1 - dy], [x0 + dx, y1 - dy]])
            cokgenler.append(cv2.perspectiveTransform(p[None], H)[0])
        return cokgenler

    @staticmethod
    def olc(maske: np.ndarray, cokgenler):
        sonuc = []
        for c in cokgenler:
            m = np.zeros(maske.shape, np.uint8)
            cv2.fillPoly(m, [np.round(c).astype(np.int32)], 1)
            ic = m > 0
            toplam = int(ic.sum())
            yemek = int((ic & (maske == YEMEK)).sum())
            sonuc.append(yemek / toplam if toplam else 0.0)
        return sonuc

    @staticmethod
    def duvar_orani(maske: np.ndarray, cokgenler) -> float:
        """Yemeğin, dört yemek gözünün dışında (duvarda) kalan payı: şablon ters oturunca artar."""
        goz = np.zeros(maske.shape, np.uint8)
        for c in cokgenler[:-1]:
            cv2.fillPoly(goz, [np.round(c).astype(np.int32)], 1)
        yemek = maske == YEMEK
        return float((yemek & (goz == 0)).sum() / max(1, yemek.sum()))

    def analiz(self, maske: np.ndarray):
        """Dönüş: (gözlerin görüntüdeki çokgenleri, göz başına yemek kaplama oranı) ya da None."""
        kutu = self.tepsi_dortgeni(maske)
        if kutu is None:
            self._onceki_catal = None
            return None
        secenekler = []
        for d in self.adaylar(kutu):
            cg = self.goz_cokgenleri(d)
            oran = self.olc(maske, cg)
            merkez = cg[-1].mean(0)
            en, boy = np.linalg.norm(d[1] - d[0]), np.linalg.norm(d[2] - d[1])
            ceza = oran[-1] + self.duvar_orani(maske, cg) + 0.6 * abs(np.log(max(en, 1e-3) / max(boy, 1e-3) / SABLON_EN_BOY))
            if self._onceki_catal is not None:  # önceki yönü koru, titremeyi önle
                ceza += 0.15 * min(1.0, np.linalg.norm(merkez - self._onceki_catal) / max(maske.shape))
            secenekler.append((ceza, cg, oran, merkez))
        _, cg, oran, merkez = min(secenekler, key=lambda s: s[0])
        self._onceki_catal = merkez
        return cg, oran
