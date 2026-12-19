"""Tahta geometrisi: köşe sıralama, perspektif düzeltme ve 64 kareyi kesme.

Kural: düzeltilmiş görüntüde sol üst köşe a8, sağ üst h8, sağ alt h1, sol alt a1'dir.
Köşeler bu sırayla verilirse (kalibrasyon) yön sorunu olmaz. Sırası bilinmeyen köşeler için
`koseleri_sirala` görüntüdeki sol üstten saat yönünde sıralar; yön sonra ayrıca belirlenir.
"""
from __future__ import annotations

import cv2
import numpy as np

SINIFLAR = ["bos",
            "beyaz_piyon", "beyaz_at", "beyaz_fil", "beyaz_kale", "beyaz_vezir", "beyaz_sah",
            "siyah_piyon", "siyah_at", "siyah_fil", "siyah_kale", "siyah_vezir", "siyah_sah"]
SEMBOL_SINIF = {"P": "beyaz_piyon", "N": "beyaz_at", "B": "beyaz_fil", "R": "beyaz_kale", "Q": "beyaz_vezir",
                "K": "beyaz_sah", "p": "siyah_piyon", "n": "siyah_at", "b": "siyah_fil", "r": "siyah_kale",
                "q": "siyah_vezir", "k": "siyah_sah"}
SINIF_SEMBOL = {v: k for k, v in SEMBOL_SINIF.items()}
SUTUNLAR = "abcdefgh"

# Varsayılan kesim ayarları: kare 64 px, her yanda yarım kare bağlam (kesit 128x128).
# Taşların tepesi komşu kareye taşabildiği için bağlam şart.
KARE_PX = 64
KENAR = 0.5


def koseleri_sirala(noktalar) -> np.ndarray:
    """4 noktayı görüntüde sol üst, sağ üst, sağ alt, sol alt sırasına koyar."""
    p = np.asarray(noktalar, dtype=np.float32).reshape(4, 2)
    merkez = p.mean(axis=0)
    aci = np.arctan2(p[:, 1] - merkez[1], p[:, 0] - merkez[0])
    p = p[np.argsort(aci)]  # görüntü koordinatında saat yönü, sol üstten başlamayabilir
    bas = int(np.argmin(p.sum(axis=1)))  # x+y en küçük: sol üst
    return np.roll(p, -bas, axis=0)


def homografi(koseler, kare_px: int = KARE_PX, kenar: float = KENAR) -> tuple[np.ndarray, int]:
    """Köşeler (a8, h8, h1, a1 sırasıyla) → düzeltilmiş görüntüye homografi ve görüntü boyu."""
    k = kenar * kare_px
    tahta = 8 * kare_px
    hedef = np.float32([[k, k], [k + tahta, k], [k + tahta, k + tahta], [k, k + tahta]])
    H = cv2.getPerspectiveTransform(np.float32(koseler), hedef)
    return H, int(round(tahta + 2 * k))


def duzlestir(goruntu, koseler, kare_px: int = KARE_PX, kenar: float = KENAR) -> np.ndarray:
    H, boy = homografi(koseler, kare_px, kenar)
    return cv2.warpPerspective(goruntu, H, (boy, boy), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)


def kare_kesitleri(duz, kare_px: int = KARE_PX, kenar: float = KENAR) -> list[np.ndarray]:
    """Düzeltilmiş görüntüden 64 kesit; sıra a8, b8, ..., h8, a7, ..., h1 (satır satır)."""
    boy = int(round((1 + 2 * kenar) * kare_px))
    out = []
    for satir in range(8):
        for sutun in range(8):
            x, y = sutun * kare_px, satir * kare_px
            out.append(duz[y:y + boy, x:x + boy])
    return out


def kare_adi(indeks: int) -> str:
    """kare_kesitleri sırasındaki indeks → 'e4' gibi kare adı."""
    satir, sutun = divmod(indeks, 8)
    return f"{SUTUNLAR[sutun]}{8 - satir}"


def fen_tahta(fen: str) -> dict[str, str]:
    """FEN'in taş kısmı → {'e1': 'K', ...} (boş kareler yok)."""
    tahta = {}
    for i, sira in enumerate(fen.split()[0].split("/")):
        sutun = 0
        for c in sira:
            if c.isdigit():
                sutun += int(c)
            else:
                tahta[f"{SUTUNLAR[sutun]}{8 - i}"] = c
                sutun += 1
    return tahta


def fen_etiketleri(fen: str) -> list[str]:
    """64 karenin sınıf adı, kare_kesitleri sırasıyla."""
    t = fen_tahta(fen)
    return [SEMBOL_SINIF.get(t.get(kare_adi(i), ""), "bos") for i in range(64)]


def etiketlerden_fen(etiketler: list[str]) -> str:
    """64 sınıf adı (kare_kesitleri sırası) → FEN taş kısmı."""
    siralar = []
    for satir in range(8):
        s, bos = "", 0
        for sutun in range(8):
            e = etiketler[satir * 8 + sutun]
            if e == "bos":
                bos += 1
            else:
                s += (str(bos) if bos else "") + SINIF_SEMBOL[e]
                bos = 0
        siralar.append(s + (str(bos) if bos else ""))
    return "/".join(siralar)
