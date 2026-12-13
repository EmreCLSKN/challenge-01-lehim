"""Asama 3: Yol homografisi, serit poligonu ve Yaya-Arac TTC erken uyari motoru."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np


@dataclass
class TTCUyari:
    yaya_id: int
    arac_id: int
    ttc_s: float
    seviye: str                              # "GUVENLI", "DIKKAT", "TEHLIKE"
    kesisim_noktasi: Tuple[float, float]
    serit_icinde: bool


def nokta_poligon_icinde(nokta: Tuple[float, float], poligon: Sequence[Tuple[float, float]]) -> bool:
    """Isin dokumu (ray casting) ile (x, y) noktasinin poligon icinde olup olmadigini doner."""
    if len(poligon) < 3:
        return True
    x, y = nokta
    icinde = False
    n = len(poligon)
    j = n - 1
    for i in range(n):
        xi, yi = poligon[i]
        xj, yj = poligon[j]
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / ((yj - yi) + 1e-12) + xi):
            icinde = not icinde
        j = i
    return icinde


def nokta_kutu_mesafe(
    nokta: Tuple[float, float], kutu: Tuple[float, float, float, float]
) -> float:
    x, y = nokta
    x1, y1, x2, y2 = kutu
    dx = max(x1 - x, 0.0, x - x2)
    dy = max(y1 - y, 0.0, y - y2)
    return math.hypot(dx, dy)


def yaya_ayak_noktasi(poz_17x2: np.ndarray) -> Tuple[float, float]:
    """17 eklemli pozdan ayak bilekleri (15, 16) orta noktasini verir."""
    p = np.asarray(poz_17x2, dtype=np.float32)
    ayak = 0.5 * (p[15] + p[16])
    return float(ayak[0]), float(ayak[1])


class GuvenlikMotoru:
    """Tahmin edilen yaya hayalet iskeleti ile arac rotasi arasindaki TTC'yi hesaplar."""

    def __init__(
        self,
        serit_poligonlari: Optional[List[List[Tuple[float, float]]]] = None,
        homografi: Optional[np.ndarray] = None,
        fps: float = 20.0,
        uyari_esigi_s: float = 2.0,
        kritik_esigi_s: float = 1.0,
        guvenlik_tampon_px: float = 18.0,
    ) -> None:
        self.serit_poligonlari = serit_poligonlari or []
        self.homografi = np.asarray(homografi, dtype=np.float64) if homografi is not None else None
        self.fps = float(fps)
        self.uyari_esigi_s = float(uyari_esigi_s)
        self.kritik_esigi_s = float(kritik_esigi_s)
        self.guvenlik_tampon_px = float(guvenlik_tampon_px)
        self.gecikmeli_iz: Deque[Dict[int, np.ndarray]] = deque(maxlen=int(round(self.fps)))

    def _serit_icinde_mi(self, nokta: Tuple[float, float]) -> bool:
        if not self.serit_poligonlari:
            return True
        return any(nokta_poligon_icinde(nokta, poly) for poly in self.serit_poligonlari)

    def degerlendir(
        self,
        yaya_ongoruler: Dict[int, Tuple[np.ndarray, Dict[str, float]]],
        arac_kutulari_fn: Dict[int, object],
        ufuk_adimlari: Sequence[int] = (4, 9, 14, 19, 29, 39),
    ) -> List[TTCUyari]:
        """Her yaya-arac cifti icin en erken carpisma suresini (TTC) hesaplar.

        Args:
            yaya_ongoruler: {yaya_id: (gelecek_poz (N, 17, 2), belirsizlik_px dict)}
            arac_kutulari_fn: {arac_id: dt -> ((x1,y1,x2,y2), (sx,sy))}
            ufuk_adimlari: kontrol edilecek gelecek kare indeksleri (0-tabanli, 20 FPS).
        """
        uyarilar: List[TTCUyari] = []
        # 1.0 sn gecikmeli hayalet izini sakla (canli dogrulama icin)
        if yaya_ongoruler:
            self.gecikmeli_iz.append(
                {yid: poz[min(19, len(poz) - 1)].copy() for yid, (poz, _) in yaya_ongoruler.items()}
            )

        for yid, (gelecek_poz, belirsizlik) in yaya_ongoruler.items():
            N = len(gelecek_poz)
            for aid, kutu_fn in arac_kutulari_fn.items():
                en_erken_ttc: Optional[float] = None
                kesisim = (0.0, 0.0)
                seritte = False

                for idx in ufuk_adimlari:
                    if idx >= N:
                        continue
                    dt = (idx + 1) / self.fps
                    ayak = yaya_ayak_noktasi(gelecek_poz[idx])
                    kutu, (sx, sy) = kutu_fn(dt)

                    # Ufka gore conformal belirsizlik yaricapi
                    if dt <= 0.6:
                        q_r = float(belirsizlik.get("0.5", 12.0))
                    elif dt <= 1.2:
                        q_r = float(belirsizlik.get("1.0", 20.0))
                    else:
                        q_r = float(belirsizlik.get("2.0", 30.0))

                    esik_mesafe = self.guvenlik_tampon_px + 0.5 * q_r + 0.5 * math.hypot(sx, sy)
                    mesafe = nokta_kutu_mesafe(ayak, kutu)
                    serit_ok = self._serit_icinde_mi(ayak)

                    if mesafe <= esik_mesafe and serit_ok:
                        en_erken_ttc = dt
                        kesisim = ayak
                        seritte = True
                        break

                if en_erken_ttc is not None and en_erken_ttc <= self.uyari_esigi_s:
                    seviye = "TEHLIKE" if en_erken_ttc <= self.kritik_esigi_s else "DIKKAT"
                    uyarilar.append(
                        TTCUyari(
                            yaya_id=yid,
                            arac_id=aid,
                            ttc_s=round(en_erken_ttc, 2),
                            seviye=seviye,
                            kesisim_noktasi=kesisim,
                            serit_icinde=seritte,
                        )
                    )

        uyarilar.sort(key=lambda u: u.ttc_s)
        return uyarilar
