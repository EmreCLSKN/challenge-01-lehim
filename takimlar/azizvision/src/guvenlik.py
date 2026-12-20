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

        if not yaya_ongoruler or not arac_kutulari_fn:
            return uyarilar
        Ns = {len(p) for p, _ in yaya_ongoruler.values()}
        if len(Ns) == 1:
            return self._degerlendir_vektorel(yaya_ongoruler, arac_kutulari_fn, ufuk_adimlari, Ns.pop())

        # Arac kutusu ongorusu yayadan bagimsizdir: her (arac, ufuk) bir kez hesaplanir.
        kutu_onbellek: Dict[Tuple[int, int], Tuple[Tuple[float, float, float, float], Tuple[float, float]]] = {}
        for yid, (gelecek_poz, belirsizlik) in yaya_ongoruler.items():
            N = len(gelecek_poz)
            # Ayak noktalari (15, 16 orta noktasi) tum ufuklar icin bir kez; yaya_ayak_noktasi ile ayni deger
            _gp = np.asarray(gelecek_poz, dtype=np.float32)
            ayaklar = (0.5 * (_gp[:, 15] + _gp[:, 16])).tolist()
            for aid, kutu_fn_ham in arac_kutulari_fn.items():
                def kutu_fn(dt: float, _aid=aid, _fn=kutu_fn_ham):
                    anahtar = (_aid, int(round(dt * self.fps)))
                    if anahtar not in kutu_onbellek:
                        kutu_onbellek[anahtar] = _fn(dt)
                    return kutu_onbellek[anahtar]
                en_erken_ttc: Optional[float] = None
                kesisim = (0.0, 0.0)
                seritte = False

                for idx in ufuk_adimlari:
                    if idx >= N:
                        continue
                    dt = (idx + 1) / self.fps
                    ayak = (float(ayaklar[idx][0]), float(ayaklar[idx][1]))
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

    def _degerlendir_vektorel(
        self,
        yaya_ongoruler: Dict[int, Tuple[np.ndarray, Dict[str, float]]],
        arac_kutulari_fn: Dict[int, object],
        ufuk_adimlari: Sequence[int],
        N: int,
    ) -> List[TTCUyari]:
        """``degerlendir`` dongusunun (yaya x arac x ufuk) vektorel karsiligi; sonuc ve uyari sirasi ayni.

        Ayni formuller ve float64 aritmetigi kullanilir; her (yaya, arac) icin ilk eslesen ufuk, dongunun
        ``break`` ettigi ufuktur. Kalabalik ve cok aracli sahnede Python dongusu kartta ~3 ms/kare tutuyordu.
        """
        idxler = [int(i) for i in ufuk_adimlari if int(i) < N]
        if not idxler:
            return []
        dts = [(i + 1) / self.fps for i in idxler]
        yidler = list(yaya_ongoruler.keys())
        aidler = list(arac_kutulari_fn.keys())
        # Arac kutulari ve belirsizlikleri: (V, I)
        kutular = np.empty((len(aidler), len(idxler), 4), dtype=np.float64)
        sig = np.empty((len(aidler), len(idxler)), dtype=np.float64)
        for v, aid in enumerate(aidler):
            fn = arac_kutulari_fn[aid]
            for j, dt in enumerate(dts):
                kutu, (sx, sy) = fn(dt)
                kutular[v, j] = kutu
                sig[v, j] = math.hypot(sx, sy)
        # Yaya ayak noktalari (P, I, 2): yaya_ayak_noktasi ile ayni float32 deger, float64'e genisletilir
        G = np.stack([np.asarray(yaya_ongoruler[y][0], dtype=np.float32)[idxler] for y in yidler])
        ayak = (0.5 * (G[:, :, 15] + G[:, :, 16])).astype(np.float64)                  # (P, I, 2)
        # Ufka gore conformal belirsizlik yaricapi (P, I)
        q_r = np.empty((len(yidler), len(idxler)), dtype=np.float64)
        for p, y in enumerate(yidler):
            bel = yaya_ongoruler[y][1]
            for j, dt in enumerate(dts):
                if dt <= 0.6:
                    q_r[p, j] = float(bel.get("0.5", 12.0))
                elif dt <= 1.2:
                    q_r[p, j] = float(bel.get("1.0", 20.0))
                else:
                    q_r[p, j] = float(bel.get("2.0", 30.0))
        esik = self.guvenlik_tampon_px + 0.5 * q_r[:, None, :] + 0.5 * sig[None, :, :]   # (P, V, I)
        x, yv = ayak[:, None, :, 0], ayak[:, None, :, 1]
        dx = np.maximum(np.maximum(kutular[None, :, :, 0] - x, 0.0), x - kutular[None, :, :, 2])
        dy = np.maximum(np.maximum(kutular[None, :, :, 1] - yv, 0.0), yv - kutular[None, :, :, 3])
        isabet = np.hypot(dx, dy) <= esik                                                 # (P, V, I)
        if self.serit_poligonlari:
            serit = np.array([[self._serit_icinde_mi((float(ayak[p, j, 0]), float(ayak[p, j, 1])))
                               for j in range(len(idxler))] for p in range(len(yidler))], dtype=bool)
            isabet &= serit[:, None, :]
        uyarilar: List[TTCUyari] = []
        var = isabet.any(axis=2)
        ilk = isabet.argmax(axis=2)
        for p, yid in enumerate(yidler):
            for v, aid in enumerate(aidler):
                if not var[p, v]:
                    continue
                j = int(ilk[p, v])
                ttc = dts[j]
                if ttc <= self.uyari_esigi_s:
                    uyarilar.append(TTCUyari(
                        yaya_id=yid, arac_id=aid, ttc_s=round(ttc, 2),
                        seviye="TEHLIKE" if ttc <= self.kritik_esigi_s else "DIKKAT",
                        kesisim_noktasi=(float(ayak[p, j, 0]), float(ayak[p, j, 1])), serit_icinde=True,
                    ))
        uyarilar.sort(key=lambda u: u.ttc_s)
        return uyarilar
