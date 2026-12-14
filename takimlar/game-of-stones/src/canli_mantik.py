"""Canlı demonun karar mantığı: nesne/sabitlik kapısı ve kare oylaması.

Kamera ve OpenCV'den bağımsızdır (yalnızca numpy); bu yüzden kartsız test edilebilir
(tests/test_canli_mantik.py). Akış, kare başına:

  1. Nesne var mı? Küçültülmüş renkli kare, boş ışık kutusunun referans karesiyle karşılaştırılır.
     Kutu boşsa çıkarım yapılmaz ve oylama sıfırlanır.
  2. Sabit mi? Ardışık kareler arasındaki fark `sabit_kare` boyunca eşiğin altında
     kalmadıkça (el kadrajdayken, nesne oynarken) çıkarım yapılmaz ve oylama sıfırlanır.
  3. Nesne sabitken her karede çıkarım yapılır; son `pencere` kararın çoğunluğu
     gösterilir. Böylece karar titremez ve eski nesnenin oyları yenisine karışmaz.
"""
from __future__ import annotations

import time
from collections import Counter, deque
from typing import Callable

import numpy as np

import karar

BOS, HAREKETLI, SABIT = "bos", "hareketli", "sabit"


class KareKapisi:
    """Küçültülmüş karelerden kutunun durumunu çıkarır: "bos", "hareketli" ya da "sabit".

    Kare gri (H x W) ya da renkli (H x W x 3) olabilir. Renkli kare önerilir: zeminle aynı
    parlaklıktaki renkli bir nesne (ör. koyu zeminde kahverengi cam) griye çevrilince kaybolur.

    Ölçüt, değişen piksellerin oranıdır: bir piksel, farkı `piksel_esigi`'ni (0-255) aşarsa
    "değişmiş" sayılır. Ortalama fark yerine oran kullanılır; böylece karenin küçük bir
    kısmını kaplayan nesne de algılanır ve kamera gürültüsü (piksel başına birkaç düzey)
    nesne ya da hareket sayılmaz.
      - boş kutu referansına göre değişen oran > `nesne_orani`  -> nesne var
      - önceki kareye göre değişen oran   > `hareket_orani`  -> nesne oynuyor
    Referans verilmezse ilk kare boş kutu kabul edilir; uygulama kutu boşken başlatılmalı ya
    da referans yeniden alınmalıdır.
    """

    def __init__(self, piksel_esigi: float = 25.0, nesne_orani: float = 0.02,
                 hareket_orani: float = 0.01, sabit_kare: int = 3):
        self.piksel_esigi = piksel_esigi
        self.nesne_orani = nesne_orani
        self.hareket_orani = hareket_orani
        self.sabit_kare = sabit_kare
        self.referans: np.ndarray | None = None
        self.onceki: np.ndarray | None = None
        self.sabit_sayac = 0

    def degisen_oran(self, a: np.ndarray, b: np.ndarray) -> float:
        fark = np.abs(a - b)
        if fark.ndim == 3:  # renkli kare: herhangi bir kanalı değişen piksel değişmiş sayılır
            fark = fark.max(axis=-1)
        return float(np.mean(fark > self.piksel_esigi))

    def referans_al(self, kare: np.ndarray) -> None:
        self.referans = np.asarray(kare, dtype=np.float32).copy()
        self.sabit_sayac = 0

    def guncelle(self, kare: np.ndarray) -> str:
        kare = np.asarray(kare, dtype=np.float32)
        if self.referans is None:
            self.referans_al(kare)
        onceki, self.onceki = self.onceki, kare
        if self.degisen_oran(kare, self.referans) <= self.nesne_orani:
            self.sabit_sayac = 0
            return BOS
        if onceki is None or self.degisen_oran(kare, onceki) > self.hareket_orani:
            self.sabit_sayac = 0
        else:
            self.sabit_sayac += 1
        return SABIT if self.sabit_sayac >= self.sabit_kare else HAREKETLI


class Oylama:
    """Son `pencere` kararın çoğunluğu; çoğunluk (pencere // 2 + 1 oy) yoksa None."""

    def __init__(self, pencere: int):
        self.oylar: deque[str] = deque(maxlen=pencere)
        self.cogunluk = pencere // 2 + 1

    def ekle(self, oy: str) -> str | None:
        self.oylar.append(oy)
        kazanan, sayi = Counter(self.oylar).most_common(1)[0]
        return kazanan if sayi >= self.cogunluk else None

    def sifirla(self) -> None:
        self.oylar.clear()


class CanliKarar:
    """Kapı + model + oylama. `isle` her kare için ekranda gösterilecek durumu döndürür."""

    def __init__(self, siniflar: list[str], ayar: dict, kapi: KareKapisi, oylama: Oylama):
        self.siniflar = siniflar
        self.T = float(ayar["T"])
        self.esik = ayar["esik"]
        self.kapi = kapi
        self.oylama = oylama
        self.kesin: str | None = None

    def isle(self, kare: np.ndarray, model_cagir: Callable[[], np.ndarray]) -> dict:
        """`model_cagir` yalnızca nesne sabitken çağrılır ve ham logitleri döndürür."""
        durum = {"durum": self.kapi.guncelle(kare), "karar": None, "anlik_sinif": None,
                 "anlik_karar": None, "enerji": None, "guven": None, "cikarim_yapildi": False,
                 "cikarim_ms": None}
        if durum["durum"] != SABIT:
            self.oylama.sifirla()
            self.kesin = None
            return durum

        t0 = time.perf_counter()
        logit = np.asarray(model_cagir(), dtype=np.float64).reshape(-1)
        durum["cikarim_ms"] = (time.perf_counter() - t0) * 1000.0
        if logit.size != len(self.siniflar):
            raise ValueError(f"model çıktısı {logit.size} değer veriyor, siniflar.txt'de "
                             f"{len(self.siniflar)} sınıf var")
        sinif = self.siniflar[int(np.argmax(logit))]
        e = float(karar.enerji(logit, self.T))
        anlik = karar.karar_ver(sinif, e, self.esik)
        self.kesin = self.oylama.ekle(anlik)
        guven = float(np.max(karar.olasilik(logit, self.T)))  # sıcaklık ölçekli en yüksek olasılık
        durum.update(karar=self.kesin, anlik_sinif=sinif, anlik_karar=anlik, enerji=e, guven=guven,
                     cikarim_yapildi=True)
        return durum
