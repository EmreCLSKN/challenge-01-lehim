"""Canlı demonun karar mantığı: nesne/sabitlik kapısı ve kare oylaması.

Kamera ve OpenCV'den bağımsızdır (yalnızca numpy); bu yüzden kartsız test edilebilir
(tests/test_canli_mantik.py). Akış, kare başına:

  1. Nesne var mı? Küçültülmüş renkli kare, boş ışık kutusunun referans karesiyle karşılaştırılır.
     Kutu boşsa çıkarım yapılmaz ve oylama sıfırlanır.
  2. Sabit mi? Ardışık kareler arasındaki fark `sabit_kare` boyunca eşiğin altında
     kalmadıkça (el kadrajdayken, nesne oynarken) çıkarım yapılmaz ve oylama sıfırlanır.
  3. Nesne sabitken her karede çıkarım yapılır; son `pencere` kararın çoğunluğu
     gösterilir. Böylece karar titremez ve eski nesnenin oyları yenisine karışmaz.
  4. Model tüm kareyi değil, referansa göre değişen piksellerden çıkarılan nesne kutusunu
     (`nesne_kutusu`, `kirp`) görür. Model sıkı kırpılmış nesne fotoğraflarıyla eğitildi;
     nesne karenin küçük bir kısmını kaplarken tüm kare verilirse doğruluk çok düşer.
"""
from __future__ import annotations

import math
import time
from collections import Counter, deque
from typing import Callable

import numpy as np

import karar

BOS, HAREKETLI, SABIT = "bos", "hareketli", "sabit"
# Nesne kutusu karenin büyük kısmını kaplıyor: nesne değil, kadrajda kişi, ışık değişimi ya da gürültü.
BUYUK_DEGISIM = "buyuk_degisim"

# Büyük karar kutusunun altındaki kısa yönlendirme (yalnızca arayüz; karar.py'nin 3'lü kararı
# değişmez). Renkler sıfır atık biriktirme ekipmanı renkleridir; DOA kararıyla çelişmesin diye
# "DOA yoksa" diye verilir. Sınıf, kararın çoğunluk sınıfından gelir (anlık tahmin titremesin).
YONLENDIRME = {
    "pet": "DOA yoksa: sarı kutu (plastik)",
    "cam": "DOA yoksa: yeşil kutu (cam)",
    "metal": "DOA yoksa: açık gri kutu (metal)",
    "kagit-karton": "Kâğıt / karton geri dönüşümü",
}
# "Emin değilim" sınıf içi nesnelerde de çıkar (ör. zor açıdan cam); nesneyi pil sanmayan metin.
EMIN_DEGIL_UYARISI = "DOA'ya atmayın, ikincil kontrole bırakın. Pil ya da elektronikse özel toplama noktasına."
BUYUK_DEGISIM_UYARISI = ("Kadrajda kişi ya da ışık değişimi olabilir: nesneyi tek başına bırakın, "
                         "sahne boşken R ile referans alın.")


def alt_bilgi(kesin: str | None, kesin_sinif: str | None) -> str | None:
    if kesin is None:
        return None
    if kesin == karar.KARAR_EMIN_DEGIL:
        return EMIN_DEGIL_UYARISI
    return YONLENDIRME.get(kesin_sinif)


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

    def degisim_maskesi(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        fark = np.abs(a - b)
        if fark.ndim == 3:  # renkli kare: herhangi bir kanalı değişen piksel değişmiş sayılır
            fark = fark.max(axis=-1)
        return fark > self.piksel_esigi

    def degisen_oran(self, a: np.ndarray, b: np.ndarray) -> float:
        return float(np.mean(self.degisim_maskesi(a, b)))

    @staticmethod
    def _asindir(maske: np.ndarray) -> np.ndarray:
        """3x3 artı biçimli aşındırma: dört komşusundan biri değişmemiş piksel silinir. Tek tük
        gürültü pikselleri gider, nesne her yandan 1 piksel incelir (numpy, kartın eski sürümünde de)."""
        sonuc = np.zeros_like(maske)
        sonuc[1:-1, 1:-1] = (maske[1:-1, 1:-1] & maske[:-2, 1:-1] & maske[2:, 1:-1]
                             & maske[1:-1, :-2] & maske[1:-1, 2:])
        return sonuc

    @staticmethod
    def _geri_cat(cekirdek: np.ndarray, maske: np.ndarray, en_cok: int = 64) -> np.ndarray:
        """Morfolojik geri çatma: çekirdeğe 8-komşulukla bağlı ham maske pikselleri geri gelir.
        Kalın parçası aşındırmadan sağ çıkan nesnenin ince kısımları (saydam şişenin 1 piksellik
        kenarları, pipet) kutuda kalır; nesneye değmeyen gürültü pikselleri dışarıda kalır.
        Her yineleme 1 piksel ilerler; `en_cok` yineleme sınırı kareyi dolaşan ince kablonun kareyi
        bekletmesini önler (çekirdekten 64 pikselden uzak ince kuyruk kutu dışında kalabilir)."""
        sonuc = cekirdek
        for _ in range(en_cok):
            genis = sonuc.copy()
            genis[1:] |= sonuc[:-1]
            genis[:-1] |= sonuc[1:]
            yatay = genis.copy()
            genis[:, 1:] |= yatay[:, :-1]
            genis[:, :-1] |= yatay[:, 1:]
            genis &= maske
            if np.array_equal(genis, sonuc):
                break
            sonuc = genis
        return sonuc

    @staticmethod
    def _kirpik_aralik(koord: np.ndarray, kirpma_yuzdesi: float) -> tuple[int, int]:
        """Koordinatların en dıştaki `kirpma_yuzdesi`'lik dilimleri atılmış [alt, ust] aralığı."""
        # np.percentile(method=...) numpy>=1.22 ister; kartın numpy'si eski olabilir.
        sirali = np.sort(koord)
        son = len(sirali) - 1
        return (int(sirali[math.floor(son * kirpma_yuzdesi / 100)]),
                int(sirali[math.ceil(son * (100 - kirpma_yuzdesi) / 100)]))

    def nesne_kutusu(self, pay: float = 0.1, kirpma_yuzdesi: float = 0.5):
        """Son karede referansa göre değişen piksellerin kutusu: (x0, y0, x1, y1), 0-1 aralığında.

        Her eksende değişen piksellerin en dıştaki `kirpma_yuzdesi`'lik dilimi atılır (tek tük
        parlayan gürültü pikseli kutuyu büyütmesin), sonra her yana kutu boyunun `pay` katı eklenir.
        Kutu boşsa ya da referans yoksa None döner.
        """
        sonuc = self.kutu_ve_alan(pay, kirpma_yuzdesi)
        return None if sonuc is None else sonuc[0]

    def kutu_ve_alan(self, pay: float = 0.1, kirpma_yuzdesi: float = 0.5):
        """(nesne_kutusu, paysız kutunun karedeki alan oranı) ya da None. Alan, kutu alanı sınırı içindir:
        pay her eksende kutuyu %20 büyütür (alanı x1,44), sınır payla ölçülürse büyük nesne engellenir."""
        if self.referans is None or self.onceki is None:
            return None
        maske = self.degisim_maskesi(self.onceki, self.referans)
        if maske.mean() <= self.nesne_orani:
            return None
        # Kutu, aşındırmadan sağ çıkan çekirdekten geri çatılan maskeden çıkarılır: karanlıkta kamera
        # kazancının tek tük gürültü pikselleri kutuyu tüm kareye yaymaz. Aşındırma her şeyi silerse
        # (yalnız gürültü ya da çok ince nesne) ham maske kullanılır. Nesne var/yok kararı ham maskeden.
        cekirdek = self._asindir(maske)
        if cekirdek.any():
            # Tohum yalnız ana nesneden: çekirdeğin kırpılmış kutusu dışındaki çekirdekler (nesneye
            # değmeyen damla, kırıntı) geri çatılmaz, böylece %0,5 kırpmayla düşmeye devam eder.
            cy, cx = np.nonzero(cekirdek)
            (x_alt, x_ust), (y_alt, y_ust) = (self._kirpik_aralik(cx, kirpma_yuzdesi),
                                              self._kirpik_aralik(cy, kirpma_yuzdesi))
            tohum = np.zeros_like(cekirdek)
            tohum[y_alt:y_ust + 1, x_alt:x_ust + 1] = cekirdek[y_alt:y_ust + 1, x_alt:x_ust + 1]
            maske = self._geri_cat(tohum, maske)
        ys, xs = np.nonzero(maske)
        h, w = maske.shape
        sonuc, alan = [], 1.0
        for koord, boy in ((xs, w), (ys, h)):
            alt, ust = self._kirpik_aralik(koord, kirpma_yuzdesi)
            ust += 1
            alan *= (ust - alt) / boy
            ek = (ust - alt) * pay
            sonuc.append((max(0.0, (alt - ek) / boy), min(1.0, (ust + ek) / boy)))
        (x0, x1), (y0, y1) = sonuc
        return (x0, y0, x1, y1), alan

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


def _aralik(alt: float, ust: float, boy: int, en_kucuk: int) -> tuple[int, int]:
    a, b = max(0, math.floor(alt * boy)), min(boy, math.ceil(ust * boy))
    m = min(en_kucuk, boy)
    if b - a < m:  # çok küçük kutu: merkezi koruyarak büyüt, çerçeve içinde tut
        a = min(max(0, round((a + b - m) / 2)), boy - m)
        b = a + m
    return a, b


def kutu_pikselleri(kutu, h: int, w: int, en_kucuk: int = 32) -> tuple[int, int, int, int]:
    """Normalize (x0, y0, x1, y1) kutusunu h x w karede piksel aralığına çevirir (x1, y1 hariç)."""
    x0, x1 = _aralik(kutu[0], kutu[2], w, en_kucuk)
    y0, y1 = _aralik(kutu[1], kutu[3], h, en_kucuk)
    return x0, y0, x1, y1


def kirp(kare: np.ndarray, kutu, en_kucuk: int = 32) -> np.ndarray:
    """Tam çözünürlüklü kareden normalize (x0, y0, x1, y1) kutusunu keser; kutu None ise kareyi döndürür."""
    if kutu is None:
        return kare
    x0, y0, x1, y1 = kutu_pikselleri(kutu, kare.shape[0], kare.shape[1], en_kucuk)
    return kare[y0:y1, x0:x1]


def dosya_fps(deger, varsayilan: float = 30.0) -> float:
    """Video dosyasının bildirdiği FPS; bildirmezse ya da anlamsızsa (0, NaN, >240) varsayılan."""
    try:
        fps = float(deger)
    except (TypeError, ValueError):
        return varsayilan
    return fps if math.isfinite(fps) and 1.0 <= fps <= 240.0 else varsayilan


class OynatmaSaati:
    """Video dosyasını duvar saatine göre, kendi FPS'inde oynatır (kamera gibi davranır).

    Her kareden sonra `sonraki(simdi)` çağrılır ve (bekleme_sn, atlanacak_kare) döner:
    erken kalınca sonraki karenin hedef zamanına kadar beklenir; işleme yavaş kalıp geride
    kalınca zamanı geçmiş kareler atlanır. Hedef zaman başlangıçtan hesaplandığı için sabit
    1/fps uykusunun aksine işleme süresi birikmez.
    """

    def __init__(self, fps: float, baslangic: float):
        self.fps = fps
        self.sifirla(baslangic)

    def sifirla(self, simdi: float) -> None:
        self.t0 = simdi
        self.sira = 0  # son okunan karenin sırası (0: ilk kare, t0'da)

    def sonraki(self, simdi: float) -> tuple[float, int]:
        hedef = self.sira + 1
        gecikme = simdi - (self.t0 + hedef / self.fps)
        if gecikme < 0:
            self.sira = hedef
            return -gecikme, 0
        atla = int(gecikme * self.fps)  # zamanı tümüyle geçmiş kare sayısı
        self.sira = hedef + atla
        return 0.0, atla


class OkumaDenetimi:
    """Canlı kameradan okuma başarısız olunca ne yapılacağı (anlık USB/V4L2 aksamaları için).

    Art arda `sinir` başarısız okumaya kadar ya da son başarılı okumadan beri `sure_siniri` saniye
    geçene kadar "bekle" (kısa bekleyip yeniden dene); ikisinden biri aşılınca bir kez "yeniden_ac"
    (kamerayı bırakıp yeniden aç); yeniden açılan kamera da aynı süre/sayı içinde kare vermezse
    "vazgec". Süre sınırı, takılan V4L2 aygıtında her read() ~10 sn beklediği için gerekir (yalnızca
    sayaçla yeniden açma ~5 dk sürerdi). Başarılı bir okuma sayacı, saati ve yeniden açma hakkını sıfırlar.
    """

    def __init__(self, sinir: int = 30, sure_siniri: float = 3.0, saat: Callable[[], float] = time.monotonic):
        self.sinir, self.sure_siniri, self.saat = sinir, sure_siniri, saat
        self.basarili()

    def basarili(self) -> None:
        self.ardisik = 0
        self.yeniden_acildi = False
        self.baslangic = self.saat()

    def basarisiz(self) -> str:
        self.ardisik += 1
        if self.ardisik < self.sinir and self.saat() - self.baslangic < self.sure_siniri:
            return "bekle"
        if not self.yeniden_acildi:
            # yeniden açılan kameraya da aynı süre ve sayı tanınır
            self.yeniden_acildi, self.ardisik, self.baslangic = True, 0, self.saat()
            return "yeniden_ac"
        return "vazgec"


class KareHizi:
    """Ekrandaki kare hızı: son `pencere` işlenen karenin zaman damgalarından (kayan pencere).

    Anlık aralıkların üstel ortalaması, geride kalan video oynatma iki kareyi art arda işleyince
    (yetişme) ya da ilk aralık döngü öncesinden ölçülünce yüzlerce FPS gösteriyordu. `en_az`
    kareden azken değer yoktur (sayfa "-" gösterir).
    """

    def __init__(self, pencere: int = 30, en_az: int = 5):
        self.en_az = max(2, en_az)
        self.zamanlar: deque[float] = deque(maxlen=max(self.en_az, pencere))

    def ekle(self, zaman: float) -> float | None:
        self.zamanlar.append(zaman)
        if len(self.zamanlar) < self.en_az:
            return None
        gecen = self.zamanlar[-1] - self.zamanlar[0]
        return (len(self.zamanlar) - 1) / gecen if gecen > 0 else None

    def sifirla(self) -> None:
        self.zamanlar.clear()


class CikarimIstatistigi:
    """Çıkarım sürelerinin son `pencere` ölçümdeki ortalaması ve p95'i; toplam çıkarım sayısı.

    Ekranda kutu boşken de son ortalama görünür (anlık süre yalnızca nesne sabitken ölçülür).
    """

    def __init__(self, pencere: int = 100):
        self.sureler: deque[float] = deque(maxlen=pencere)
        self.sayi = 0

    def ekle(self, ms: float) -> None:
        self.sureler.append(float(ms))
        self.sayi += 1

    def ortalama(self) -> float | None:
        return sum(self.sureler) / len(self.sureler) if self.sureler else None

    def son(self, n: int) -> list[float]:
        """Son `n` çıkarımın süresi (eskiden yeniye); sayfadaki çizgi bunu çizer."""
        return list(self.sureler)[-n:]

    def p95(self) -> float | None:
        if not self.sureler:
            return None
        sirali = sorted(self.sureler)  # np.percentile(method=) numpy>=1.22 ister
        return sirali[math.ceil(0.95 * len(sirali)) - 1]


class Oylama:
    """Son `pencere` kararın çoğunluğu; çoğunluk (pencere // 2 + 1 oy) yoksa None."""

    def __init__(self, pencere: int):
        self.oylar: deque[str] = deque(maxlen=pencere)
        self.cogunluk = pencere // 2 + 1

    def ekle(self, oy: str) -> str | None:
        self.oylar.append(oy)
        kazanan, sayi = Counter(self.oylar).most_common(1)[0]
        return kazanan if sayi >= self.cogunluk else None

    def onde_giden(self) -> tuple[str | None, int]:
        """En çok oy alan karar ve oy sayısı (henüz oy yoksa (None, 0))."""
        if not self.oylar:
            return None, 0
        return Counter(self.oylar).most_common(1)[0]

    def sifirla(self) -> None:
        self.oylar.clear()


class CanliKarar:
    """Kapı + model + oylama. `isle` her kare için ekranda gösterilecek durumu döndürür."""

    def __init__(self, siniflar: list[str], ayar: dict, kapi: KareKapisi, oylama: Oylama,
                 kutu_alan_siniri: float = 0.85):
        self.siniflar = siniflar
        # Nesne kutusu (paysız) karenin bu oranından büyükse modele verilmez (1 = denetim kapalı).
        self.kutu_alan_siniri = kutu_alan_siniri
        self.T = float(ayar["T"])
        self.esik = ayar["esik"]
        self.kapi = kapi
        self.oylama = oylama
        self.kesin: str | None = None
        self.istatistik = CikarimIstatistigi()
        self.sinif_oylari: deque[tuple[str, str]] = deque(maxlen=oylama.oylar.maxlen)  # (anlık karar, sınıf)
        # Kutu boşken nesne gelince artar; sayfa "Son kararlar"da her nesneye tek kayıt açar.
        self.nesne_no = 0
        self._onceki_kapi = BOS

    def _oylamayi_sifirla(self) -> None:
        self.oylama.sifirla()
        self.sinif_oylari.clear()
        self.kesin = None

    def son_sureler(self, n: int = 30) -> list[float]:
        """Son `n` çıkarım süresi, 2 ondalık (JSON küçük kalsın)."""
        return [round(ms, 2) for ms in self.istatistik.son(n)]

    def isle(self, kare: np.ndarray, model_cagir: Callable[[tuple | None], np.ndarray]) -> dict:
        """`model_cagir(kutu)` yalnızca nesne sabitken çağrılır ve ham logitleri döndürür.

        `kutu`, nesnenin normalize kutusudur (`KareKapisi.nesne_kutusu`); model yalnızca bu
        bölgeyi görmelidir (`kirp`).
        """
        kapi_durumu = self.kapi.guncelle(kare)
        if kapi_durumu != BOS and self._onceki_kapi == BOS:
            self.nesne_no += 1
        self._onceki_kapi = kapi_durumu
        durum = {"durum": kapi_durumu, "karar": None, "anlik_sinif": None,
                 "anlik_karar": None, "enerji": None, "guven": None, "cikarim_yapildi": False,
                 "cikarim_ms": None, "kutu": None, "ort_cikarim_ms": self.istatistik.ortalama(), "p95_cikarim_ms": self.istatistik.p95(),
                 "cikarim_sayisi": self.istatistik.sayi, "kesin_sinif": None, "alt_bilgi": None,
                 # ilerleme (sayfa "bekleniyor" yerine ne beklendiğini gösterir)
                 "sabit_sayac": self.kapi.sabit_sayac, "sabit_gerekli": self.kapi.sabit_kare,
                 "oy_sayisi": 0, "oy_gerekli": self.oylama.cogunluk,
                 "nesne_no": self.nesne_no, "son_cikarim_ms": self.son_sureler()}
        if durum["durum"] != SABIT:
            self._oylamayi_sifirla()
            return durum

        kutu, alan = self.kapi.kutu_ve_alan() or (None, 0.0)
        durum["kutu"] = kutu
        if alan > self.kutu_alan_siniri:
            # Kareyi kaplayan değişim nesne değildir: ışık değişimi, gürültü, kameraya çok yakın kişi.
            # Model insanı reddedemiyor (sentetik denemede nesnesiz insan kırpımlarının çoğunda emin bir
            # "mavi kutuya" dedi); bu yüzden çağrılmaz.
            self._oylamayi_sifirla()
            durum.update(durum=BUYUK_DEGISIM, alt_bilgi=BUYUK_DEGISIM_UYARISI)
            return durum
        t0 = time.perf_counter()
        logit = np.asarray(model_cagir(kutu), dtype=np.float64).reshape(-1)
        durum["cikarim_ms"] = (time.perf_counter() - t0) * 1000.0
        self.istatistik.ekle(durum["cikarim_ms"])
        durum.update(ort_cikarim_ms=self.istatistik.ortalama(), p95_cikarim_ms=self.istatistik.p95(),
                     cikarim_sayisi=self.istatistik.sayi, son_cikarim_ms=self.son_sureler())
        if logit.size != len(self.siniflar):
            raise ValueError(f"model çıktısı {logit.size} değer veriyor, siniflar.txt'de "
                             f"{len(self.siniflar)} sınıf var")
        sinif = self.siniflar[int(np.argmax(logit))]
        e = float(karar.enerji(logit, self.T))
        anlik = karar.karar_ver(sinif, e, self.esik)
        self.kesin = self.oylama.ekle(anlik)
        self.sinif_oylari.append((anlik, sinif))
        kesin_sinif = None
        if self.kesin is not None and self.kesin != karar.KARAR_EMIN_DEGIL:
            kesin_sinif = Counter(s for k, s in self.sinif_oylari if k == self.kesin).most_common(1)[0][0]
        guven = float(np.max(karar.olasilik(logit, self.T)))  # sıcaklık ölçekli en yüksek olasılık
        durum.update(karar=self.kesin, anlik_sinif=sinif, anlik_karar=anlik, enerji=e, guven=guven,
                     cikarim_yapildi=True, kesin_sinif=kesin_sinif,
                     alt_bilgi=alt_bilgi(self.kesin, kesin_sinif), oy_sayisi=self.oylama.onde_giden()[1])
        return durum
