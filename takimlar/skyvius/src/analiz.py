"""Analiz katmanı: bir izin geçmişinden yaklaşma / çarpışma süresi ve bölge alarmı.

Yaklaşma neden 1/boyut ile hesaplanıyor?
  Görüntüdeki boyut ~ gerçek boyut / mesafe. Aynı drone için gerçek boyut sabit,
  dolayısıyla 1/boyut mesafeyle orantılıdır. Drone sabit hızla yaklaşıyorsa mesafe,
  dolayısıyla 1/boyut, zamanla düz bir çizgi gibi azalır. Son karelerdeki (zaman, 1/boyut)
  noktalarına doğru uydurulur; doğrunun sıfıra ulaştığı an çarpışma anıdır.
  Bu hesapta ne drone'un gerçek boyutu ne de mesafesi gerekir.

Neden genişlik ve yükseklik ayrı izleniyor?
  Yaklaşma kutunun iki kenarını aynı oranda büyütür. Drone dönünce ya da eğilince
  genellikle tek kenar değişir. İki kenarın oranları ayrışıyorsa bu bir manevradır;
  o zaman sahte yaklaşma alarmı üretmemek için küçük olan oran kullanılır.
"""
from dataclasses import dataclass

import numpy as np


@dataclass
class Yaklasma:
    oran: float  # 1/sn. Pozitif: yaklaşıyor. 1/oran = çarpışma süresi.
    ttc: float | None  # çarpışma süresi (sn); yalnızca yaklaşıyorsa
    durum: str  # "yaklasiyor" / "uzaklasiyor" / "sabit"
    tur: str = "hizli"  # hangi tahmin: "hizli" (alarm verir) ya da "yavas" (yalnızca eğilim gösterir)
    manevra: bool = False  # genişlik ve yükseklik farklı hızda değişiyor: dönüş / eğilme
    oran_gen: float = 0.0  # yalnızca genişlikten hesaplanan oran (bilgi için)
    oran_yuk: float = 0.0  # yalnızca yükseklikten hesaplanan oran (bilgi için)


def agirlikli_dogru(t, u, agirlik):
    """Ağırlıklı en küçük kareler: u ≈ egim * t + simdi doğrusunu bulur.

    Her nokta doğruyu kendine `agirlik` oranında çeker. Dönen değerler:
      egim       : doğrunun eğimi (birim/sn)
      simdi      : doğrunun t = 0'daki (son andaki) değeri
      egim_hata  : eğimin belirsizliği. Noktalar doğrudan ne kadar saparsa
                   (ölçüm titremesi) ve ne kadar kısa zamana yayılırsa o kadar büyük.
    """
    a = agirlik / agirlik.sum()  # ağırlıkları toplamı 1 olacak şekilde ölçekle
    t_ort, u_ort = (a * t).sum(), (a * u).sum()  # ağırlıklı ortalamalar
    dt, du = t - t_ort, u - u_ort
    stt = (a * dt * dt).sum()  # zamanın ağırlıklı yayılımı
    egim = (a * dt * du).sum() / stt
    simdi = u_ort - egim * t_ort  # doğru (t_ort, u_ort) noktasından geçer; t = 0'daki değeri
    artik = u - (egim * t + simdi)  # her noktanın doğrudan sapması
    n_etkin = 1.0 / (a * a).sum()  # ağırlıklar eşitse n'e eşit; az noktaya yığılırsa küçülür
    if n_etkin <= 2.5:
        return egim, simdi, float("inf")
    sigma2 = (a * artik * artik).sum() * n_etkin / (n_etkin - 2)  # bir ölçümün titreme varyansı
    egim_hata = np.sqrt(sigma2 * (a * a * dt * dt).sum()) / stt
    return egim, simdi, egim_hata


def _seriler(gecmis, pencere_sn):
    """Son `pencere_sn` saniyedeki noktalar: t (son an = 0, geçmiş negatif), genişlik, yükseklik."""
    t_son = gecmis[-1][0]
    secili = [p for p in gecmis if p[0] >= t_son - pencere_sn and p[1] > 0 and p[2] > 0]
    if not secili:
        return np.zeros(0), np.zeros(0), np.zeros(0)
    d = np.array(secili, dtype=np.float64)  # her satır: zaman, genişlik, yükseklik
    return d[:, 0] - t_son, d[:, 1], d[:, 2]


def _oran(t, olcu, agirlik):
    """Bir boyut ölçüsünden (piksel) yaklaşma oranı ve belirsizliği. 1/olcu ~ mesafe."""
    egim, simdi, egim_hata = agirlikli_dogru(t, 1.0 / olcu, agirlik)
    if simdi <= 0:
        return None, None
    return -egim / simdi, egim_hata / simdi


def _karar(t, gen, yuk, agirlik, tur, oran_esigi, guven, fark_min):
    """Genişlik ve yükseklikten ayrı ayrı oran hesaplar, manevrayı ayırır, durumu döndürür.

    Gerçek yaklaşma iki boyutu AYNI oranda büyütür; dönüş/eğilme çoğunlukla tek boyutu değiştirir.
      - İki oran birbirine yakınsa (fark, titremenin `guven` katından ve `fark_min`den küçük):
        normal durum. En az titreyen ölçü olan √(gen x yük) kullanılır.
      - Uzaksa: manevra. İki oran aynı yöndeyse sıfıra yakın olan, ters yöndeyse 0 kullanılır.
        Böylece dönüşle büyüyen kenar sahte "yaklaşıyor", küçülen kenar sahte "uzaklaşıyor"
        üretemez. Bedeli: manevra sırasında gerçek yaklaşma biraz geç ya da düşük görülür.
    oran_esigi: bir orandan ve belirsizliğinden "yaklaşıyor" demek için gereken eşiği hesaplar.
    """
    o_gen, h_gen = _oran(t, gen, agirlik)
    o_yuk, h_yuk = _oran(t, yuk, agirlik)
    o_boy, h_boy = _oran(t, np.sqrt(gen * yuk), agirlik)
    if o_gen is None or o_yuk is None or o_boy is None:
        return None
    fark_hata = np.hypot(h_gen, h_yuk)  # iki bağımsız belirsizliğin birleşimi
    manevra = abs(o_gen - o_yuk) > max(guven * fark_hata, fark_min)
    if not manevra:
        oran, hata = o_boy, h_boy
    elif o_gen * o_yuk > 0:  # manevra, ama iki kenar aynı yönde değişiyor: sıfıra yakın olanı al
        oran, hata = (o_gen, h_gen) if abs(o_gen) < abs(o_yuk) else (o_yuk, h_yuk)
    else:  # manevra ve kenarlar ters yönde: yaklaşma/uzaklaşma hakkında güvenilir bilgi yok
        oran, hata = 0.0, max(h_gen, h_yuk)
    esik = oran_esigi(hata)
    if oran > esik:
        durum, ttc = "yaklasiyor", 1.0 / oran
    elif oran < -esik:
        durum, ttc = "uzaklasiyor", None
    else:
        durum, ttc = "sabit", None
    return Yaklasma(oran, ttc, durum, tur, manevra, o_gen, o_yuk)


def hizli_yaklasma(gecmis, onem_sn=0.3, en_az_nokta=5, en_az_sure=0.5, oran_esik=0.15,
                   guven=3.0, fark_min=0.3):
    """Alarm için: yeni kareler baskın. Bir noktanın ağırlığı her `onem_sn` yaşta e (≈2,7) kat düşer.

    Ağırlıklar: yaş 0 -> 1, yaş onem_sn -> 0,37, 2 x onem_sn -> 0,14, 3 x onem_sn -> 0,05.
    3 x onem_sn'den eski noktalar hesaba katılmaz (etkileri zaten %5'in altında).
    en_az_sure: iz en az bu kadar süredir görülmeden karar verilmez. İzin ilk yarım
    saniyesinde birkaç titrek noktadan doğru uydurmak yanlış "yaklaşıyor" kararları üretiyordu.
    fark_min: genişlik ve yükseklik oranları bundan (1/sn) fazla ayrışırsa manevra sayılabilir.
    """
    if len(gecmis) < en_az_nokta:
        return None
    t, gen, yuk = _seriler(gecmis, 3 * onem_sn)
    if len(t) < en_az_nokta or t[-1] - t[0] < en_az_sure:
        return None
    agirlik = np.exp(t / onem_sn)  # t negatif: eski -> küçük ağırlık
    return _karar(t, gen, yuk, agirlik, "hizli", lambda hata: oran_esik, guven, fark_min)


def yavas_yaklasma(gecmis, pencere_sn=3.0, en_az_nokta=15, guven=3.0, oran_min=0.02, fark_min=0.1):
    """Yavaş eğilim için: son `pencere_sn` saniyenin bütün noktaları eşit ağırlıklı.

    Sabit eşik yerine titremeye göre karar: oran, kendi belirsizliğinin `guven` katından
    büyükse yaklaşıyor/uzaklaşıyor denir. Uzun pencerede belirsizlik küçüldüğü için
    çok yavaş yaklaşmalar da yakalanır. oran_min: 1/0,02 = 50 sn'den uzun süreler "sabit".
    """
    if len(gecmis) < en_az_nokta:
        return None
    t, gen, yuk = _seriler(gecmis, pencere_sn)
    if len(t) < en_az_nokta or t[-1] - t[0] < 0.5 * pencere_sn:
        return None  # pencerenin en az yarısı dolmadan karar verme
    return _karar(t, gen, yuk, np.ones_like(t), "yavas",
                  lambda hata: max(guven * hata, oran_min), guven, fark_min)


def yaklasma_hesapla(gecmis):
    """Önce hızlı tahmine bakılır; o bir şey görmüyorsa (sabit, manevrasız) yavaş eğilime bakılır."""
    hizli = hizli_yaklasma(gecmis)
    if hizli is not None and (hizli.durum != "sabit" or hizli.manevra):
        return hizli
    yavas = yavas_yaklasma(gecmis)
    if yavas is not None and yavas.durum != "sabit":
        return yavas
    return hizli if hizli is not None else yavas


def esige_kalan_sure(yaklasma, simdiki_kenar, esik_kenar):
    """Kutu kenarının (√(gen x yük), piksel) `esik_kenar`a ulaşmasına kalan süre (sn).

    Sabit yaklaşma hızında 1/boyut zamanla doğrusal azalır; çarpışma süresi τ ise
    boyutun esik_kenar'a ulaşması τ·(1 − simdiki/esik) sonra olur. Alan eşiği A için
    esik_kenar = √A verin. Drone'un gerçek boyutu gerekmez.
    Dönen: zaten eşikteyse/üstündeyse 0, yaklaşmıyorsa ya da karar yoksa None.
    """
    if esik_kenar <= 0:
        return None
    if simdiki_kenar >= esik_kenar:
        return 0.0
    if yaklasma is None or yaklasma.ttc is None:
        return None
    return yaklasma.ttc * (1.0 - simdiki_kenar / esik_kenar)


@dataclass
class Bolge:
    """Görüntü üzerinde yasak bölge; 0..1 arası oranlarla (çözünürlükten bağımsız)."""
    x1: float
    y1: float
    x2: float
    y2: float

    @classmethod
    def metinden(cls, metin):
        x1, y1, x2, y2 = (float(v) for v in metin.split(","))
        return cls(x1, y1, x2, y2)

    def piksel(self, genislik, yukseklik):
        return (int(self.x1 * genislik), int(self.y1 * yukseklik),
                int(self.x2 * genislik), int(self.y2 * yukseklik))

    def icinde(self, kutu, genislik, yukseklik):
        cx = (kutu[0] + kutu[2]) / 2 / genislik
        cy = (kutu[1] + kutu[3]) / 2 / yukseklik
        return self.x1 <= cx <= self.x2 and self.y1 <= cy <= self.y2


def alarm_nedenleri(iz, yaklasma, bolge, genislik, yukseklik, alarm_siniflari, ttc_esik):
    """Bir iz için alarm nedenleri listesi. Boş liste = alarm yok."""
    if not iz.onayli or iz.kayip > 0 or iz.sinif not in alarm_siniflari:
        return []
    nedenler = []
    if bolge is not None and bolge.icinde(iz.kutu, genislik, yukseklik):
        nedenler.append("BOLGE")
    # Yalnızca hızlı tahmin alarm verir: yavaş tahmin 3 sn geriye baktığı için drone durduktan
    # sonra da bir süre "yaklaşıyor" diyebilir; onunla alarm vermek yanlış alarm üretir.
    if (yaklasma is not None and yaklasma.tur == "hizli" and yaklasma.ttc is not None
            and yaklasma.ttc < ttc_esik):
        nedenler.append("YAKLASMA")
    return nedenler
