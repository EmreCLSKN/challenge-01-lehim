"""Takip ve analiz katmanı için sentetik testler (kamera ve model gerekmez).

Çalıştırma: python test_takip.py
Her test bilinen bir hareketi simüle eder ve sonucu beklenen değerle karşılaştırır.
"""
import sys

import numpy as np

from analiz import Bolge, alarm_nedenleri, esige_kalan_sure, hizli_yaklasma, yaklasma_hesapla
from takip import Takipci
from tespit import Tespit

# Windows konsolu Türkçe karakterleri bozmasın / çökmesin diye çıktıyı UTF-8 yap
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

FPS = 30.0
DRONE, BALON = 0, 1


def kutu(cx, cy, s):
    return np.array([cx - s / 2, cy - s / 2, cx + s / 2, cy + s / 2], dtype=np.float32)


def test_sabit_hizla_yaklasan_drone_ttc():
    # Drone 4 m'den 1 m/sn hızla yaklaşıyor. Boyut = 100 / mesafe (piksel).
    # t = 2 sn'de mesafe 2 m, gerçek çarpışma süresi 2,0 sn.
    takipci = Takipci()
    for k in range(int(2 * FPS) + 1):
        t = k / FPS
        izler = takipci.guncelle([Tespit(kutu(320, 240, 100 / (4 - t)), 0.9, DRONE)], t)
    yk = yaklasma_hesapla(izler[0].gecmis)
    print(f"  tahmini ttc = {yk.ttc:.2f} sn (gerçek 2,00)")
    assert yk.durum == "yaklasiyor" and abs(yk.ttc - 2.0) < 0.05


def test_gurultulu_yaklasma_ttc():
    # Aynı senaryo, kutu boyutuna ±%3 rastgele gürültü ekleniyor.
    rng = np.random.default_rng(0)
    takipci = Takipci()
    for k in range(int(2 * FPS) + 1):
        t = k / FPS
        s = 100 / (4 - t) * (1 + rng.uniform(-0.03, 0.03))
        izler = takipci.guncelle([Tespit(kutu(320, 240, s), 0.9, DRONE)], t)
    yk = yaklasma_hesapla(izler[0].gecmis)
    print(f"  gürültülü ttc = {yk.ttc:.2f} sn (gerçek 2,00)")
    assert yk.durum == "yaklasiyor" and abs(yk.ttc - 2.0) < 0.5


def test_buyuk_ve_kucuk_drone_ayni_ttc():
    # 4 kat büyük drone 4 kat uzakta: ekranda aynı boyut, aynı yaklaşma oranı -> aynı ttc.
    sonuclar = []
    for gercek, mesafe0, hiz in ((25, 4, 1), (100, 16, 4)):
        takipci = Takipci()
        for k in range(int(2 * FPS) + 1):
            t = k / FPS
            izler = takipci.guncelle([Tespit(kutu(320, 240, gercek / (mesafe0 - hiz * t)), 0.9, DRONE)], t)
        sonuclar.append(yaklasma_hesapla(izler[0].gecmis).ttc)
    print(f"  küçük drone ttc = {sonuclar[0]:.2f}, büyük drone ttc = {sonuclar[1]:.2f}")
    assert abs(sonuclar[0] - sonuclar[1]) < 0.05


def test_uzaklasan_ve_sabit():
    for hiz, beklenen in ((-0.5, "uzaklasiyor"), (0.0, "sabit")):
        takipci = Takipci()
        for k in range(int(FPS) + 1):
            t = k / FPS
            izler = takipci.guncelle([Tespit(kutu(320, 240, 100 / (2 - hiz * t)), 0.9, DRONE)], t)
        assert yaklasma_hesapla(izler[0].gecmis).durum == beklenen


def test_yavas_yaklasma_yakalanir_ama_alarm_vermez():
    # 2 m'den 0,15 m/sn ile yavaşça yaklaşıyor, kutuda ±%3 titreme. 3,5 sn sonra mesafe 1,475 m,
    # gerçek çarpışma süresi 9,8 sn: hızlı tahmin bunu "sabit" sayar, yavaş tahmin yakalamalı.
    rng = np.random.default_rng(2)
    takipci = Takipci()
    for k in range(int(3.5 * FPS) + 1):
        t = k / FPS
        s = 60 / (2 - 0.15 * t) * (1 + rng.uniform(-0.03, 0.03))
        izler = takipci.guncelle([Tespit(kutu(320, 240, s), 0.9, DRONE)], t)
    gercek = (2 - 0.15 * 3.5) / 0.15
    yk = yaklasma_hesapla(izler[0].gecmis)
    print(f"  hızlı tahmin: {hizli_yaklasma(izler[0].gecmis).durum} | yavaş tahmin: {yk.durum} "
          f"~{yk.ttc:.1f} sn (gerçek {gercek:.1f})")
    assert hizli_yaklasma(izler[0].gecmis).durum == "sabit"
    assert yk.tur == "yavas" and yk.durum == "yaklasiyor" and abs(yk.ttc - gercek) < 2.0
    # Alarm eşiği 20 sn olsa bile yavaş tahmin alarm üretmez
    assert alarm_nedenleri(izler[0], yk, None, 640, 480, {DRONE}, 20.0) == []


def test_duran_drone_titremede_yaklasiyor_denmez():
    # Drone hiç kıpırdamıyor ama kutusu ±%5 titriyor (gerçek modelden daha kötü). 6 sn boyunca
    # hiçbir karede "yaklaşıyor" ya da "uzaklaşıyor" denmemeli.
    rng = np.random.default_rng(3)
    takipci = Takipci()
    yanlis = 0
    for k in range(int(6 * FPS)):
        izler = takipci.guncelle([Tespit(kutu(320, 240, 40 * (1 + rng.uniform(-0.05, 0.05))), 0.9, DRONE)], k / FPS)
        yk = yaklasma_hesapla(izler[0].gecmis)
        yanlis += yk is not None and yk.durum != "sabit"
    print(f"  {int(6 * FPS)} karede yanlış yaklaşma/uzaklaşma: {yanlis}")
    assert yanlis == 0


def test_ani_yaklasmada_alarm_gecikmesi():
    # Drone 3 m'de 3 sn bekliyor, sonra 1,5 m/sn ile yaklaşmaya başlıyor (gerçek süre hemen 2 sn).
    # Alarm, hareket başladıktan en geç 0,6 sn sonra gelmeli.
    rng = np.random.default_rng(4)
    takipci = Takipci()
    gecikme = None
    for k in range(int(5 * FPS)):
        t = k / FPS
        mesafe = 3.0 if t < 3 else 3.0 - 1.5 * (t - 3)
        izler = takipci.guncelle([Tespit(kutu(320, 240, 60 / mesafe * (1 + rng.uniform(-0.03, 0.03))), 0.9, DRONE)], t)
        n = alarm_nedenleri(izler[0], yaklasma_hesapla(izler[0].gecmis), None, 640, 480, {DRONE}, 2.0)
        if t < 3:
            assert n == []  # beklerken alarm yok
        elif n and gecikme is None:
            gecikme = t - 3
    print(f"  alarm, hareket başladıktan {gecikme * 1000:.0f} ms sonra geldi")
    assert gecikme is not None and gecikme <= 0.6


def donen_drone(mesafe_f, gen_carpan, sure, tohum, gurultu=0.03):
    """Genişliği dönüşle değişen, yüksekliği değişmeyen drone. Her karede (zaman, kutu) üretir.
    Önden bakınca genişlik taban, 45 derece dönünce (köşegenden) 1,4 x taban."""
    rng = np.random.default_rng(tohum)
    for k in range(int(sure * FPS)):
        t = k / FPS
        taban = 60 / mesafe_f(t)
        g = taban * gen_carpan(t) * (1 + rng.uniform(-gurultu, gurultu))
        y = taban * 0.5 * (1 + rng.uniform(-gurultu, gurultu))
        yield t, np.array([320 - g / 2, 240 - y / 2, 320 + g / 2, 240 + y / 2], dtype=np.float32)


def salinan_donus(periyot):
    return lambda t: 1 + 0.2 * (1 - np.cos(2 * np.pi * t / periyot))  # genişlik 1,0 <-> 1,4


def eski_yontem(gecmis):
    """Karşılaştırma için eski yöntem: yalnızca √(gen x yük); genişlik = yükseklik verilerek taklit edilir."""
    return yaklasma_hesapla([(t, np.sqrt(g * y), np.sqrt(g * y)) for t, g, y in gecmis])


def test_yerinde_donen_drone_yaklasiyor_sanilmaz():
    # Drone 1 m'de duruyor, 2 sn'de bir dönerek genişliği %0-40 arasında gidip geliyor.
    eski = yeni = manevra = kare = 0
    for tohum in range(5):
        takipci = Takipci()
        for t, k in donen_drone(lambda t: 1.0, salinan_donus(2.0), 4.0, tohum):
            iz = takipci.guncelle([Tespit(k, 0.9, DRONE)], t)[0]
            yk = yaklasma_hesapla(iz.gecmis)
            eski_yk = eski_yontem(iz.gecmis)
            kare += 1
            eski += eski_yk is not None and eski_yk.durum != "sabit"
            yeni += yk is not None and yk.durum != "sabit"
            manevra += yk is not None and yk.manevra
    print(f"  {kare} karede sahte yaklaşıyor/uzaklaşıyor: eski {eski}, yeni {yeni} | manevra denen kare {manevra}")
    assert yeni < 0.05 * kare and eski > 0.4 * kare and manevra > 0.3 * kare


def test_titreyen_kutu_manevra_sanilmaz():
    # Dönmeyen drone; genişlik ve yükseklik birbirinden bağımsız ±%6 titriyor. Manevra denmemeli.
    for mesafe_f, sure in ((lambda t: 1.0, 4.0), (lambda t: 4.0 - t, 3.4)):
        manevra = 0
        for tohum in range(5):
            takipci = Takipci()
            for t, k in donen_drone(mesafe_f, lambda t: 1.0, sure, tohum, gurultu=0.06):
                iz = takipci.guncelle([Tespit(k, 0.9, DRONE)], t)[0]
                yk = yaklasma_hesapla(iz.gecmis)
                manevra += yk is not None and yk.manevra
        assert manevra == 0


def test_donerken_yaklasan_drone_erken_alarm_vermez():
    # 4 m'den 1 m/sn yaklaşıyor ve 1 sn'de bir dönüyor. Gerçek süre t = 2,0'da 2 sn'nin altına iner.
    # Eski yöntem dönüşü yaklaşma sanıp çok erken alarm veriyordu; yeni yöntem daha geç
    # ama çarpışmadan (t = 4) önce mutlaka alarm vermeli.
    ilk_eski, ilk_yeni = [], []
    for tohum in range(5):
        takipci = Takipci()
        e = y = None
        for t, k in donen_drone(lambda t: 4.0 - t, salinan_donus(1.0), 3.4, tohum):
            iz = takipci.guncelle([Tespit(k, 0.9, DRONE)], t)[0]
            if y is None and alarm_nedenleri(iz, yaklasma_hesapla(iz.gecmis), None, 640, 480, {DRONE}, 2.0):
                y = t
            if e is None and alarm_nedenleri(iz, eski_yontem(iz.gecmis), None, 640, 480, {DRONE}, 2.0):
                e = t
        ilk_eski.append(e)
        ilk_yeni.append(y)
    print(f"  ilk alarm anı (gerçek 2,0): eski {np.median(ilk_eski):.2f} sn, yeni {np.median(ilk_yeni):.2f} sn")
    assert all(y is not None and y < 3.4 for y in ilk_yeni)
    assert np.median(ilk_yeni) > np.median(ilk_eski) + 0.5


def test_titreyen_tespit_onaylanmaz():
    # 10 karenin yalnızca 3'ünde görülen nesne ve her karede rastgele yerde çıkan
    # yanlış tespitler onaylanmamalı (kimlik almamalı).
    rng = np.random.default_rng(1)
    takipci = Takipci()
    for k in range(60):
        t = k / FPS
        tespitler = [Tespit(kutu(*rng.uniform(50, 600, 2), 20), 0.4, DRONE)]  # rastgele gürültü
        if k % 10 in (0, 3, 7):
            tespitler.append(Tespit(kutu(320, 240, 40), 0.5, DRONE))  # titreyen nesne
        izler = takipci.guncelle(tespitler, t)
    assert not any(iz.onayli for iz in izler)
    assert takipci._sonraki_kimlik == 1  # hiç kimlik dağıtılmadı


def test_surekli_tespit_onaylanir():
    takipci = Takipci()
    onay_karesi = None
    for k in range(20):
        izler = takipci.guncelle([Tespit(kutu(320, 240, 40), 0.8, DRONE)], k / FPS)
        if onay_karesi is None and izler[0].onayli:
            onay_karesi = k
    print(f"  onay karesi = {onay_karesi} (6. görülme)")
    assert onay_karesi == 5


def test_iki_drone_kimlik_kararli():
    takipci = Takipci()
    for k in range(90):
        t = k / FPS
        izler = takipci.guncelle([
            Tespit(kutu(100 + 3 * k, 200, 30), 0.8, DRONE),
            Tespit(kutu(500 - 3 * k, 300, 30), 0.8, DRONE),
        ], t)
    assert sorted(iz.kimlik for iz in izler) == [1, 2]
    assert takipci._sonraki_kimlik == 3  # yalnızca 2 kimlik dağıtıldı


def test_hizli_hareket_kopmaz():
    # 20 piksellik drone karede 25 piksel kayıyor: ardışık kutular hiç örtüşmüyor.
    takipci = Takipci()
    for k in range(40):
        izler = takipci.guncelle([Tespit(kutu(50 + 25 * k, 240, 20), 0.8, DRONE)], k / FPS)
    assert len(izler) == 1 and izler[0].kimlik == 1


def test_kisa_kayip_kimligi_korur():
    # Drone 8 kare görülmüyor (ör. bir şeyin arkasına girdi), sonra aynı yoldan devam ediyor.
    takipci = Takipci()
    for k in range(60):
        tespitler = [] if 25 <= k < 33 else [Tespit(kutu(100 + 4 * k, 240, 30), 0.8, DRONE)]
        izler = takipci.guncelle(tespitler, k / FPS)
    assert len(izler) == 1 and izler[0].kimlik == 1


def test_bolge_alarmi_yalnizca_drone():
    bolge = Bolge(0.5, 0.0, 1.0, 1.0)
    takipci = Takipci()
    for k in range(10):
        izler = takipci.guncelle([
            Tespit(kutu(500, 240, 40), 0.8, DRONE),  # bölgede
            Tespit(kutu(550, 100, 40), 0.8, BALON),  # bölgede ama balon
            Tespit(kutu(100, 240, 40), 0.8, DRONE),  # bölge dışında
        ], k / FPS)
    sonuc =[(iz.sinif, iz.kutu[0] < 320, alarm_nedenleri(iz, None, bolge, 640, 480, {DRONE}, 2.0))
             for iz in izler]
    for sinif, solda, n in sonuc:
        if sinif == BALON or solda:
            assert n == []
        else:
            assert n == ["BOLGE"]


def test_esige_kalan_sure():
    # Drone 4 m'den 1 m/sn hızla yaklaşıyor, boyut = 100 / mesafe. t = 2 sn'de boyut 50 px.
    # Kenar eşiği 80 px: mesafe 1,25 m'de ulaşılır, yani t = 2,75 sn -> kalan 0,75 sn.
    # Alan eşiği 6400 px² aynı noktadır (√6400 = 80).
    takipci = Takipci()
    for k in range(int(2 * FPS) + 1):
        t = k / FPS
        izler = takipci.guncelle([Tespit(kutu(320, 240, 100 / (4 - t)), 0.9, DRONE)], t)
    yk = yaklasma_hesapla(izler[0].gecmis)
    kalan = esige_kalan_sure(yk, 50.0, 80.0)
    print(f"  eşiğe kalan = {kalan:.3f} sn (gerçek 0,750)")
    assert abs(kalan - 0.75) < 0.03
    assert esige_kalan_sure(yk, 90.0, 80.0) == 0.0  # zaten eşiğin üstünde
    assert esige_kalan_sure(None, 50.0, 80.0) is None  # karar yok


if __name__ == "__main__":
    testler = [(ad, f) for ad, f in globals().items() if ad.startswith("test_")]
    for ad, f in testler:
        print(ad)
        f()
        print("  geçti")
    print(f"\n{len(testler)} test geçti.")
