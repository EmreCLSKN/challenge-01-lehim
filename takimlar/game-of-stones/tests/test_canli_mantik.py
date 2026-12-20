"""src/canli_mantik.py testleri: nesne/sabitlik kapısı, kare oylaması ve karar akışı.

Çalıştırma (takım klasöründen): python3 -m unittest discover -s tests
Yalnızca numpy gerekir; kamera, OpenCV ve onnxruntime gerekmez. Model yerine sahte
logit döndüren bir fonksiyon verilir.
"""
from __future__ import annotations

import sys
import time
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import karar  # noqa: E402
from canli_mantik import (BUYUK_DEGISIM, CanliKarar, CikarimIstatistigi, KareHizi, KareKapisi,  # noqa: E402
                          OkumaDenetimi, OynatmaSaati, Oylama, dosya_fps, kirp)

SINIFLAR = ["pet", "cam", "metal", "kagit-karton"]
BOS = np.full((120, 160), 40.0, dtype=np.float32)  # boş ışık kutusu: koyu, düz zemin


def nesneli(parlaklik: float = 200.0) -> np.ndarray:
    """Kutunun ortasında açık renkli bir nesne olan gri kare."""
    kare = BOS.copy()
    kare[30:90, 50:110] = parlaklik
    return kare


def logit(sinif: str, guven: float = 8.0) -> np.ndarray:
    x = np.zeros(len(SINIFLAR))
    x[SINIFLAR.index(sinif)] = guven
    return x


class SayanModel:
    """Sırayla verilen logitleri döndüren ve kaç kez çağrıldığını sayan sahte model."""

    def __init__(self, *cikislar: np.ndarray):
        self.cikislar = list(cikislar)
        self.cagri = 0
        self.kutular = []

    def __call__(self, kutu=None) -> np.ndarray:
        self.kutular.append(kutu)
        cikis = self.cikislar[min(self.cagri, len(self.cikislar) - 1)]
        self.cagri += 1
        return cikis


def yeni_karar(esik=None, sabit_kare=3, pencere=5, T=1.0, **ek) -> CanliKarar:
    kapi = KareKapisi(sabit_kare=sabit_kare)
    kapi.referans_al(BOS)
    return CanliKarar(SINIFLAR, {"T": T, "esik": esik}, kapi, Oylama(pencere), **ek)


class NesneKutusuTesti(unittest.TestCase):
    # nesneli(): 120x160 karede satır 30-89, sütun 50-109 (60x60 piksel).
    def kapi(self) -> KareKapisi:
        k = KareKapisi(sabit_kare=3)
        k.referans_al(BOS)
        return k

    def test_kutu_nesneyi_payla_kapsar(self):
        k = self.kapi()
        k.guncelle(nesneli())
        x0, y0, x1, y1 = k.nesne_kutusu(pay=0.1)
        # Nesne tamamen içeride; her yana nesne boyunun ~%10'u (6 piksel) kadar pay.
        self.assertAlmostEqual(x0, 44 / 160, delta=1.5 / 160)
        self.assertAlmostEqual(y0, 24 / 120, delta=1.5 / 120)
        self.assertAlmostEqual(x1, 116 / 160, delta=1.5 / 160)
        self.assertAlmostEqual(y1, 96 / 120, delta=1.5 / 120)

    def test_bos_kutuda_kutu_yok(self):
        k = self.kapi()
        k.guncelle(BOS)
        self.assertIsNone(k.nesne_kutusu())

    def test_referans_yokken_kutu_yok(self):
        self.assertIsNone(KareKapisi().nesne_kutusu())

    def test_daginik_gurultu_pikselleri_kutuyu_buyutmez(self):
        k = self.kapi()
        kare = nesneli()
        for y, x in ((0, 0), (0, 159), (119, 0), (119, 159), (5, 80), (115, 80)):
            kare[y, x] = 255  # köşelerde tek tük parlayan piksel
        k.guncelle(kare)
        x0, y0, x1, y1 = k.nesne_kutusu(pay=0.1)
        self.assertGreater(x0, 30 / 160)
        self.assertGreater(y0, 15 / 120)
        self.assertLess(x1, 130 / 160)
        self.assertLess(y1, 105 / 120)

    def test_kutu_cerceve_disina_tasmaz(self):
        k = self.kapi()
        kare = BOS.copy()
        kare[0:50, 0:70] = 200  # sol üst köşeye dayalı nesne
        k.guncelle(kare)
        kutu = k.nesne_kutusu(pay=0.3)
        self.assertEqual(kutu[:2], (0.0, 0.0))
        self.assertTrue(all(0.0 <= v <= 1.0 for v in kutu))


class KirpTesti(unittest.TestCase):
    def setUp(self):
        self.kare = np.arange(480 * 640 * 3, dtype=np.uint32).reshape(480, 640, 3)

    def test_normalize_kutuyu_piksele_cevirir(self):
        parca = kirp(self.kare, (0.25, 0.25, 0.5, 0.75))
        self.assertEqual(parca.shape, (240, 160, 3))
        np.testing.assert_array_equal(parca, self.kare[120:360, 160:320])

    def test_kutu_yoksa_tum_kare(self):
        self.assertIs(kirp(self.kare, None), self.kare)

    def test_cok_kucuk_kutu_en_kucuk_boyuta_buyur(self):
        parca = kirp(self.kare, (0.5, 0.5, 0.501, 0.501), en_kucuk=32)
        self.assertEqual(parca.shape[:2], (32, 32))

    def test_kenardaki_kucuk_kutu_kare_icinde_kalir(self):
        parca = kirp(self.kare, (0.999, 0.999, 1.0, 1.0), en_kucuk=32)
        self.assertEqual(parca.shape[:2], (32, 32))
        np.testing.assert_array_equal(parca, self.kare[448:480, 608:640])


class KareKapisiTesti(unittest.TestCase):
    def test_kucuk_nesne_de_algilanir(self):
        # Karenin ~%5'ini kaplayan nesne: ortalama fark küçük kalır ama değişen piksel oranı yeter.
        kapi = KareKapisi(sabit_kare=3)
        kapi.referans_al(BOS)
        kare = BOS.copy()
        kare[45:75, 65:95] = 120
        self.assertNotEqual(kapi.guncelle(kare), "bos")

    def test_ayni_parlaklikta_renkli_nesne_algilanir(self):
        # Renkli kare (H x W x 3): yalnızca bir kanalı değişen piksel de "değişmiş" sayılır.
        # Karenin %5'i kadar nesne, yalnız mavi kanalı farklı (gri düzeyde fark küçük).
        zemin = np.empty((120, 160, 3), dtype=np.float32)
        zemin[:] = (124, 116, 104)
        kare = zemin.copy()
        kare[40:64, 60:100, 2] = 200
        kapi = KareKapisi(sabit_kare=3)
        kapi.referans_al(zemin)
        self.assertEqual(kapi.guncelle(zemin), "bos")
        self.assertNotEqual(kapi.guncelle(kare), "bos")

    def test_kamera_gurultusu_nesne_ya_da_hareket_sayilmaz(self):
        kapi = KareKapisi(sabit_kare=2)
        kapi.referans_al(BOS)
        rng = np.random.default_rng(0)
        durumlar = [kapi.guncelle(BOS + rng.normal(0, 4, BOS.shape)) for _ in range(5)]
        self.assertEqual(set(durumlar), {"bos"})
        kapi.guncelle(nesneli())
        durumlar = [kapi.guncelle(nesneli() + rng.normal(0, 4, BOS.shape)) for _ in range(3)]
        self.assertEqual(durumlar[-1], "sabit")

    def test_bos_kutu_bos_sayilir(self):
        kapi = KareKapisi(sabit_kare=3)
        kapi.referans_al(BOS)
        self.assertEqual(kapi.guncelle(BOS), "bos")

    def test_referans_yoksa_ilk_kare_referans_olur(self):
        kapi = KareKapisi(sabit_kare=3)
        self.assertEqual(kapi.guncelle(BOS), "bos")
        self.assertEqual(kapi.guncelle(nesneli()), "hareketli")

    def test_sabit_duran_nesne_sabit_kare_sonra_sabit_olur(self):
        kapi = KareKapisi(sabit_kare=3)
        kapi.referans_al(BOS)
        durumlar = [kapi.guncelle(nesneli()) for _ in range(4)]
        self.assertEqual(durumlar, ["hareketli", "hareketli", "hareketli", "sabit"])

    def test_hareket_sabitligi_sifirlar(self):
        kapi = KareKapisi(sabit_kare=2)
        kapi.referans_al(BOS)
        for _ in range(3):
            kapi.guncelle(nesneli(200))
        self.assertEqual(kapi.guncelle(nesneli(200)), "sabit")
        self.assertEqual(kapi.guncelle(nesneli(120)), "hareketli")  # nesne oynadı

    def test_yeni_referans_alinabilir(self):
        kapi = KareKapisi(sabit_kare=3)
        kapi.referans_al(BOS)
        aydinlik = BOS + 60  # ışık değişti, kutu hâlâ boş
        self.assertNotEqual(kapi.guncelle(aydinlik), "bos")
        kapi.referans_al(aydinlik)
        self.assertEqual(kapi.guncelle(aydinlik), "bos")


class OylamaTesti(unittest.TestCase):
    def test_cogunluk_olusmadan_karar_yok(self):
        oy = Oylama(5)
        self.assertIsNone(oy.ekle("DOA'ya uygun"))
        self.assertIsNone(oy.ekle("DOA'ya uygun"))

    def test_cogunluk_karari_dondurur(self):
        oy = Oylama(5)
        for k in ["DOA'ya uygun", "mavi kutuya", "DOA'ya uygun", "DOA'ya uygun"]:
            sonuc = oy.ekle(k)
        self.assertEqual(sonuc, "DOA'ya uygun")  # 5'lik pencerede 3 oy = çoğunluk

    def test_titreyen_tahminde_cogunluk_kazanir(self):
        oy = Oylama(5)
        for k in ["mavi kutuya", "DOA'ya uygun", "DOA'ya uygun", "mavi kutuya", "DOA'ya uygun"]:
            sonuc = oy.ekle(k)
        self.assertEqual(sonuc, "DOA'ya uygun")

    def test_pencere_eski_oylari_unutur(self):
        oy = Oylama(3)
        for k in ["mavi kutuya"] * 3 + ["DOA'ya uygun"] * 2:
            sonuc = oy.ekle(k)
        self.assertEqual(sonuc, "DOA'ya uygun")

    def test_sifirla(self):
        oy = Oylama(3)
        oy.ekle("mavi kutuya")
        oy.ekle("mavi kutuya")
        oy.sifirla()
        self.assertIsNone(oy.ekle("mavi kutuya"))


class CanliKararTesti(unittest.TestCase):
    def test_bos_kutuda_model_calismaz(self):
        ck, model = yeni_karar(), SayanModel(logit("pet"))
        for _ in range(10):
            durum = ck.isle(BOS, model)
        self.assertEqual(model.cagri, 0)
        self.assertEqual(durum["durum"], "bos")
        self.assertIsNone(durum["karar"])

    def test_sabit_duran_nesneye_karar_verilir(self):
        # Eski canli.py'de sabit duran nesneye hiç karar çıkmıyordu (çıkarım yalnızca hareketteydi).
        ck, model = yeni_karar(sabit_kare=3, pencere=5), SayanModel(logit("pet"))
        for _ in range(10):
            durum = ck.isle(nesneli(), model)
        self.assertEqual(durum["karar"], karar.KARAR_DOA)
        self.assertEqual(durum["anlik_sinif"], "pet")
        self.assertGreater(model.cagri, 0)

    def test_modele_nesne_kutusu_iletilir_ve_durumda_gorunur(self):
        ck, model = yeni_karar(sabit_kare=3), SayanModel(logit("pet"))
        for _ in range(6):
            durum = ck.isle(nesneli(), model)
        self.assertIsNotNone(durum["kutu"])
        self.assertEqual(model.kutular[-1], durum["kutu"])
        self.assertIsNone(ck.isle(BOS, model)["kutu"])

    def test_nesne_hareket_ederken_model_calismaz(self):
        ck, model = yeni_karar(), SayanModel(logit("pet"))
        for i in range(10):
            ck.isle(nesneli(120 if i % 2 else 220), model)  # her karede oynuyor
        self.assertEqual(model.cagri, 0)

    def test_kagit_karton_mavi_kutuya(self):
        ck, model = yeni_karar(), SayanModel(logit("kagit-karton"))
        for _ in range(10):
            durum = ck.isle(nesneli(), model)
        self.assertEqual(durum["karar"], karar.KARAR_MAVI)

    def test_yuksek_enerji_emin_degilim(self):
        # Düz logitler: enerji = -logsumexp(0,0,0,0) = -log 4 ≈ -1.39 > -5 eşiği.
        ck, model = yeni_karar(esik=-5.0), SayanModel(np.zeros(4))
        for _ in range(10):
            durum = ck.isle(nesneli(), model)
        self.assertEqual(durum["karar"], karar.KARAR_EMIN_DEGIL)

    def test_nesne_cikinca_karar_sifirlanir(self):
        ck, model = yeni_karar(), SayanModel(logit("pet"))
        for _ in range(10):
            ck.isle(nesneli(), model)
        durum = ck.isle(BOS, model)
        self.assertEqual(durum["durum"], "bos")
        self.assertIsNone(durum["karar"])

    def test_nesne_degisince_eski_oylar_karismaz(self):
        ck = yeni_karar(sabit_kare=2, pencere=5)
        pet = SayanModel(logit("pet"))
        for _ in range(8):
            ck.isle(nesneli(200), pet)
        karton = SayanModel(logit("kagit-karton"))
        for _ in range(4):  # yeni nesne: 2 hareketli kare, sonra 2 sabit karede çıkarım
            durum = ck.isle(nesneli(120), karton)
        self.assertIsNone(durum["karar"])  # 2 oy < çoğunluk (3): henüz karar yok
        durum = ck.isle(nesneli(120), karton)
        self.assertEqual(durum["karar"], karar.KARAR_MAVI)

    def test_cikarim_suresi_olculur(self):
        ck, model = yeni_karar(), SayanModel(logit("cam"))
        for _ in range(6):
            durum = ck.isle(nesneli(), model)
        self.assertTrue(durum["cikarim_yapildi"])
        self.assertGreaterEqual(durum["cikarim_ms"], 0.0)

    def test_guven_sicaklikli_en_yuksek_olasiliktir(self):
        # Güven = softmax(logit / T) içindeki en büyük olasılık; T, esik.json'dan gelir.
        x = np.array([2.0, 1.0, 0.0, -1.0])
        for T in (1.0, 2.0):
            ck, model = yeni_karar(T=T), SayanModel(x)
            for _ in range(4):
                durum = ck.isle(nesneli(), model)
            beklenen = np.exp(x / T).max() / np.exp(x / T).sum()
            self.assertAlmostEqual(durum["guven"], beklenen, places=9)

    def test_guven_cikarim_yokken_bos(self):
        ck, model = yeni_karar(), SayanModel(logit("pet"))
        self.assertIsNone(ck.isle(BOS, model)["guven"])
        self.assertIsNone(ck.isle(nesneli(), model)["guven"])  # nesne yeni geldi: hareketli

    def test_model_cikisi_sinif_sayisiyla_uyusmazsa_hata(self):
        ck, model = yeni_karar(sabit_kare=3), SayanModel(np.zeros(1000))
        for _ in range(3):  # nesne henüz sabit değil: model çağrılmaz
            ck.isle(nesneli(), model)
        self.assertEqual(model.cagri, 0)
        kare = nesneli()
        with self.assertRaises(ValueError):
            ck.isle(kare, model)  # ilk sabit kare: model çağrılır, çıktı 1000 değer


class OynatmaSaatiTesti(unittest.TestCase):
    """Video dosyası duvar saatine göre oynar: erken kalınca bekler, geride kalınca kare atlar."""

    def test_erken_kalinca_sonraki_kareye_kadar_bekler(self):
        saat = OynatmaSaati(fps=10.0, baslangic=0.0)
        bekle, atla = saat.sonraki(simdi=0.03)  # 1. kare 0,1 sn'de gösterilmeli
        self.assertAlmostEqual(bekle, 0.07)
        self.assertEqual(atla, 0)

    def test_bekleme_birikmez_hedef_zamana_gore_hesaplanir(self):
        # Sabit 1/fps uyku işleme süresini eklerdi; hedef zaman ise kaymaz.
        saat = OynatmaSaati(fps=10.0, baslangic=0.0)
        saat.sonraki(simdi=0.03)
        bekle, _ = saat.sonraki(simdi=0.15)  # 2. kare 0,2 sn'de
        self.assertAlmostEqual(bekle, 0.05)

    def test_geride_kalinca_kare_atlar(self):
        saat = OynatmaSaati(fps=10.0, baslangic=0.0)
        bekle, atla = saat.sonraki(simdi=0.35)  # 1, 2, 3. karelerin zamanı geçti
        self.assertEqual(bekle, 0.0)
        self.assertEqual(atla, 2)  # 1 ve 2 atlanır, 3 okunur
        bekle, atla = saat.sonraki(simdi=0.36)  # 4. kare 0,4 sn'de
        self.assertAlmostEqual(bekle, 0.04)
        self.assertEqual(atla, 0)

    def test_sifirla_basa_sarar(self):
        saat = OynatmaSaati(fps=10.0, baslangic=0.0)
        saat.sonraki(simdi=5.0)
        saat.sifirla(simdi=10.0)
        bekle, atla = saat.sonraki(simdi=10.0)
        self.assertAlmostEqual(bekle, 0.1)
        self.assertEqual(atla, 0)

    def test_gecersiz_fps_yerine_30_kullanilir(self):
        for deger in (0.0, -5.0, float("nan"), float("inf"), 1000.0, None):
            self.assertEqual(dosya_fps(deger), 30.0, deger)
        self.assertEqual(dosya_fps(25.0), 25.0)


class OkumaDenetimiTesti(unittest.TestCase):
    """Kameradan okuma başarısız olunca: önce bekle, sonra kamerayı yeniden aç, sonra vazgeç."""

    def test_anlik_aksamada_beklenir(self):
        d = OkumaDenetimi(sinir=3)
        self.assertEqual(d.basarisiz(), "bekle")
        self.assertEqual(d.basarisiz(), "bekle")
        d.basarili()
        self.assertEqual(d.basarisiz(), "bekle")  # sayaç başarılı okumada sıfırlandı

    def test_sinir_asilinca_bir_kez_yeniden_acilir_sonra_vazgecilir(self):
        d = OkumaDenetimi(sinir=2)
        self.assertEqual([d.basarisiz() for _ in range(2)], ["bekle", "yeniden_ac"])
        self.assertEqual([d.basarisiz() for _ in range(2)], ["bekle", "vazgec"])

    def test_yeniden_acilan_kamera_calisirsa_hak_yenilenir(self):
        d = OkumaDenetimi(sinir=1)
        self.assertEqual(d.basarisiz(), "yeniden_ac")
        d.basarili()
        self.assertEqual(d.basarisiz(), "yeniden_ac")


class OkumaDenetimiSureTesti(unittest.TestCase):
    """R6: V4L2'de takılan kamerada her read() ~10 sn bekler; sayaç tek başına ~5 dk sürer."""

    def setUp(self):
        self.an = 100.0
        self.d = OkumaDenetimi(sinir=30, sure_siniri=3.0, saat=lambda: self.an)

    def test_uzun_suredir_kare_yoksa_sayac_dolmadan_yeniden_acilir(self):
        self.an += 10.0
        self.assertEqual(self.d.basarisiz(), "yeniden_ac")

    def test_yeniden_acilan_kameraya_da_sure_taninir(self):
        self.an += 10.0
        self.d.basarisiz()
        self.an += 1.0
        self.assertEqual(self.d.basarisiz(), "bekle")
        self.an += 3.0
        self.assertEqual(self.d.basarisiz(), "vazgec")

    def test_kisa_aksamada_beklenir_ve_basari_saati_sifirlar(self):
        self.an += 2.0
        self.assertEqual(self.d.basarisiz(), "bekle")
        self.d.basarili()
        self.an += 2.5
        self.assertEqual(self.d.basarisiz(), "bekle")


class NesneNumarasiTesti(unittest.TestCase):
    """Sayfanın 'Son kararlar' listesi kaydı nesneye bağlar: kutu boşalıp yeni nesne gelince artar."""

    def test_ayni_nesne_kipirdasa_da_numara_degismez(self):
        ck, model = yeni_karar(sabit_kare=1), SayanModel(logit("pet"))
        self.assertEqual(ck.isle(BOS, model)["nesne_no"], 0)
        numaralar = {ck.isle(nesneli(), model)["nesne_no"] for _ in range(3)}
        numaralar.add(ck.isle(nesneli(120.0), model)["nesne_no"])  # kıpırdadı (hareketli)
        numaralar |= {ck.isle(nesneli(120.0), model)["nesne_no"] for _ in range(2)}
        self.assertEqual(numaralar, {1})

    def test_kutu_bosalip_yeni_nesne_gelince_artar(self):
        ck, model = yeni_karar(sabit_kare=1), SayanModel(logit("pet"))
        ck.isle(nesneli(), model)
        self.assertEqual(ck.isle(BOS, model)["nesne_no"], 1)  # boşken son nesnenin numarası kalır
        self.assertEqual(ck.isle(nesneli(), model)["nesne_no"], 2)


class SonCikarimlarTesti(unittest.TestCase):
    def test_son_30_cikarim_suresi_gercek_olcumlerden(self):
        ck, model = yeni_karar(sabit_kare=1), SayanModel(logit("pet"))
        self.assertEqual(ck.isle(BOS, model)["son_cikarim_ms"], [])
        for _ in range(40):
            durum = ck.isle(nesneli(), model)
        son = durum["son_cikarim_ms"]
        self.assertEqual(len(son), 30)
        self.assertAlmostEqual(son[-1], durum["cikarim_ms"], places=2)

    def test_istatistik_son(self):
        ist = CikarimIstatistigi(pencere=100)
        for ms in range(50):
            ist.ekle(float(ms))
        self.assertEqual(ist.son(3), [47.0, 48.0, 49.0])


class GurultuluKutuTesti(unittest.TestCase):
    """Karanlıkta kamera kazancı artınca tek tük gürültü pikselleri kutuyu tüm kareye yaymamalı."""

    def kutu(self, kare):
        kapi = KareKapisi(sabit_kare=1)
        kapi.referans_al(BOS)
        kapi.guncelle(kare)
        kapi.guncelle(kare)
        return kapi.nesne_kutusu()

    def test_tek_tuk_gurultu_kutuyu_kareye_yaymaz(self):
        kare = nesneli()  # nesne: x 50-110, y 30-90 (160x120)
        gurultu = (np.random.default_rng(0).random(BOS.shape) < 0.03) & (kare == BOS)
        kare[gurultu] = 120.0
        x0, y0, x1, y1 = self.kutu(kare)
        self.assertGreater(x0, 0.25)
        self.assertLess(x1, 0.75)
        self.assertGreater(y0, 0.15)
        self.assertLess(y1, 0.85)

    def test_gurultusuz_kutu_degismez(self):
        # 60x60 nesne, her yana %10 pay: x 44-116, y 24-96
        self.assertEqual(tuple(round(v, 4) for v in self.kutu(nesneli())),
                         (round(44 / 160, 4), round(24 / 120, 4), round(116 / 160, 4), round(96 / 120, 4)))

    def test_ince_nesne_kaybolmaz(self):
        kare = BOS.copy()
        kare[10:110, 78:83] = 200.0  # 5 piksel genişliğinde pipet
        x0, _, x1, _ = self.kutu(kare)
        self.assertLessEqual(x0, 78 / 160)
        self.assertGreaterEqual(x1, 83 / 160)

    def test_asindirmanin_sildigi_ince_nesnede_ham_maske(self):
        kare = BOS.copy()
        for x in (40, 78, 118):
            kare[10:110, x:x + 2] = 200.0  # 2 piksellik çubuklar: aşındırma hepsini siler
        x0, _, x1, _ = self.kutu(kare)
        self.assertLessEqual(x0, 40 / 160)
        self.assertGreaterEqual(x1, 120 / 160)

    def test_saydam_sisenin_ince_kenarlari_kutuda_kalir(self):
        # Saydam PET: gövdenin yalnız 1 piksellik kenar çizgileri değişir, ortada kalın bir etiket var.
        # Aşındırma kenarları siler; kutu yalnız etiketi sarmamalı, kalın parçaya bağlı kenarlar geri gelmeli.
        kare = BOS.copy()
        kare[20:101, 25] = kare[20:101, 135] = 200.0   # yan kenarlar
        kare[20, 25:136] = kare[100, 25:136] = 200.0   # alt ve üst kenar
        kare[50:71, 25:136] = 200.0                     # etiket
        x0, y0, x1, y1 = self.kutu(kare)
        self.assertLessEqual(y0, 20 / 120)
        self.assertGreaterEqual(y1, 101 / 120)
        self.assertLessEqual(x0, 25 / 160)
        self.assertGreaterEqual(x1, 136 / 160)

    def test_nesneye_degmeyen_damla_kutuyu_yaymaz(self):
        # Islak şişeden damlayan su ya da kırıntı: kalın ama nesneye değmeyen leke kutuya girmemeli.
        kare = nesneli()
        kare[2:7, 150:155] = 200.0  # köşede 5x5 damla
        self.assertEqual(tuple(round(v, 4) for v in self.kutu(kare)),
                         (round(44 / 160, 4), round(24 / 120, 4), round(116 / 160, 4), round(96 / 120, 4)))

    def test_ince_uzun_kablo_kareyi_bekletmez(self):
        # Geri çatma her yinelemede 1 piksel ilerler; tüm kareyi dolaşan 1 piksellik kablo sınırsız
        # döngüde O1'de saniyeye yaklaşıyordu (kablo, şarj aleti demo nesnesi).
        kare = BOS.copy()
        kare[0:8, 0:8] = 200.0
        for y in range(0, 120, 2):
            kare[y, :] = 200.0
            kare[y:y + 2, 159 if (y // 2) % 2 == 0 else 0] = 200.0
        kapi = KareKapisi(sabit_kare=1)
        kapi.referans_al(BOS)
        kapi.guncelle(kare)
        t0 = time.perf_counter()
        self.assertIsNotNone(kapi.kutu_ve_alan())
        self.assertLess(time.perf_counter() - t0, 0.03)

    def test_gurultuden_baska_bir_sey_yoksa_kutu_tum_kare(self):
        # Karanlık, boş kutu, dağınık gürültü: aşındırma hepsini siler, ham maskeyle kutu kareyi kaplar.
        kare = BOS.copy()
        kare[np.random.default_rng(1).random(BOS.shape) < 0.05] = 120.0
        x0, y0, x1, y1 = self.kutu(kare)
        self.assertGreater((x1 - x0) * (y1 - y0), 0.9)


class KutuAlaniSiniriTesti(unittest.TestCase):
    """Kareyi kaplayan değişim (kadrajda kişi, ışık değişimi, gürültü) modele verilmez:
    model insanı reddedemiyor, emin bir 'mavi kutuya' diyordu."""

    def test_kareyi_kaplayan_degisimde_model_cagrilmaz(self):
        ck, model = yeni_karar(sabit_kare=1), SayanModel(logit("pet"))
        for _ in range(4):
            durum = ck.isle(np.full_like(BOS, 120.0), model)
        self.assertEqual(durum["durum"], BUYUK_DEGISIM)
        self.assertEqual(model.cagri, 0)
        self.assertIsNone(durum["karar"])
        self.assertIn("R", durum["alt_bilgi"])

    def test_normal_nesne_engellenmez(self):
        ck, model = yeni_karar(sabit_kare=1), SayanModel(logit("pet"))
        for _ in range(4):
            durum = ck.isle(nesneli(), model)
        self.assertEqual(durum["karar"], "DOA'ya uygun")

    def test_kadrajin_yuzde_altmisini_kaplayan_nesne_modele_gider(self):
        # Işık kutusu belgesi: nesne kadrajın ~%40-75'ini kaplamalı. Pay alanı büyütüyordu (x1,44).
        kare = BOS.copy()
        kare[14:107, 18:143] = 200.0  # 125x93 piksel: karenin ~%60'ı
        ck, model = yeni_karar(sabit_kare=1), SayanModel(logit("pet"))
        for _ in range(4):
            durum = ck.isle(kare, model)
        self.assertEqual(durum["durum"], "sabit")
        self.assertGreater(model.cagri, 0)

    def test_sinir_1_denetimi_kapatir(self):
        ck, model = yeni_karar(sabit_kare=1, kutu_alan_siniri=1.0), SayanModel(logit("pet"))
        for _ in range(4):
            ck.isle(np.full_like(BOS, 120.0), model)
        self.assertGreater(model.cagri, 0)

    def test_buyuk_degisimden_sonra_oylama_sifirdan_baslar(self):
        # Işık yavaşça artar: kareden kareye fark küçük (kapı "sabit" kalır), referansa göre tüm kare değişir.
        ck, model = yeni_karar(sabit_kare=1), SayanModel(logit("pet"))
        for _ in range(3):
            ck.isle(nesneli(), model)
        self.assertGreater(len(ck.oylama.oylar), 0)
        for adim in range(1, 20):
            durum = ck.isle(nesneli() + 2.0 * adim, model)
            if durum["durum"] == BUYUK_DEGISIM:
                break
        self.assertEqual(durum["durum"], BUYUK_DEGISIM)
        self.assertEqual(len(ck.oylama.oylar), 0)
        self.assertIsNone(ck.kesin)


class KareHiziTesti(unittest.TestCase):
    """R11: ekrandaki kare hızı son karelerin zaman damgalarından (kayan pencere) ölçülür."""

    def test_yeterli_kare_yokken_deger_yok(self):
        h = KareHizi(pencere=30, en_az=5)
        self.assertEqual([h.ekle(i / 30) for i in range(4)], [None] * 4)
        self.assertAlmostEqual(h.ekle(4 / 30), 30.0, places=6)

    def test_yetisme_patlamasi_hizi_sisirmez(self):
        # geride kalan oynatma iki kareyi art arda işler; ortalama yine ~30 kalır
        h = KareHizi(pencere=30, en_az=5)
        zamanlar = [i / 30 for i in range(10)] + [10 / 30 + 0.03, 10 / 30 + 0.031] + [(i + 1) / 30 + 0.031 for i in range(11, 20)]
        degerler = [d for d in (h.ekle(t) for t in zamanlar) if d is not None]
        self.assertLess(max(degerler), 33.0)

    def test_pencere_eski_kareleri_unutur(self):
        h = KareHizi(pencere=5, en_az=2)
        for i in range(5):
            h.ekle(i * 1.0)  # 1 FPS
        for i in range(5):
            son = h.ekle(5.0 + i * 0.1)  # 10 FPS
        self.assertAlmostEqual(son, 10.0, places=6)

    def test_sifirla(self):
        h = KareHizi(pencere=30, en_az=2)
        h.ekle(0.0), h.ekle(0.1)
        h.sifirla()
        self.assertIsNone(h.ekle(5.0))


class CikarimIstatistigiTesti(unittest.TestCase):
    def test_bosken_degerler_yok(self):
        ist = CikarimIstatistigi()
        self.assertEqual(ist.sayi, 0)
        self.assertIsNone(ist.ortalama())
        self.assertIsNone(ist.p95())

    def test_ortalama_ve_p95_son_pencereden(self):
        ist = CikarimIstatistigi(pencere=20)
        for ms in range(1, 101):  # 1..100 ms; pencerede son 20: 81..100
            ist.ekle(float(ms))
        self.assertEqual(ist.sayi, 100)
        self.assertAlmostEqual(ist.ortalama(), 90.5)
        self.assertEqual(ist.p95(), 99.0)

    def test_ortalama_canli_durumda_kutu_bosken_de_gorunur(self):
        ck, model = yeni_karar(), SayanModel(logit("pet"))
        ilk = ck.isle(BOS, model)
        self.assertEqual(ilk["cikarim_sayisi"], 0)
        self.assertIsNone(ilk["ort_cikarim_ms"])
        for _ in range(6):
            ck.isle(nesneli(), model)
        bos = ck.isle(BOS, model)  # nesne çıktı: anlık çıkarım yok, ortalama kalır
        self.assertIsNone(bos["cikarim_ms"])
        self.assertEqual(bos["cikarim_sayisi"], model.cagri)
        self.assertGreaterEqual(bos["ort_cikarim_ms"], 0.0)


class AltBilgiTesti(unittest.TestCase):
    """Büyük 3'lü karar değişmez; altında kutu rengi ya da 'emin değilim' uyarısı gösterilir."""

    def karar_ver(self, *siniflar, esik=None, x=8.0):
        ck = yeni_karar(esik=esik)
        model = SayanModel(*[logit(s, x) for s in siniflar])
        for _ in range(3 + len(siniflar)):  # 3 hareketli/sabitlenme karesi + her çıkarım
            durum = ck.isle(nesneli(), model)
        return durum

    def test_renk_cogunluk_sinifindan_gelir(self):
        durum = self.karar_ver("pet", "cam", "pet", "pet")  # hepsi DOA; çoğunluk pet
        self.assertEqual(durum["karar"], karar.KARAR_DOA)
        self.assertEqual(durum["kesin_sinif"], "pet")
        self.assertIn("sarı", durum["alt_bilgi"])

    def test_her_sinifin_kutu_rengi(self):
        for sinif, renk in (("cam", "yeşil"), ("metal", "açık gri"), ("kagit-karton", "Kâğıt")):
            with self.subTest(sinif=sinif):
                self.assertIn(renk, self.karar_ver(sinif, sinif, sinif)["alt_bilgi"])

    def test_emin_degilimde_tarafsiz_uyari(self):
        durum = self.karar_ver("cam", "cam", "cam", esik=-100.0)  # her enerji eşiğin üstünde
        self.assertEqual(durum["karar"], karar.KARAR_EMIN_DEGIL)
        self.assertIsNone(durum["kesin_sinif"])
        self.assertIn("ikincil kontrol", durum["alt_bilgi"])
        self.assertNotIn("yeşil", durum["alt_bilgi"])

    def test_karar_yokken_alt_bilgi_yok(self):
        ck, model = yeni_karar(), SayanModel(logit("pet"))
        self.assertIsNone(ck.isle(BOS, model)["alt_bilgi"])
        for _ in range(4):  # yalnız 1 çıkarım: çoğunluk yok
            durum = ck.isle(nesneli(), model)
        self.assertIsNone(durum["karar"])
        self.assertIsNone(durum["alt_bilgi"])


class IlerlemeTesti(unittest.TestCase):
    """Sayfa 'bekleniyor' yerine neyin beklendiğini gösterir: sabitlenme ve oy sayısı."""

    def test_sabitlenirken_sayac_ilerler(self):
        ck, model = yeni_karar(sabit_kare=3), SayanModel(logit("pet"))
        ilk = ck.isle(nesneli(), model)
        self.assertEqual((ilk["durum"], ilk["sabit_sayac"], ilk["sabit_gerekli"]), ("hareketli", 0, 3))
        self.assertEqual(ck.isle(nesneli(), model)["sabit_sayac"], 1)

    def test_oylarken_oy_sayisi_ilerler(self):
        ck, model = yeni_karar(sabit_kare=3, pencere=5), SayanModel(logit("pet"))
        for _ in range(3):
            durum = ck.isle(nesneli(), model)
        self.assertEqual((durum["oy_sayisi"], durum["oy_gerekli"]), (0, 3))
        sayilar = [ck.isle(nesneli(), model)["oy_sayisi"] for _ in range(3)]
        self.assertEqual(sayilar, [1, 2, 3])

    def test_titreyen_oylarda_onde_gidenin_sayisi(self):
        o = Oylama(5)
        for oy in ("a", "b", "a"):
            o.ekle(oy)
        self.assertEqual(o.onde_giden(), ("a", 2))
        o.sifirla()
        self.assertEqual(o.onde_giden(), (None, 0))

    def test_durumda_p95_cikarim_var(self):
        ck, model = yeni_karar(sabit_kare=1), SayanModel(logit("pet"))
        self.assertIsNone(ck.isle(BOS, model)["p95_cikarim_ms"])
        for _ in range(3):
            durum = ck.isle(nesneli(), model)
        self.assertIsNotNone(durum["p95_cikarim_ms"])
        # ilk çıkarımın karesinde de dolu (bir kare geriden gelmez)
        ilk = yeni_karar(sabit_kare=1)
        ilk.isle(nesneli(), model)
        self.assertIsNotNone(ilk.isle(nesneli(), model)["p95_cikarim_ms"])

    def test_bos_kutuda_oy_yok(self):
        durum = yeni_karar().isle(BOS, SayanModel(logit("pet")))
        self.assertEqual(durum["oy_sayisi"], 0)


if __name__ == "__main__":
    unittest.main()
