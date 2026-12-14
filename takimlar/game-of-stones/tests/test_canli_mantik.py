"""src/canli_mantik.py testleri: nesne/sabitlik kapısı, kare oylaması ve karar akışı.

Çalıştırma (takım klasöründen): python3 -m unittest discover -s tests
Yalnızca numpy gerekir; kamera, OpenCV ve onnxruntime gerekmez. Model yerine sahte
logit döndüren bir fonksiyon verilir.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import karar  # noqa: E402
from canli_mantik import CanliKarar, KareKapisi, Oylama  # noqa: E402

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

    def __call__(self) -> np.ndarray:
        cikis = self.cikislar[min(self.cagri, len(self.cikislar) - 1)]
        self.cagri += 1
        return cikis


def yeni_karar(esik=None, sabit_kare=3, pencere=5, T=1.0) -> CanliKarar:
    kapi = KareKapisi(sabit_kare=sabit_kare)
    kapi.referans_al(BOS)
    return CanliKarar(SINIFLAR, {"T": T, "esik": esik}, kapi, Oylama(pencere))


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


if __name__ == "__main__":
    unittest.main()
