"""cikarim.py testleri (kartsız; onnxruntime gerekmez, oturum sahte nesneyle değiştirilir):
    python3 src/test_cikarim.py

Gerçek modelle yapılan sınama (Beyaz'ın kendi tespitiyle birebir aynı kutular, TIDL benzetimi) training/README.md'de.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cikarim import BeyazTespitci, beyaz_boyutlandir, nms, sinif_adi_sadele  # noqa: E402


class SahteOturum:
    """onnxruntime oturumu yerine: verilen çıktıları döndürür, son girişi saklar."""

    def __init__(self, kutular, siniflar):
        self.kutular, self.siniflar = kutular, siniflar
        self.son_giris = None

    def run(self, cikis_adlari, girisler):
        self.son_giris = girisler
        return [self.kutular, self.siniflar]


REG_MAX = 16
GIRIS_G, GIRIS_Y = 64, 32          # küçük sahte giriş: P3 8x4, P4 4x2, P5 2x1 hücre
ADIMLAR = [8, 16, 32]


def bos_ciktilar(sinif_sayisi=2):
    """Bütün hücreler 'nesne yok' (sınıf logit -20 -> güven ~2e-9, ölçüm eşiğinin çok altında)."""
    ciktilar = []
    for adim in ADIMLAR:
        cikti = np.zeros((1, 4 * REG_MAX + sinif_sayisi, GIRIS_Y // adim, GIRIS_G // adim), dtype=np.float32)
        cikti[0, 4 * REG_MAX:] = -20.0
        ciktilar.append(cikti)
    return ciktilar


def nesne_koy(ciktilar, seviye, satir, sutun, kutucuklar, sinif, logit):
    """Bir hücreye kutu yaz: kenar uzaklıkları (sol, üst, sağ, alt) 'kutucuklar' kadar adım olur
    (DFL dağılımı tek kutucukta toplanmış: beklenen değer tam o kutucuk)."""
    cikti = ciktilar[seviye]
    for kenar, kutucuk in enumerate(kutucuklar):
        cikti[0, kenar * REG_MAX:(kenar + 1) * REG_MAX, satir, sutun] = 0.0
        cikti[0, kenar * REG_MAX + kutucuk, satir, sutun] = 50.0
    cikti[0, 4 * REG_MAX + sinif, satir, sutun] = logit


def sahte_beyaz(ciktilar, sinif_adlari=("tasit",), model_siniflari=("Taşıt", "İnsan"), sinif_bagimsiz=False):
    tespitci = BeyazTespitci.__new__(BeyazTespitci)  # onnxruntime açmadan
    tespitci.genislik, tespitci.yukseklik, tespitci.dolgu = GIRIS_G, GIRIS_Y, 114
    tespitci.giris_adi, tespitci.cikis_adlari = "goruntu", ["p3", "p4", "p5"]
    tespitci.adimlar, tespitci.reg_max = [float(adim) for adim in ADIMLAR], REG_MAX
    tespitci.model_siniflari = list(model_siniflari)
    tespitci.guven_esigi, tespitci.sinif_bagimsiz_nms = 0.001, sinif_bagimsiz
    tespitci.sinif_eslesmesi, tespitci.atilan_siniflar = tespitci.siniflari_eslestir(
        None if sinif_adlari is None else list(sinif_adlari))
    tespitci.izgara = tespitci.izgara_hazirla()
    tespitci.tuval = np.empty((GIRIS_Y, GIRIS_G, 3), dtype=np.uint8)
    tespitci.tensor = np.empty((1, 3, GIRIS_Y, GIRIS_G), dtype=np.float32)
    tespitci.oturum = SahteOturum(*ciktilar[:2])
    tespitci.oturum.run = lambda adlar, girisler: (setattr(tespitci.oturum, "son_giris", girisler), ciktilar)[1]
    return tespitci


class BeyazOnIslemeTesti(unittest.TestCase):
    def test_16_9_sol_ust_ve_alt_dolgu(self):
        goruntu = np.full((1080, 1920, 3), 200, dtype=np.uint8)
        tuval, oran = beyaz_boyutlandir(goruntu, 640, 384, 114)
        self.assertEqual(tuval.shape, (384, 640, 3))
        self.assertAlmostEqual(oran, 1 / 3)
        self.assertTrue((tuval[:360] == 200).all())   # 1080/3 = 360 satır görüntü
        self.assertTrue((tuval[360:] == 114).all())   # kalan 24 satır dolgu

    def test_4_3_yuksekligi_sinirlar_sag_dolgu(self):
        goruntu = np.full((960, 1280, 3), 50, dtype=np.uint8)
        tuval, oran = beyaz_boyutlandir(goruntu, 640, 384, 114)
        self.assertAlmostEqual(oran, 0.4)             # min(640/1280, 384/960)
        self.assertTrue((tuval[:, :512] == 50).all())
        self.assertTrue((tuval[:, 512:] == 114).all())

    def test_tensor_bgr_0_1_nchw(self):
        tespitci = sahte_beyaz(bos_ciktilar())
        goruntu = np.zeros((GIRIS_Y, GIRIS_G, 3), dtype=np.uint8)
        goruntu[..., 0], goruntu[..., 2] = 51, 255
        self.assertEqual(len(tespitci.tespit_et(goruntu)), 0)
        tensor = tespitci.oturum.son_giris["goruntu"]
        self.assertEqual(tensor.shape, (1, 3, GIRIS_Y, GIRIS_G))
        self.assertEqual(tensor.dtype, np.float32)
        self.assertAlmostEqual(float(tensor[0, 0, 0, 0]), 0.2, places=6)   # B kanalı önde, /255
        self.assertAlmostEqual(float(tensor[0, 2, 0, 0]), 1.0, places=6)

    def test_tensor_rgb_ultralytics_paketi(self):
        # Ultralytics (YOLO11) paketi RGB bekler: görüntü BGR okunur, kanallar ters çevrilir
        tespitci = sahte_beyaz(bos_ciktilar())
        tespitci.rgb = True
        goruntu = np.zeros((GIRIS_Y, GIRIS_G, 3), dtype=np.uint8)
        goruntu[..., 0], goruntu[..., 2] = 51, 255
        tespitci.tespit_et(goruntu)
        tensor = tespitci.oturum.son_giris["goruntu"]
        self.assertAlmostEqual(float(tensor[0, 0, 0, 0]), 1.0, places=6)   # R kanalı önde
        self.assertAlmostEqual(float(tensor[0, 2, 0, 0]), 0.2, places=6)


class BeyazSinifEslesmesiTesti(unittest.TestCase):
    def test_turkce_harf_ve_buyuk_kucuk_farki_onemsenmez(self):
        self.assertEqual(sinif_adi_sadele(" Taşıt "), sinif_adi_sadele("TASIT"))
        tespitci = sahte_beyaz(bos_ciktilar(), sinif_adlari=("TASIT",))
        self.assertEqual(tespitci.sinif_eslesmesi.tolist(), [0, -1])
        self.assertEqual(tespitci.atilan_siniflar, ["İnsan"])

    def test_sira_test_setine_gore(self):
        tespitci = sahte_beyaz(bos_ciktilar(), sinif_adlari=("insan", "tasit"))
        self.assertEqual(tespitci.sinif_eslesmesi.tolist(), [1, 0])

    def test_modelde_olmayan_test_sinifi_hata(self):
        with self.assertRaises(ValueError):
            sahte_beyaz(bos_ciktilar(), sinif_adlari=("yaya",))


class BeyazKutuCozumuTesti(unittest.TestCase):
    def test_tek_kutu_dogru_yere_ve_olcege(self):
        ciktilar = bos_ciktilar()
        # P3 hücresi (satır 1, sütun 2): merkez (20, 12); uzaklıklar 1,1,2,2 adım (adım 8) -> kutu (12, 4, 36, 28)
        nesne_koy(ciktilar, 0, 1, 2, (1, 1, 2, 2), sinif=0, logit=3.0)
        goruntu = np.zeros((64, 128, 3), dtype=np.uint8)            # oran 0.5 -> görüntüde (24, 8, 72, 56)
        sonuc = sahte_beyaz(ciktilar).tespit_et(goruntu)
        self.assertEqual(sonuc.shape, (1, 6))
        sinif, guven, x1, y1, x2, y2 = sonuc[0]
        self.assertEqual(sinif, 0)
        self.assertAlmostEqual(guven, 1 / (1 + np.exp(-3.0)), places=5)
        self.assertTrue(np.allclose([x1, y1, x2, y2], [24 / 128, 8 / 64, 72 / 128, 56 / 64], atol=1e-5))

    def test_test_setinde_olmayan_sinif_atilir(self):
        ciktilar = bos_ciktilar()
        nesne_koy(ciktilar, 0, 1, 2, (1, 1, 2, 2), sinif=1, logit=5.0)   # İnsan
        nesne_koy(ciktilar, 1, 0, 0, (1, 1, 1, 1), sinif=0, logit=2.0)   # Taşıt
        sonuc = sahte_beyaz(ciktilar).tespit_et(np.zeros((GIRIS_Y, GIRIS_G, 3), dtype=np.uint8))
        self.assertEqual(sonuc[:, 0].tolist(), [0.0])

    def test_sinif_basina_nms(self):
        ciktilar = bos_ciktilar()
        # Aynı yerde iki kutu (komşu P3 hücreleri, IoU yüksek): biri Taşıt biri İnsan
        nesne_koy(ciktilar, 0, 1, 2, (2, 1, 2, 2), sinif=0, logit=3.0)
        nesne_koy(ciktilar, 0, 1, 3, (3, 1, 1, 2), sinif=1, logit=2.0)
        goruntu = np.zeros((GIRIS_Y, GIRIS_G, 3), dtype=np.uint8)
        self.assertEqual(len(sahte_beyaz(ciktilar, sinif_adlari=None).tespit_et(goruntu)), 2)   # sınıflar birbirini bastırmaz
        self.assertEqual(len(sahte_beyaz(ciktilar, sinif_adlari=None, sinif_bagimsiz=True).tespit_et(goruntu)), 1)
        # Aynı sınıftan iki örtüşen kutu: güveni düşük olan bastırılır
        nesne_koy(ciktilar, 0, 1, 3, (3, 1, 1, 2), sinif=0, logit=2.5)
        ciktilar[0][0, 4 * REG_MAX + 1, 1, 3] = -20.0
        sonuc = sahte_beyaz(ciktilar, sinif_adlari=None).tespit_et(goruntu)
        self.assertEqual(len(sonuc), 1)
        self.assertAlmostEqual(sonuc[0, 1], 1 / (1 + np.exp(-3.0)), places=5)

    def test_yanlis_bilgi_dosyasi_anlasilir_hata(self):
        ciktilar = bos_ciktilar(sinif_sayisi=3)   # model 3 sınıflı, bilgi dosyası 2 sınıf diyor
        with self.assertRaises(ValueError):
            sahte_beyaz(ciktilar).tespit_et(np.zeros((GIRIS_Y, GIRIS_G, 3), dtype=np.uint8))


def klasik_nms(kutular, guvenler, iou_esigi, en_cok):
    """Hızlandırılmadan önceki NMS (referans): her tutulan kutu kalan bütün adaylarla karşılaştırılır."""
    sira = np.argsort(-guvenler, kind="stable")
    alanlar = (kutular[:, 2] - kutular[:, 0]).clip(0) * (kutular[:, 3] - kutular[:, 1]).clip(0)
    kalan = []
    while sira.size and len(kalan) < en_cok:
        ilk, digerleri = sira[0], sira[1:]
        kalan.append(ilk)
        x1 = np.maximum(kutular[ilk, 0], kutular[digerleri, 0])
        y1 = np.maximum(kutular[ilk, 1], kutular[digerleri, 1])
        x2 = np.minimum(kutular[ilk, 2], kutular[digerleri, 2])
        y2 = np.minimum(kutular[ilk, 3], kutular[digerleri, 3])
        kesisim = (x2 - x1).clip(0) * (y2 - y1).clip(0)
        iou = kesisim / (alanlar[ilk] + alanlar[digerleri] - kesisim + 1e-9)
        sira = digerleri[iou <= iou_esigi]
    return np.asarray(kalan, dtype=np.int64)


class HizlandirmaEsdegerlikTesti(unittest.TestCase):
    """Kart için yapılan hızlandırmalar sonucu DEĞİŞTİRMEMELİ: eski yazımla bit bit aynı çıktı."""

    def test_blok_nms_klasik_ile_ayni(self):
        rastgele = np.random.default_rng(7)
        for deneme in range(60):
            aday = int(rastgele.choice([0, 1, 5, 50, 300, 1000, 3000]))
            merkez = rastgele.uniform(0, 640, (aday, 2)).astype(np.float32)
            if deneme % 3 == 0:  # kalabalık: adaylar birkaç nesnenin çevresine yığılmış (gerçek çıktı gibi)
                merkez = (rastgele.uniform(0, 640, (8, 2))[rastgele.integers(0, 8, aday)]
                          + rastgele.normal(0, 4, (aday, 2))).astype(np.float32)
            boy = rastgele.uniform(2, 120, (aday, 2)).astype(np.float32)
            kutular = np.concatenate([merkez - boy / 2, merkez + boy / 2], 1)
            guvenler = rastgele.uniform(0.001, 1, aday).astype(np.float32)
            if deneme % 4 == 0 and aday:  # eşit güvenler: sıralama kararlılığı da aynı olmalı
                guvenler = np.round(guvenler, 1)
            for esik, en_cok in ((0.7, 300), (0.45, 50), (0.0, 300)):
                beklenen = klasik_nms(kutular, guvenler, esik, en_cok)
                for blok in (1, 7, 256):
                    sonuc = nms(kutular, guvenler, esik, en_cok, blok)
                    self.assertTrue(np.array_equal(sonuc, beklenen), f"deneme {deneme}, aday {aday}, eşik {esik}, blok {blok}")

    def test_on_isleme_tensoru_eski_yolla_bit_bit_ayni(self):
        rastgele = np.random.default_rng(3)
        tespitci = sahte_beyaz(bos_ciktilar())
        for yukseklik, genislik in ((96, 160), (32, 64), (50, 333), (64, 20)):
            goruntu = rastgele.integers(0, 256, (yukseklik, genislik, 3), dtype=np.uint8)
            tuval, _ = beyaz_boyutlandir(goruntu, GIRIS_G, GIRIS_Y, 114)
            beklenen = tuval.transpose(2, 0, 1)[None].astype(np.float32) / np.float32(255.0)
            tensor, _, _ = tespitci.on_isle(goruntu)
            self.assertTrue(np.array_equal(tensor, beklenen))

    def test_hazir_tuvalde_onceki_kare_kalmaz(self):
        tuval = np.empty((GIRIS_Y, GIRIS_G, 3), dtype=np.uint8)
        beyaz_boyutlandir(np.full((32, 64, 3), 200, np.uint8), GIRIS_G, GIRIS_Y, 114, tuval)   # tuvali doldurur
        beyaz_boyutlandir(np.full((64, 32, 3), 50, np.uint8), GIRIS_G, GIRIS_Y, 114, tuval)    # dar görüntü: 16x32
        self.assertTrue((tuval[:, :16] == 50).all())
        self.assertTrue((tuval[:, 16:] == 114).all())


if __name__ == "__main__":
    unittest.main(verbosity=2)
