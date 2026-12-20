#!/usr/bin/env python3
"""Wasteye otomatik doğrulama ve birim testleri.

Çalıştırma (takım klasöründen):
    python3 -m unittest discover -s tests -v

Yalnızca Python standart kütüphanesi + NumPy + Pillow ile her ortamda (PC veya O1) çalışır;
OpenCV (cv2) kuruluysa göz analizi (bolmeler.py) testleri de otomatik çalışır.
"""
from __future__ import annotations

import json
import math
import re
import struct
import sys
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

TAKIM_DIZINI = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TAKIM_DIZINI / "src"))

import emisyon  # noqa: E402

try:
    import cv2  # noqa: F401
    import bolmeler  # noqa: E402
    CV2_VAR = True
except Exception:
    CV2_VAR = False


class TestEmisyon(unittest.TestCase):
    def test_bos_goz_sifir(self):
        self.assertEqual(emisyon.katsayi("Boş göz"), 0.0)
        sonuc = emisyon.artik_hesabi(0.5, "Boş göz", 0.0)
        self.assertEqual(sonuc["gram"], 0.0)
        self.assertEqual(sonuc["co2e_g"], 0.0)

    def test_tum_tarif_malzemeleri_tanimli(self):
        for yemek, icerik in emisyon.TARIFLER.items():
            for ham_madde, oran in icerik.items():
                self.assertIn(ham_madde, emisyon.HAM, f"{yemek}: tanımsız ham madde {ham_madde}")
                self.assertGreater(oran, 0.0)

    def test_etli_yemek_corbadan_yuksek_co2e(self):
        self.assertGreater(emisyon.katsayi("Etli türlü"), emisyon.katsayi("Mercimek çorbası") * 20)
        self.assertGreater(emisyon.katsayi("Köfte"), emisyon.katsayi("Pirinç pilavı") * 10)

    def test_artik_hesabi_sinirlar(self):
        sifir = emisyon.artik_hesabi(0.0, "Pirinç pilavı", 200.0)
        self.assertEqual(sifir["kalan_yuzde"], 0.0)
        self.assertEqual(sifir["gram"], 0.0)

        tasan = emisyon.artik_hesabi(1.2, "Pirinç pilavı", 200.0, dolu_kaplama=0.85)
        self.assertAlmostEqual(tasan["kalan_yuzde"], 100.0)
        self.assertAlmostEqual(tasan["gram"], 200.0)
        self.assertAlmostEqual(tasan["co2e_g"], 200.0 * emisyon.katsayi("Pirinç pilavı"))


class TestModelVeTIDL(unittest.TestCase):
    def test_onnx_ve_bilgi_tutarli(self):
        bilgi = json.loads((TAKIM_DIZINI / "model" / "model_bilgisi.json").read_text(encoding="utf-8"))
        onnx_yolu = TAKIM_DIZINI / "model" / bilgi["onnx"]
        self.assertTrue(onnx_yolu.is_file())
        self.assertGreater(onnx_yolu.stat().st_size, 1_000_000)
        self.assertEqual(bilgi["girdi"]["genislik"], 512)
        self.assertEqual(bilgi["girdi"]["yukseklik"], 288)
        self.assertEqual(bilgi["siniflar"], ["arka_plan", "tepsi", "yemek"])

    def test_tidl_firmware_basligi_ve_c7x_orani(self):
        derleme = json.loads((TAKIM_DIZINI / "model" / "derleme.json").read_text(encoding="utf-8"))
        self.assertTrue(derleme["basarili"])
        self.assertEqual(derleme["c7x_dugum"], 118)
        self.assertEqual(derleme["cpu_dugum"], 0)
        self.assertEqual(derleme["alt_grafik"], 1)
        self.assertEqual(derleme["tidl_net_baslik"], "0x20250429")

        net_yolu = TAKIM_DIZINI / "model" / "artifacts" / "subgraph_0_tidl_net.bin"
        self.assertTrue(net_yolu.is_file())
        baslik = hex(struct.unpack("<I", net_yolu.read_bytes()[:4])[0])
        self.assertEqual(baslik, "0x20250429")

    def test_tidl_meta_sabit_pc_yolu_icermez(self):
        meta = (TAKIM_DIZINI / "model" / "artifacts" / "onnxrtMetaData.txt").read_text(encoding="utf-8")
        self.assertIn("numGraphNodes=118", meta)
        self.assertNotIn("/home/", meta)
        self.assertNotIn("C:\\", meta)


class TestTestSetiVeGizlilik(unittest.TestCase):
    def test_siniflar_ve_mit_notu(self):
        siniflar = [s.strip() for s in (TAKIM_DIZINI / "test-seti" / "siniflar.txt").read_text(encoding="utf-8").splitlines() if s.strip()]
        self.assertEqual(siniflar, ["arka_plan", "tepsi", "yemek"])
        readme = (TAKIM_DIZINI / "test-seti" / "README.md").read_text(encoding="utf-8")
        self.assertIn("MIT", readme)

    def test_37_goruntu_maske_eslesmesi_ve_exif_temizligi(self):
        ts = TAKIM_DIZINI / "test-seti"
        goruntuler = sorted((ts / "goruntuler").glob("*.jpg"))
        maskeler = sorted((ts / "maskeler").glob("*.png"))
        self.assertEqual(len(goruntuler), 37)
        self.assertEqual(len(maskeler), 37)

        for gp in goruntuler:
            mp = ts / "maskeler" / (gp.stem + ".png")
            self.assertTrue(mp.is_file(), f"Eksik maske: {mp.name}")
            with Image.open(gp) as im, Image.open(mp) as mk:
                self.assertEqual(len(im.getexif()), 0, f"EXIF bulundu: {gp.name}")
                self.assertEqual(mk.mode, "L", f"Tek kanal 8-bit değil: {mp.name}")
                self.assertEqual(im.size, mk.size, f"Boyut uyuşmazlığı: {gp.name}")
                uniq = set(np.unique(np.asarray(mk)).tolist())
                self.assertTrue(uniq.issubset({0, 1, 2, 255}), f"Geçersiz sınıf {uniq}: {mp.name}")


class TestSonucSemasiVeArayuz(unittest.TestCase):
    def test_kayitli_sonuc_json_semasi(self):
        for ad in ("sonuc_kart_v3.json", "sonuc_cpu_v3.json"):
            veri = json.loads((TAKIM_DIZINI / "docs" / ad).read_text(encoding="utf-8"))
            self.assertEqual(veri["metrik_adi"], "mIoU")
            self.assertTrue(0.75 < veri["metrik_degeri"] < 0.90)
            self.assertEqual(veri["ornek_sayisi"], 37)
            for k in ("fps", "gecikme_ort_ms", "gecikme_p95_ms"):
                self.assertTrue(isinstance(veri[k], (int, float)) and math.isfinite(veri[k]))
            self.assertIn("kalan_oran_mae", veri["ek_metrikler"])

    def test_arayuz_internetsiz_ve_marka_dogru(self):
        html = (TAKIM_DIZINI / "src" / "arayuz.html").read_text(encoding="utf-8")
        self.assertNotIn("Wasteeye", html)
        self.assertNotIn("Waste<span>eye", html)
        self.assertIn("Wast<span>eye</span>", html)
        self.assertIsNone(re.search(r"https?://", html), "Arayüz internetsiz olmalı, dış URL içeremez")
        for uc in ("/durum", "/menu", "/akis.mjpg", "/rapor.csv", "/bos-zemin", "/bos-tepsi"):
            self.assertIn(uc, html)


class TestDonanimSTL(unittest.TestCase):
    def test_stl_dosyalari_gecerli_ikili_ve_boyut_sinirinda(self):
        donanim = TAKIM_DIZINI / "donanim"
        beklenen = [
            "Wasteye_kutu_taban.stl",
            "Wasteye_kutu_kapak.stl",
            "Wasteye_kamera_kolu_ve_buzzer.stl",
            "Wasteye_tam_duzenek.stl",
        ]
        for ad in beklenen:
            yol = donanim / ad
            self.assertTrue(yol.is_file(), f"Eksik STL: {ad}")
            veri = yol.read_bytes()
            self.assertLess(len(veri), 50 * 1024 * 1024)
            ntri = struct.unpack("<I", veri[80:84])[0]
            self.assertEqual(len(veri), 84 + ntri * 50, f"Geçersiz ikili STL boyutu: {ad}")
            self.assertGreater(ntri, 500, f"Çok az üçgen: {ad}")


@unittest.skipUnless(CV2_VAR, "OpenCV (cv2) kurulu değil")
class TestBolmeler(unittest.TestCase):
    def test_sentetik_tepsi_dort_goz_tespiti(self):
        # 128x72 maske içinde dikdörtgen tepsi + sağ alt gözde yemek
        maske = np.zeros((72, 128), dtype=np.uint8)
        maske[10:62, 24:104] = 1  # tepsi
        maske[34:54, 62:96] = 2   # yemek bölgesi
        ga = bolmeler.GozAnalizi()
        sonuc = ga.analiz(maske)
        self.assertIsNotNone(sonuc)
        cokgenler, oranlar = sonuc
        self.assertEqual(len(cokgenler), 5)
        self.assertEqual(len(oranlar), 5)
        self.assertGreater(max(oranlar[:-1]), 0.15)


if __name__ == "__main__":
    unittest.main()
