"""Bakimli-O1 birim ve bütünleştirme testleri (yalnızca Python standart kütüphanesi + numpy + onnxruntime)."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path

import numpy as np

SRC_DIZINI = Path(__file__).resolve().parent
TAKIM_DIZINI = SRC_DIZINI.parent
sys.path.insert(0, str(SRC_DIZINI))

from canli_panel import donusumlu_test_dosyalari, sunucu_baslat  # noqa: E402
from cikarim import TitresimSiniflandirici, softmax  # noqa: E402
from on_isleme import PENCERE_UZUNLUGU, SINIFLAR, sinyal_oku, spektrogram_olustur  # noqa: E402


class TestBakimliO1(unittest.TestCase):
    def test_spektrogram_sekil_ve_sonlu(self) -> None:
        rng = np.random.default_rng(0)
        sinyal = rng.normal(0.0, 0.2, size=PENCERE_UZUNLUGU).astype(np.float32)
        sp = spektrogram_olustur(sinyal, log_ort=0.35, log_std=0.47)
        self.assertEqual(sp.shape, (3, 64, 64))
        self.assertEqual(sp.dtype, np.float32)
        self.assertTrue(np.all(np.isfinite(sp)))

    def test_kisa_sinyal_doldurma(self) -> None:
        kisa = np.ones(500, dtype=np.float32)
        sp = spektrogram_olustur(kisa)
        self.assertEqual(sp.shape, (3, 64, 64))
        self.assertTrue(np.all(np.isfinite(sp)))

    def test_softmax_toplami(self) -> None:
        p = softmax(np.array([2.5, -1.0, 0.3, 4.1], dtype=np.float32))
        self.assertAlmostEqual(float(np.sum(p)), 1.0, places=5)
        self.assertEqual(int(np.argmax(p)), 3)

    def test_model_ve_tidl_dosyalari_tam(self) -> None:
        model_dizini = TAKIM_DIZINI / "model"
        for ad in (
            "vibranet2d.onnx",
            "model_bilgisi.json",
            "derleme_ozeti.json",
            "artifacts/allowedNode.txt",
            "artifacts/onnxrtMetaData.txt",
            "artifacts/subgraph_0_tidl_io_1.bin",
            "artifacts/subgraph_0_tidl_net.bin",
        ):
            yol = model_dizini / ad
            self.assertTrue(yol.is_file(), f"Eksik dosya: {yol}")

        ozet = json.loads((model_dizini / "derleme_ozeti.json").read_text(encoding="utf-8"))
        self.assertEqual(ozet["c7x_firmware_version"], "11_00_00_00")
        self.assertEqual(ozet["c7x_dugum_sayisi"], 13)
        self.assertEqual(ozet["cpu_dugum_sayisi"], 0)
        self.assertGreaterEqual(ozet["test_3hp_macro_f1_tidl_int8_sim"], 0.99)

    def test_cikarim_ve_test_seti_dogrulama(self) -> None:
        clf = TitresimSiniflandirici(TAKIM_DIZINI / "model", saglayici="cpu")
        ornek = TAKIM_DIZINI / "test-seti" / "ornekler" / "normal" / "normal_001.npy"
        sonuc = clf.tahmin_et(sinyal_oku(ornek))
        self.assertEqual(sonuc["sinif_adi"], "normal")
        self.assertGreater(sonuc["guven"], 0.8)
        self.assertIn(sonuc["sinif_adi"], SINIFLAR)

    def test_degerlendir_sonuc_json(self) -> None:
        with tempfile.TemporaryDirectory() as gecici:
            sonuc_yolu = Path(gecici) / "sonuc.json"
            r = subprocess.run(
                [
                    sys.executable,
                    str(SRC_DIZINI / "degerlendir.py"),
                    "--test-seti",
                    str(TAKIM_DIZINI / "test-seti"),
                    "--model-dizini",
                    str(TAKIM_DIZINI / "model"),
                    "--sonuc",
                    str(sonuc_yolu),
                    "--saglayici",
                    "cpu",
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("Macro-F1=", r.stdout)
            veri = json.loads(sonuc_yolu.read_text(encoding="utf-8"))
            self.assertEqual(veri["metrik_adi"], "Macro-F1")
            self.assertGreaterEqual(veri["metrik_degeri"], 0.99)
            self.assertEqual(veri["ornek_sayisi"], 400)
            self.assertGreater(veri["fps"], 0.0)

    def test_canli_panel_donusumlu_ve_http(self) -> None:
        sirali = donusumlu_test_dosyalari(TAKIM_DIZINI / "test-seti")
        self.assertEqual(len(sirali), 400)
        self.assertEqual([p.parent.name for p in sirali[:4]], list(SINIFLAR))

        kilit = threading.Lock()
        durum = {"sayac": 1, "sinif_adi": "normal", "etiket_tr": "Normal Çalışma", "guven": 0.99}
        sunucu = sunucu_baslat(0, kilit, durum)
        try:
            port = sunucu.server_address[1]
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/durum", timeout=3) as resp:
                self.assertEqual(resp.status, 200)
                js = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(js["sinif_adi"], "normal")
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=3) as resp:
                self.assertEqual(resp.status, 200)
                html = resp.read().decode("utf-8")
                self.assertIn("Bakimli-O1", html)
        finally:
            sunucu.shutdown()
            sunucu.server_close()


if __name__ == "__main__":
    unittest.main()
