"""training/guvenilirlik_ciz.py birim testleri (ek paket gerektirmez).

Çalıştırma:
    cd takimlar/game-of-stones && python3 -m unittest discover -s tests
"""
from __future__ import annotations

import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image

TAKIM_DIZINI = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TAKIM_DIZINI / "training"))

import guvenilirlik_ciz as gc  # noqa: E402


def _ornek_rapor() -> dict:
    return {
        "gorev": "G-27",
        "kaynak": "onnx_fp32_val",
        "val_ornek_sayisi": 100,
        "sicaklik_olcekleme": {
            "T_once": 1.0,
            "T_kalibre": 0.75,
            "nll_once": 0.25,
            "nll_sonra": 0.21,
            "ece_once": 0.05,
            "ece_sonra": 0.025,
        },
        "enerji_esigi": {
            "kapsam_hedefi": 0.9,
            "esik": -1.0,
            "val_tum_dogruluk": 0.93,
            "val_kapsam": 0.90,
            "val_emin_degilim_orani": 0.10,
            "val_secici_dogruluk": 0.96,
            "hata_ayirma_auroc": 0.86,
            "aurc": 0.013,
        },
        "guvenilirlik_kutulari_once": [
            {"alt": 0.5, "ust": 0.6, "adet": 10, "ort_guven": 0.55, "dogruluk": 0.70},
            {"alt": 0.9, "ust": 1.0, "adet": 90, "ort_guven": 0.96, "dogruluk": 0.98},
        ],
        "guvenilirlik_kutulari_sonra": [
            {"alt": 0.5, "ust": 0.6, "adet": 10, "ort_guven": 0.56, "dogruluk": 0.65},
            {"alt": 0.9, "ust": 1.0, "adet": 90, "ort_guven": 0.98, "dogruluk": 0.98},
        ],
        "risk_kapsam_egrisi": [
            {"hedef_kapsam": 0.5, "gercek_kapsam": 0.50, "kabul_adedi": 50, "esik": -2.3, "secici_dogruluk": 0.99, "risk": 0.01},
            {"hedef_kapsam": 0.9, "gercek_kapsam": 0.90, "kabul_adedi": 90, "esik": -1.0, "secici_dogruluk": 0.96, "risk": 0.04},
            {"hedef_kapsam": 1.0, "gercek_kapsam": 1.00, "kabul_adedi": 100, "esik": 0.2, "secici_dogruluk": 0.93, "risk": 0.07},
        ],
    }


class GuvenilirlikCizTesti(unittest.TestCase):
    def test_guvenli_yol_coz_kok_disini_reddeder(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            kok = Path(tmp).resolve()
            self.assertEqual(gc.guvenilirlik_grafigi_ciz(_ornek_rapor(), kok / "out.png"), kok / "out.png")
            with self.assertRaises(ValueError):
                gc.guvenli_yol_coz("../disari.png", kok)

    def test_gercek_kalibrasyon_raporundan_png_uretir(self) -> None:
        rapor_yolu = TAKIM_DIZINI / "docs" / "kalibrasyon_raporu.json"
        rapor = json.loads(rapor_yolu.read_text(encoding="utf-8"))
        self.assertIn("O1 TIDL 16-bit", gc._dipnot_sec(rapor))
        with tempfile.TemporaryDirectory() as tmp:
            cikti = Path(tmp) / "guvenilirlik_egrisi.png"
            gc.guvenilirlik_grafigi_ciz(rapor, cikti)
            self.assertTrue(cikti.is_file())
            self.assertGreater(cikti.stat().st_size, 10_000)
            with Image.open(cikti) as img:
                self.assertEqual(img.size, (gc.GENISLIK, gc.YUKSEKLIK))
                self.assertEqual(img.format, "PNG")

    def test_eksik_anahtar_hata_verir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                gc.guvenilirlik_grafigi_ciz({"gorev": "G-27"}, Path(tmp) / "bos.png")

    def test_pillow_9_resampling_olmadan_cizer(self) -> None:
        # Ubuntu 22.04 sistem Pillow 9.0.1'de Image.Resampling (9.1+) bulunmaz.
        sahte_image = types.SimpleNamespace(new=Image.new)
        self.assertEqual(gc._LANCZOS, getattr(Image, "Resampling", Image).LANCZOS)
        with tempfile.TemporaryDirectory() as tmp:
            cikti = Path(tmp) / "pillow9.png"
            with mock.patch.object(gc, "Image", sahte_image):
                gc.guvenilirlik_grafigi_ciz(_ornek_rapor(), cikti)
            self.assertTrue(cikti.is_file())


if __name__ == "__main__":
    unittest.main()
