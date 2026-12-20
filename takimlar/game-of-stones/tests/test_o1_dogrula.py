"""training/o1_dogrula.py birim testleri (TI TIDL SDK olmadan çalışır).

Çalıştırma:
    cd takimlar/game-of-stones && python3 -m unittest discover -s tests
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

TAKIM_DIZINI = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TAKIM_DIZINI / "training"))

import kalibre  # noqa: E402
import o1_dogrula as od  # noqa: E402


def _bos_gorsel(yol: Path) -> Path:
    yol.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (32, 32), color=(90, 110, 130)).save(yol, format="JPEG")
    return yol


class O1DogrulaTesti(unittest.TestCase):
    def test_guvenli_yol_coz_kok_disini_reddeder(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            kok = Path(tmp).resolve()
            self.assertEqual(od.guvenli_yol_coz("test-seti/goruntuler", kok), kok / "test-seti" / "goruntuler")
            with self.assertRaises(ValueError):
                od.guvenli_yol_coz("../disari", kok)

    def test_ornekleri_topla_val_filtreler_ve_test_sizintisini_yakalar(self) -> None:
        siniflar = ["pet", "cam", "metal", "kagit-karton"]
        with tempfile.TemporaryDirectory() as tmp:
            kok = Path(tmp).resolve()
            _bos_gorsel(kok / "pet" / "pet-tr1_1.jpg")
            _bos_gorsel(kok / "pet" / "pet-val1_1.jpg")
            _bos_gorsel(kok / "cam" / "cam-val2_1.jpg")

            val = od.ornekleri_topla(kok, siniflar, val_idler={"pet-val1", "cam-val2"}, test_idler={"pet-ts1"})
            self.assertEqual([(idx, nid) for _, idx, nid in val], [(0, "pet-val1"), (1, "cam-val2")])

            _bos_gorsel(kok / "metal" / "metal-ts1_1.jpg")
            with self.assertRaises(ValueError):
                od.ornekleri_topla(kok, siniflar, val_idler={"pet-val1"}, test_idler={"metal-ts1"})

    def test_metrik_ozetle_ve_markdown_tablo(self) -> None:
        siniflar = ["pet", "cam", "metal", "kagit-karton"]
        gercek = np.array([0, 1, 2, 3])
        logit_cpu = np.array(
            [
                [5.0, 0.0, 0.0, 0.0],
                [0.0, 5.0, 0.0, 0.0],
                [0.0, 0.0, 5.0, 0.0],
                [0.0, 0.0, 0.0, 5.0],
            ]
        )
        logit_tidl = np.array(
            [
                [4.8, 0.1, 0.0, 0.0],
                [0.0, 4.9, 0.1, 0.0],
                [0.0, 0.0, 4.7, 0.2],
                [4.0, 0.0, 0.0, 1.0],
            ]
        )
        sure_cpu = np.array([40.0, 40.0, 40.0, 40.0])
        sure_tidl = np.array([10.0, 10.0, 10.0, 10.0])

        ozet = od.metrik_ozetle(gercek, logit_cpu, sure_cpu, logit_tidl, sure_tidl, siniflar)
        self.assertEqual(ozet["ornek_sayisi"], 4)
        self.assertAlmostEqual(ozet["cpu"]["dogruluk"], 1.0)
        self.assertAlmostEqual(ozet["tidl"]["dogruluk"], 0.75)
        self.assertAlmostEqual(ozet["karsilastirma"]["dogruluk_farki"], 0.25)
        self.assertAlmostEqual(ozet["karsilastirma"]["hizlanma_kati"], 4.0)
        self.assertAlmostEqual(ozet["karsilastirma"]["top1_uyum_orani"], 0.75)

        md = od.markdown_tablo_olustur(ozet)
        self.assertIn("CPU (`CPUExecutionProvider`)", md)
        self.assertIn("TIDL (`TIDLExecutionProvider`)", md)
        self.assertIn("4.0x", md)

    def test_val_logit_kaydet_kalibre_npz_yukle_ile_tam_uyumlu(self) -> None:
        siniflar = ["pet", "cam", "metal", "kagit-karton"]
        with tempfile.TemporaryDirectory() as tmp:
            kok = Path(tmp).resolve()
            npz_yolu = kok / "val_logitler.npz"
            rapor_yolu = kok / "bolme_raporu.json"
            rapor_yolu.write_text(
                json.dumps({"val_nesne_kimlikleri": ["pet-v1", "cam-v2"], "kilitli_test_nesne_kimlikleri": ["pet-t9"]}),
                encoding="utf-8",
            )
            logitler = np.array([[3.0, 0.1, 0.0, -1.0], [-0.5, 2.5, 0.1, 0.0]], dtype=np.float64)
            gercek = np.array([0, 1], dtype=int)
            od.val_logit_kaydet(npz_yolu, logitler, gercek, siniflar, ["pet-v1", "cam-v2"])

            l_ok, g_ok, s_ok, kaynak = kalibre._npz_logit_yukle(npz_yolu, rapor_yolu)
            self.assertEqual(kaynak, "val_logit_npz")
            self.assertEqual(s_ok, siniflar)
            self.assertTrue(np.allclose(l_ok, logitler))
            self.assertTrue(np.array_equal(g_ok, gercek))
            with np.load(npz_yolu, allow_pickle=False) as ham:
                self.assertEqual(str(ham["saglayici"]), "TIDLExecutionProvider")

    def test_coklu_dizin_ornekleri_birlestirir(self) -> None:
        siniflar = ["pet", "cam", "metal", "kagit-karton"]
        with tempfile.TemporaryDirectory() as tmp:
            kok = Path(tmp).resolve()
            d1, d2 = kok / "trashnet_egitim", kok / "taco_ek_egitim"
            _bos_gorsel(d1 / "pet" / "pet-tn1_1.jpg")
            _bos_gorsel(d2 / "cam" / "cam-tc2_1.jpg")
            sonuc = od.ornekleri_topla([d1, d2], siniflar, val_idler={"pet-tn1", "cam-tc2"}, test_idler=set())
            self.assertEqual([(idx, nid) for _, idx, nid in sonuc], [(0, "pet-tn1"), (1, "cam-tc2")])

    def test_tidl_yokken_cpu_izin_olmadan_hata_verir_ve_k12_korumasi(self) -> None:
        sahte_ort = type("SahteOrt", (), {"get_available_providers": staticmethod(lambda: ["CPUExecutionProvider"]), "__version__": "1.15.0"})
        with tempfile.TemporaryDirectory() as tmp:
            kok = Path(tmp).resolve()
            (kok / "siniflar.txt").write_text("pet\ncam\nmetal\nkagit-karton\n", encoding="utf-8")
            (kok / "model.onnx").write_bytes(b"onnx")
            _bos_gorsel(kok / "gorsel" / "pet" / "pet-1_1.jpg")
            with mock.patch("pathlib.Path.cwd", return_value=kok):
                with mock.patch.dict(sys.modules, {"onnxruntime": sahte_ort}):
                    with self.assertRaises(RuntimeError):
                        od.main(["--dizin", "gorsel", "--siniflar", "siniflar.txt", "--model", "model.onnx"])
                    with self.assertRaises(ValueError):
                        od.main(
                            [
                                "--dizin",
                                "gorsel",
                                "--siniflar",
                                "siniflar.txt",
                                "--model",
                                "model.onnx",
                                "--val-logit-cikti",
                                "cikti.npz",
                            ]
                        )


if __name__ == "__main__":
    unittest.main()
