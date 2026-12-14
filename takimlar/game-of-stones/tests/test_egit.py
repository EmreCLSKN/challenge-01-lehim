"""training/egit.py birim testleri (torch/onnx/onnxruntime olmadan çekirdek testler çalışır).

Çalıştırma:
    cd takimlar/game-of-stones && python3 -m unittest discover -s tests
"""
from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

TAKIM_DIZINI = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TAKIM_DIZINI / "training"))
sys.path.insert(0, str(TAKIM_DIZINI / "src"))

import egit  # noqa: E402
import model_kontrol as mk  # noqa: E402
import onisleme  # noqa: E402

SINIFLAR = ("pet", "cam", "metal", "kagit-karton")
ML_VAR = all(importlib.util.find_spec(m) is not None for m in ("torch", "torchvision", "onnx", "onnxruntime"))
_BILINEAR = getattr(Image, "Resampling", Image).BILINEAR


def _sentetik_gorsel(tohum: int) -> Image.Image:
    rng = np.random.default_rng(tohum)
    kaba = rng.integers(30, 225, size=(12, 16, 3), dtype=np.uint8)
    return Image.fromarray(kaba, mode="RGB").resize((256, 256), _BILINEAR)


def _kaydet(yol: Path, tohum: int) -> Path:
    yol.parent.mkdir(parents=True, exist_ok=True)
    _sentetik_gorsel(tohum).save(yol, format="JPEG", quality=92)
    return yol


class EgitCekirdekTesti(unittest.TestCase):
    def test_guvenli_yol_coz_kok_disini_reddeder(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            kok = Path(tmp).resolve()
            self.assertEqual(egit.guvenli_yol_coz("model/model.onnx", kok), kok / "model" / "model.onnx")
            with self.assertRaises(ValueError):
                egit.guvenli_yol_coz("../disari.onnx", kok)

    def test_sinif_eslemesi_sirayi_korur(self) -> None:
        siniflar, esleme = egit.sinif_eslemesi_oku(TAKIM_DIZINI / "test-seti" / "siniflar.txt")
        self.assertEqual(siniflar, list(SINIFLAR))
        self.assertEqual(esleme, {"pet": 0, "cam": 1, "metal": 2, "kagit-karton": 3})

    def test_k26_onisleme_birebir_ayni(self) -> None:
        ornek = next((TAKIM_DIZINI / "test-seti" / "goruntuler" / "pet").glob("*.jpg"))
        fark = egit.onisleme_uyumunu_dogrula(ornek)
        self.assertLessEqual(fark, 1e-6)
        self.assertTrue(np.allclose(egit.degerlendirme_tensoru(ornek), onisleme.yukle(ornek)[0], atol=1e-6))

    def test_ornekleri_ayir_test_sizintisini_engeller(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            kok = Path(tmp).resolve()
            havuz = kok / "trashnet_egitim"
            _kaydet(havuz / "pet" / "pet-tn0001_1.jpg", 1)
            _kaydet(havuz / "pet" / "pet-tn0002_1.jpg", 2)
            _kaydet(havuz / "cam" / "cam-tc0000_1.jpg", 3)

            train_l, val_l = egit.ornekleri_ayir(
                [havuz], list(SINIFLAR), val_idler={"pet-tn0002"}, test_idler={"pet-tc9999"}
            )
            self.assertEqual(len(train_l), 2)
            self.assertEqual([o.nesne_id for o in val_l], ["pet-tn0002"])

            with self.assertRaises(ValueError):
                egit.ornekleri_ayir(
                    [havuz], list(SINIFLAR), val_idler={"pet-tn0002"}, test_idler={"cam-tc0000"}
                )

    def test_ornek_agirliklari_saha_ve_sinifi_dengeler(self) -> None:
        ornekler = [
            egit.Ornek(Path(f"tn_{i}.jpg"), 0, "pet", "trashnet_egitim", f"pet-tn{i}") for i in range(40)
        ] + [
            egit.Ornek(Path(f"tc_{i}.jpg"), 0, "pet", "taco_ek_egitim", f"pet-tc{i}") for i in range(10)
        ]
        agirlik = egit.ornek_agirliklari_hesapla(ornekler, saha_orani=0.35)
        self.assertEqual(len(agirlik), 50)
        # Saha (TACO) örnekleri tekil olarak daha yüksek ağırlık almalı
        self.assertGreater(agirlik[-1], agirlik[0])

    def test_makro_f1_ve_dogruluk(self) -> None:
        gercek = np.array([0, 0, 1, 1, 2, 2, 3, 3])
        tahmin = np.array([0, 0, 1, 1, 2, 2, 3, 3])
        acc, f1, sinif_dog = egit.makro_f1_ve_dogruluk(gercek, tahmin, 4)
        self.assertAlmostEqual(acc, 1.0)
        self.assertAlmostEqual(f1, 1.0)
        self.assertEqual(sinif_dog, {0: 1.0, 1: 1.0, 2: 1.0, 3: 1.0})


@unittest.skipUnless(ML_VAR, "torch, torchvision, onnx ve onnxruntime kurulu değil")
class EgitOnnxIhracTesti(unittest.TestCase):
    def test_mobilenetv2_onnx_ihrac_sozlesmeden_gecer(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            kok = Path(tmp).resolve()
            model = egit.mobilenetv2_olustur(sinif_sayisi=4, dropout=0.2, on_egitimli=False)
            ornek = _kaydet(kok / "ornek.jpg", 42)
            onnx_yolu = kok / "model.onnx"

            bilgi = egit.onnx_ihrac_ve_dogrula(model, onnx_yolu, [ornek])
            self.assertEqual(bilgi["opset"], 13)
            self.assertLess(bilgi["pytorch_onnx_max_fark"], 1e-3)
            self.assertNotIn("Softmax", bilgi["dugum_turleri"])
            self.assertNotIn("LogSoftmax", bilgi["dugum_turleri"])

            # src/model_kontrol.py grafik ve giriş/çıkış sözleşmesi
            grafik = mk.grafik_denetle(onnx_yolu)
            self.assertEqual([b.seviye for b in grafik], [mk.TAMAM, mk.TAMAM])

            # Gerçek kilitli test setiyle k2 kimlik okuma
            rapor_yolu = kok / "rapor.json"
            rapor_yolu.write_text(
                json.dumps({"val_nesne_kimlikleri": ["pet-1"], "kilitli_test_nesne_kimlikleri": ["cam-1"]}),
                encoding="utf-8",
            )
            val_id, test_id = egit.k2_kimlikleri_oku(rapor_yolu)
            self.assertEqual(val_id, {"pet-1"})
            self.assertEqual(test_id, {"cam-1"})

    def test_repodaki_model_onnx_sozlesmeden_gecer(self) -> None:
        model_yolu = TAKIM_DIZINI / "model" / "model.onnx"
        self.assertTrue(model_yolu.is_file(), "model/model.onnx eksik (G-26 çıktısı)")
        self.assertLess(model_yolu.stat().st_size, 50 * 1024 * 1024)
        bulgular = mk.denetle(
            model_yolu=model_yolu,
            siniflar_yolu=TAKIM_DIZINI / "test-seti" / "siniflar.txt",
            esik_yolu=TAKIM_DIZINI / "model" / "esik.json",
            test_seti=TAKIM_DIZINI / "test-seti",
            artifacts=TAKIM_DIZINI / "model" / "artifacts",
            ornek=5,
        )
        hatalar = [b for b in bulgular if b.seviye == mk.HATA]
        self.assertEqual(hatalar, [], f"model_kontrol hataları: {hatalar}")


if __name__ == "__main__":
    unittest.main()
