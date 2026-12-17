"""training/tidl_derle.py birim testleri (TI TIDL SDK olmadan çalışır).

Çalıştırma:
    cd takimlar/game-of-stones && python3 -m unittest discover -s tests
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image

TAKIM_DIZINI = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TAKIM_DIZINI / "training"))

import tidl_derle as td  # noqa: E402


def _bos_gorsel(yol: Path) -> Path:
    yol.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (32, 32), color=(120, 140, 160)).save(yol, format="JPEG")
    return yol


class TidlDerleTesti(unittest.TestCase):
    def test_guvenli_yol_coz_kok_disini_reddeder(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            kok = Path(tmp).resolve()
            self.assertEqual(td.guvenli_yol_coz("model/artifacts", kok), kok / "model" / "artifacts")
            with self.assertRaises(ValueError):
                td.guvenli_yol_coz("../disari", kok)

    def test_kalibrasyon_gorsellerini_dengeli_secer_ve_sizintiyi_eler(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            kok = Path(tmp).resolve()
            for sinif in ("pet", "cam", "metal", "kagit-karton"):
                for i in range(6):
                    _bos_gorsel(kok / sinif / f"{sinif}-obj{i:02d}_1.jpg")
            _bos_gorsel(kok / "pet" / "pet-val01_1.jpg")
            _bos_gorsel(kok / "cam" / "cam-test01_1.jpg")

            secilen = td.kalibrasyon_gorsellerini_sec(
                kok, kare_sayisi=8, haric_kimlikler={"pet-val01", "cam-test01"}
            )
            self.assertEqual(len(secilen), 8)
            adlar = {p.name for p in secilen}
            self.assertNotIn("pet-val01_1.jpg", adlar)
            self.assertNotIn("cam-test01_1.jpg", adlar)
            sinif_sayimi = {}
            for p in secilen:
                sinif_sayimi[p.parent.name] = sinif_sayimi.get(p.parent.name, 0) + 1
            self.assertEqual(sinif_sayimi, {"pet": 2, "cam": 2, "metal": 2, "kagit-karton": 2})

    def test_derleme_secenekleri_olustur(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            art = Path(tmp) / "artifacts"
            sec = td.derleme_secenekleri_olustur(
                tidl_tools_path="/opt/tidl_tools",
                artifacts_dizini=art,
                kare_sayisi=40,
                kalibrasyon_iterasyonu=50,
                tensor_bits=8,
                accuracy_level=1,
                hassas_katmanlar="katman_a , katman_b ",
            )
            self.assertEqual(sec["tensor_bits"], 8)
            self.assertEqual(sec["accuracy_level"], 1)
            self.assertEqual(sec["advanced_options:calibration_frames"], 40)
            self.assertEqual(sec["advanced_options:output_feature_16bit_names_list"], "katman_a,katman_b")
            with self.assertRaises(ValueError):
                td.derleme_secenekleri_olustur("", art, 40)
            with self.assertRaises(ValueError):
                td.derleme_secenekleri_olustur("/opt/tidl", art, 40, tensor_bits=4)

    def test_temp_dir_temizle_ve_eserleri_dogrula(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            art = Path(tmp) / "artifacts"
            (art / "tempDir").mkdir(parents=True)
            (art / "tempDir" / "gecici.bin").write_bytes(b"123")
            (art / "42_tidl_net.bin").write_bytes(b"net")
            (art / "42_tidl_io_1.bin").write_bytes(b"io")
            (art / "allowedNode.txt").write_text("1", encoding="utf-8")

            with self.assertRaises(ValueError):
                td.eserleri_dogrula(art)

            self.assertTrue(td.temp_dir_temizle(art))
            self.assertFalse(td.temp_dir_temizle(art))
            ozet = td.eserleri_dogrula(art)
            self.assertEqual(ozet["subgraph_sayisi"], 1)
            self.assertEqual(ozet["io_dosya_sayisi"], 1)
            self.assertTrue(ozet["temp_dir_temiz"])
            self.assertEqual(ozet["elli_mb_ustunde"], [])

    def test_haric_kimlikleri_yukle(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rapor = Path(tmp) / "bolme_raporu.json"
            rapor.write_text(
                json.dumps({"val_nesne_kimlikleri": ["pet-1"], "kilitli_test_nesne_kimlikleri": ["cam-2"]}),
                encoding="utf-8",
            )
            self.assertEqual(td.haric_kimlikleri_yukle(rapor), {"pet-1", "cam-2"})
            bozuk = Path(tmp) / "bozuk.json"
            bozuk.write_text(json.dumps({"val_nesne_kimlikleri": ["pet-1"]}), encoding="utf-8")
            with self.assertRaises(ValueError):
                td.haric_kimlikleri_yukle(bozuk)

    def test_tidl_tools_yokken_mevcut_artifacts_silinmez_ve_cwd_reddedilir(self) -> None:
        sahte_ort = type(
            "SahteOrt",
            (),
            {"get_available_providers": staticmethod(lambda: ["TIDLCompilationProvider", "CPUExecutionProvider"])},
        )
        with tempfile.TemporaryDirectory() as tmp:
            kok = Path(tmp).resolve()
            model = kok / "model.onnx"
            model.write_bytes(b"onnx")
            kal = kok / "kal"
            _bos_gorsel(kal / "pet" / "pet-1_1.jpg")
            art = kok / "art"
            art.mkdir()
            korunan = art / "eski.bin"
            korunan.write_bytes(b"koru")
            with mock.patch.dict(sys.modules, {"onnxruntime": sahte_ort}):
                with mock.patch.dict(os.environ, {"TIDL_TOOLS_PATH": ""}, clear=False):
                    with self.assertRaises(ValueError):
                        td.tidl_derle(model, kal, art, kare_sayisi=1)
                    self.assertTrue(korunan.is_file())
                    with mock.patch("pathlib.Path.cwd", return_value=kok):
                        with self.assertRaises(ValueError):
                            td.tidl_derle(model, kal, kok, kare_sayisi=1)

    def test_goreli_yol_ve_sessiz_cpu_dususu_engeli(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            kok = Path(tmp).resolve()
            ic = kok / "model" / "model.onnx"
            self.assertEqual(td._goreli_yol(ic, kok), "model/model.onnx")
            self.assertEqual(td._goreli_yol(Path("/baska/yer/model.onnx"), kok), "model.onnx")

            sahte_oturum = type("S", (), {"get_providers": lambda self: ["CPUExecutionProvider"]})()
            sahte_ort = type(
                "SahteOrt",
                (),
                {
                    "get_available_providers": staticmethod(lambda: ["TIDLExecutionProvider", "CPUExecutionProvider"]),
                    "InferenceSession": staticmethod(lambda *a, **k: sahte_oturum),
                },
            )
            kal = kok / "val"
            _bos_gorsel(kal / "pet" / "pet-1_1.jpg")
            with mock.patch.dict(sys.modules, {"onnxruntime": sahte_ort}):
                with self.assertRaises(RuntimeError):
                    td.host_emulasyon_karsilastir(ic, kok / "art", kal)

    def test_rapor_derlenen_modelin_ozetini_icerir(self) -> None:
        # G-37: model_kontrol.py artifacts_uyumu, artifacts'in hangi model.onnx'ten derlendiğini buradan bilir.
        with tempfile.TemporaryDirectory() as tmp:
            kok = Path(tmp).resolve()
            model = kok / "model.onnx"
            model.write_bytes(b"onnx-icerik")
            kal = kok / "kal"
            _bos_gorsel(kal / "pet" / "pet-1_1.jpg")
            girdi = type("G", (), {"name": "input"})()
            oturum = type("O", (), {"get_inputs": lambda self: [girdi], "run": lambda self, *a, **k: None})()
            sahte_ort = type("SahteOrt", (), {
                "get_available_providers": staticmethod(lambda: ["TIDLCompilationProvider", "CPUExecutionProvider"]),
                "InferenceSession": staticmethod(lambda *a, **k: oturum),
            })
            with mock.patch.dict(sys.modules, {"onnxruntime": sahte_ort}), \
                    mock.patch.object(td, "gecici_shape_inference_kopyala", side_effect=lambda m, _d: m), \
                    mock.patch.dict(os.environ, {"TIDL_TOOLS_PATH": "/opt/tidl"}):
                rapor = td.tidl_derle(model, kal, kok / "art", kare_sayisi=1)
        self.assertEqual(rapor["model_sha256"], hashlib.sha256(b"onnx-icerik").hexdigest())

    def test_tidl_provider_yoksa_acik_hata_verir(self) -> None:
        sahte_ort = type("SahteOrt", (), {"get_available_providers": staticmethod(lambda: ["CPUExecutionProvider"])})
        with tempfile.TemporaryDirectory() as tmp:
            kok = Path(tmp)
            model = kok / "model.onnx"
            model.write_bytes(b"onnx")
            kal = kok / "kal"
            _bos_gorsel(kal / "pet" / "pet-1_1.jpg")
            with mock.patch.dict(sys.modules, {"onnxruntime": sahte_ort}):
                with mock.patch.dict(os.environ, {"TIDL_TOOLS_PATH": "/opt/tidl"}):
                    with self.assertRaises(RuntimeError):
                        td.tidl_derle(model, kal, kok / "art", kare_sayisi=1)

    def test_yalnizca_dogrula_stdin_yol_guvenligini_denetler(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            kok = Path(tmp).resolve()
            ap = td._arguman_ayristirici()
            a = ap.parse_args(["--yalnizca-dogrula"])
            disari_json = json.dumps({"model": "../disari.onnx", "artifacts": "art", "dogrulama_dizini": "val"})
            with mock.patch("sys.stdin", new=type("S", (), {"read": lambda self: disari_json})()):
                with self.assertRaises(ValueError):
                    td._yalnizca_dogrula_calistir(a, kok, ap)


if __name__ == "__main__":
    unittest.main()
