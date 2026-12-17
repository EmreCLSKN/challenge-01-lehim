"""src/degerlendir.py ve src/karar.py NaN fail-closed güvenlik testleri (Issue #36).

Çekirdek testler yalnızca standart kütüphane + numpy + Pillow ile (onnxruntime olmadan)
çalışır ve üretilen sonuc.json dosyasını olcum/calistir.py:sonucu_dogrula() ile doğrular.
İsteğe bağlı alt süreç testi onnx ve onnxruntime kuruluysa sahte ONNX modeliyle çalışır.

Çalıştırma (takım klasöründen):
    python3 -m unittest discover -s tests
"""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
from PIL import Image

TEST_DIZINI = Path(__file__).resolve().parent
TAKIM_DIZINI = TEST_DIZINI.parent
REPO_KOKU = TAKIM_DIZINI.parent.parent
DEGERLENDIR_PY = TAKIM_DIZINI / "src" / "degerlendir.py"

sys.path.insert(0, str(TAKIM_DIZINI / "src"))
sys.path.insert(0, str(REPO_KOKU / "olcum"))
sys.path.insert(0, str(TEST_DIZINI))

import calistir  # noqa: E402
import degerlendir  # noqa: E402
import karar  # noqa: E402
from test_canli_onnx import sahte_model_yaz  # noqa: E402

EKSIK_ONNX_PAKETLER = [ad for ad in ("onnx", "onnxruntime") if importlib.util.find_spec(ad) is None]
ONNX_VAR = not EKSIK_ONNX_PAKETLER

KAGIT_SINIF = "kagit-karton"
SINIFLAR = ("pet", "cam", "metal", KAGIT_SINIF)
TEST_SETI_AD = "test-seti"
GORUNTULER_AD = "goruntuler"
SONUC_JSON = "sonuc.json"
AYRINTI_JSON = "ayrinti.json"
MODEL_DOSYA = "model.onnx"
ESIK_DOSYA = "esik.json"
CPU_SAGLAYICI = "CPUExecutionProvider"
EK_METRIKLER = "ek_metrikler"
ORNEK_SAYISI = "ornek_sayisi"


class _SahteOturum:
    """Sabit logit sırası döndüren minimal onnxruntime.InferenceSession taklidi."""

    def __init__(self, ciktilar: list[np.ndarray]) -> None:
        self._ciktilar = ciktilar
        self.cagri_sayisi = 0

    def get_inputs(self) -> list[SimpleNamespace]:
        return [SimpleNamespace(name="x")]

    def run(self, _cikti_adlari, _besleme) -> list[np.ndarray]:
        indeks = min(self.cagri_sayisi, len(self._ciktilar) - 1)
        self.cagri_sayisi += 1
        return [self._ciktilar[indeks]]


def _goruntu_yaz(yol: Path, renk: tuple[int, int, int]) -> None:
    yol.parent.mkdir(parents=True, exist_ok=True)
    dizi = np.empty((32, 32, 3), dtype=np.uint8)
    dizi[:] = renk
    Image.fromarray(dizi, mode="RGB").save(yol)


def _gecici_calisma_hazirla(
    kok: Path,
    ornek_renkleri: dict[str, list[tuple[int, int, int]]],
    model_olustur: bool = True,
    esik_ayari: dict | None = None,
) -> dict[str, str]:
    test_seti = kok / TEST_SETI_AD
    goruntuler = test_seti / GORUNTULER_AD
    for sinif in SINIFLAR:
        (goruntuler / sinif).mkdir(parents=True, exist_ok=True)
    (test_seti / "siniflar.txt").write_text("\n".join(SINIFLAR) + "\n", encoding="utf-8")

    for sinif, renkler in ornek_renkleri.items():
        for no, renk in enumerate(renkler, start=1):
            _goruntu_yaz(goruntuler / sinif / f"{sinif}_{no}.png", renk)

    model_yolu = kok / MODEL_DOSYA
    if model_olustur:
        model_yolu.write_bytes(b"sahte-onnx")

    esik_yolu = kok / ESIK_DOSYA
    if esik_ayari is not None:
        esik_yolu.write_text(json.dumps(esik_ayari), encoding="utf-8")

    ortam = os.environ.copy()
    ortam.update(
        {
            "TAKIM_DIZINI": str(kok),
            "TEST_SETI": str(test_seti),
            "CIKTI_DIZINI": str(kok / "cikti"),
            "MODEL_YOLU": str(model_yolu),
            "ARTIFACTS_DIZINI": str(kok / "artifacts-yok"),
            "ESIK_DOSYASI": str(esik_yolu),
        }
    )
    return ortam


class KararNanGuvenlikTesti(unittest.TestCase):
    def test_emin_degil_mi_sinir_ve_nan(self) -> None:
        self.assertFalse(karar.emin_degil_mi(-2.0, -1.0))
        self.assertFalse(karar.emin_degil_mi(-1.0, -1.0))
        self.assertTrue(karar.emin_degil_mi(-0.5, -1.0))
        self.assertTrue(karar.emin_degil_mi(float("nan"), -1.0))
        self.assertTrue(karar.emin_degil_mi(float("inf"), -1.0))
        self.assertTrue(karar.emin_degil_mi(float(np.float64(np.nan)), -1.0))
        self.assertIs(karar.emin_degil_mi(np.float64(np.nan), -1.0), True)
        self.assertIs(karar.emin_degil_mi(-2.0, float("nan")), True)
        self.assertFalse(karar.emin_degil_mi(float("nan"), None))

    def test_karar_ver_nan_fail_closed(self) -> None:
        self.assertEqual(karar.karar_ver("pet", float("nan"), -1.0), karar.KARAR_EMIN_DEGIL)
        self.assertEqual(karar.karar_ver(KAGIT_SINIF, float("nan"), -1.0), karar.KARAR_EMIN_DEGIL)
        self.assertEqual(karar.karar_ver("pet", -3.0, -1.0), karar.KARAR_DOA)
        self.assertEqual(karar.karar_ver(KAGIT_SINIF, -3.0, -1.0), karar.KARAR_MAVI)


class DegerlendirMainTesti(unittest.TestCase):
    def test_main_gecerli_sonuc_ve_ayrinti_yazar(self) -> None:
        # 4 sınıf × 1 örnek; pet/metal/kagit-karton yüksek güvenli doğru, cam düşük güvenli hatalı.
        ornek_renkleri = {
            "pet": [(220, 40, 40)],
            "cam": [(120, 120, 120)],
            "metal": [(180, 180, 190)],
            KAGIT_SINIF: [(40, 40, 220)],
        }
        # ISINMA (5) ısınma çağrısı + 4 ölçüm çağrısı.
        isinma = [np.array([[0.0, 0.0, 0.0, 0.0]], dtype=np.float32)] * degerlendir.ISINMA
        olcum = [
            np.array([[6.0, 0.0, 0.0, 0.0]], dtype=np.float32),   # pet (doğru, E ≈ -6.0)
            np.array([[0.1, 0.0, 0.0, 0.0]], dtype=np.float32),   # cam -> pet (yanlış, E ≈ -1.41)
            np.array([[0.0, 0.0, 6.0, 0.0]], dtype=np.float32),   # metal (doğru, E ≈ -6.0)
            np.array([[0.0, 0.0, 0.0, 6.0]], dtype=np.float32),   # kagit-karton (doğru, E ≈ -6.0)
        ]
        sahte = _SahteOturum(isinma + olcum)

        with tempfile.TemporaryDirectory() as tmp:
            kok = Path(tmp)
            ortam = _gecici_calisma_hazirla(kok, ornek_renkleri, esik_ayari={"T": 1.0, "esik": -2.5})
            with (
                mock.patch.dict(os.environ, ortam, clear=True),
                mock.patch.object(degerlendir, "oturum_ac", return_value=(sahte, CPU_SAGLAYICI)),
            ):
                kod = degerlendir.main()

            self.assertEqual(kod, 0)
            self.assertEqual(sahte.cagri_sayisi, degerlendir.ISINMA + 4)

            dogrulanan = calistir.sonucu_dogrula(kok / "cikti" / SONUC_JSON)
            self.assertEqual(dogrulanan["metrik_adi"], "dogruluk")
            self.assertAlmostEqual(dogrulanan["metrik_degeri"], 0.75, places=4)
            self.assertEqual(dogrulanan[ORNEK_SAYISI], 4)

            ek = dogrulanan[EK_METRIKLER]
            self.assertAlmostEqual(ek["emin_degilim_orani"], 0.25, places=4)
            self.assertAlmostEqual(ek["kabul_edilenlerde_dogruluk"], 1.0, places=4)
            self.assertAlmostEqual(ek["tidl_kullanildi"], 0.0, places=4)
            self.assertEqual(ek["okunamayan_goruntu"], 0)
            self.assertEqual(ek["karisiklik_cam_to_pet"], 1)

            ayrinti = json.loads((kok / "cikti" / AYRINTI_JSON).read_text(encoding="utf-8"))
            self.assertEqual(ayrinti["saglayici"], CPU_SAGLAYICI)
            self.assertEqual(
                ayrinti["kararlar"],
                [karar.KARAR_DOA, karar.KARAR_EMIN_DEGIL, karar.KARAR_DOA, karar.KARAR_MAVI],
            )

    def test_main_bozuk_goruntuyu_atlar_ve_sayar(self) -> None:
        ornek_renkleri = {sinif: [(50, 100, 150)] for sinif in SINIFLAR}
        ciktilar = [np.array([[4.0, 0.0, 0.0, 0.0]], dtype=np.float32)]
        sahte = _SahteOturum(ciktilar)

        with tempfile.TemporaryDirectory() as tmp:
            kok = Path(tmp)
            ortam = _gecici_calisma_hazirla(kok, ornek_renkleri)
            (kok / TEST_SETI_AD / GORUNTULER_AD / "pet" / "bozuk.jpg").write_bytes(b"bozuk-jpeg")
            with (
                mock.patch.dict(os.environ, ortam, clear=True),
                mock.patch.object(degerlendir, "oturum_ac", return_value=(sahte, CPU_SAGLAYICI)),
            ):
                kod = degerlendir.main()

            self.assertEqual(kod, 0)
            self.assertEqual(sahte.cagri_sayisi, degerlendir.ISINMA + 4)
            dogrulanan = calistir.sonucu_dogrula(kok / "cikti" / SONUC_JSON)
            self.assertEqual(dogrulanan[ORNEK_SAYISI], 4)
            self.assertEqual(dogrulanan[EK_METRIKLER]["okunamayan_goruntu"], 1)

    def test_main_eksik_model_veya_bos_test_seti_kod_2(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            kok = Path(tmp)
            ortam_bos = _gecici_calisma_hazirla(kok, {})
            with mock.patch.dict(os.environ, ortam_bos, clear=True):
                self.assertEqual(degerlendir.main(), 2)

            ortam_modelsiz = _gecici_calisma_hazirla(kok, {"pet": [(200, 50, 50)]}, model_olustur=False)
            (kok / MODEL_DOSYA).unlink()
            with mock.patch.dict(os.environ, ortam_modelsiz, clear=True):
                self.assertEqual(degerlendir.main(), 2)

    def test_main_yanlis_cikis_boyutu_hata_verir(self) -> None:
        sahte = _SahteOturum([np.array([[1.0, 2.0, 3.0]], dtype=np.float32)])
        with tempfile.TemporaryDirectory() as tmp:
            kok = Path(tmp)
            ortam = _gecici_calisma_hazirla(kok, {"pet": [(200, 50, 50)]})
            with (
                mock.patch.dict(os.environ, ortam, clear=True),
                mock.patch.object(degerlendir, "oturum_ac", return_value=(sahte, CPU_SAGLAYICI)),
            ):
                with self.assertRaises(ValueError):
                    degerlendir.main()


@unittest.skipUnless(ONNX_VAR, f"eksik paket: {', '.join(EKSIK_ONNX_PAKETLER)}")
class DegerlendirOnnxAltSurecTesti(unittest.TestCase):
    def test_sahte_onnx_alt_surec_sonucu_dogrulanir(self) -> None:
        ornek_renkleri = {
            "pet": [(220, 40, 40)],
            KAGIT_SINIF: [(40, 40, 220)],
        }
        with tempfile.TemporaryDirectory() as tmp:
            kok = Path(tmp)
            ortam = _gecici_calisma_hazirla(kok, ornek_renkleri, model_olustur=False)
            sahte_model_yaz(kok / MODEL_DOSYA, cikis_sayisi=4)
            sonuc = subprocess.run(
                [sys.executable, str(DEGERLENDIR_PY)],
                cwd=kok,
                env=ortam,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(sonuc.returncode, 0, sonuc.stderr)
            dogrulanan = calistir.sonucu_dogrula(kok / "cikti" / SONUC_JSON)
            self.assertEqual(dogrulanan[ORNEK_SAYISI], 2)
            self.assertAlmostEqual(dogrulanan["metrik_degeri"], 1.0, places=4)
            self.assertAlmostEqual(dogrulanan[EK_METRIKLER]["tidl_kullanildi"], 0.0, places=4)


if __name__ == "__main__":
    unittest.main()
