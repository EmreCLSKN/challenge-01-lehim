"""training/kalibre.py ve model/esik.json kalibrasyon birim testleri (çevrimdışı, yalnız NumPy).

Çalıştırma:
    cd takimlar/game-of-stones && python3 -m unittest discover -s tests
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

TAKIM_DIZINI = Path(__file__).resolve().parent.parent
TRAINING_DIZINI = TAKIM_DIZINI / "training"
KALIBRE_PY = TRAINING_DIZINI / "kalibre.py"

sys.path.insert(0, str(TRAINING_DIZINI))
sys.path.insert(0, str(TAKIM_DIZINI / "src"))

import kalibre  # noqa: E402
import karar  # noqa: E402
import model_kontrol as mk  # noqa: E402


class KalibreBirimTesti(unittest.TestCase):
    def test_guvenli_yol_coz_kok_disini_reddeder(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            kok = Path(tmp).resolve()
            self.assertEqual(kalibre.guvenli_yol_coz("model/esik.json", kok), kok / "model" / "esik.json")
            with self.assertRaises(ValueError):
                kalibre.guvenli_yol_coz("../disari.json", kok)

    def test_sicaklik_asiri_guvenli_logitlerde_nll_iyilestirir(self) -> None:
        rng = np.random.default_rng(7)
        y = np.repeat(np.arange(4), 40)
        logit = rng.normal(0.0, 1.0, size=(len(y), 4))
        logit[np.arange(len(y)), y] += 2.2
        # %15 hatalı örnek + aşırı büyük ölçek (overconfident) -> T > 1 olmalı
        logit[:24, 0] = -4.0
        logit[:24, 1] = 6.0
        logit *= 3.5

        t_opt = kalibre.sicaklik_kalibre_et(logit, y)
        self.assertGreater(t_opt, 1.0)
        self.assertLess(kalibre.nll_hesapla(logit, y, t_opt), kalibre.nll_hesapla(logit, y, 1.0))

    def test_risk_kapsam_ve_auroc_dogru_hesaplanir(self) -> None:
        # Düşük enerji = doğru, yüksek enerji = hatalı -> AUROC = 1.0
        enerjiler = np.array([-4.0, -3.5, -3.0, -2.5, -2.0, -1.5, -0.5, -0.2, 0.1, 0.4])
        dogru = np.array([True, True, True, True, True, True, False, False, False, False])
        self.assertAlmostEqual(kalibre.auroc_hesapla(enerjiler[dogru], enerjiler[~dogru]), 1.0)

        egri, aurc = kalibre.risk_kapsam_egrisi(enerjiler, dogru)
        self.assertEqual(len(egri), len(kalibre.KAPSAM_ADIMLARI))
        self.assertAlmostEqual(egri[0]["secici_dogruluk"], 1.0)
        self.assertAlmostEqual(egri[-1]["secici_dogruluk"], 0.6)
        self.assertGreater(aurc, 0.0)
        self.assertLess(aurc, 0.4)

    def test_cli_npz_ve_k12_test_sizinti_engeli(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            kok = Path(tmp).resolve()
            y = np.repeat(np.arange(4), 10)
            logit = np.full((40, 4), -1.0, dtype=np.float64)
            logit[np.arange(40), y] = 3.0
            logit[0, 0] = -0.5
            logit[0, 1] = 0.2

            bolme_rap = kok / "bolme.json"
            bolme_rap.write_text(
                json.dumps({"kilitli_test_nesne_kimlikleri": ["pet-tc0001"]}),
                encoding="utf-8",
            )
            temiz_npz = kok / "val.npz"
            np.savez(temiz_npz, logitler=logit, gercek=y, nesne_id=np.array([f"pet-tn{i}" for i in range(40)]))

            sonuc = subprocess.run(
                [
                    sys.executable,
                    str(KALIBRE_PY),
                    "--val-logitler",
                    "val.npz",
                    "--bolme-raporu",
                    "bolme.json",
                    "--kapsam-hedefi",
                    "0.90",
                    "--esik-cikti",
                    "esik.json",
                    "--rapor-cikti",
                    "kalibrasyon.json",
                ],
                cwd=kok,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(sonuc.returncode, 0, sonuc.stderr)
            ayar = karar.esik_yukle(kok / "esik.json")
            self.assertGreater(ayar["T"], 0.0)
            self.assertTrue(math.isfinite(ayar["esik"]))

            # K-12 ihlali: val npz içine kilitli test nesnesi sızdırılırsa çıkış kodu 2 olmalı
            sizinti_npz = kok / "sizinti.npz"
            np.savez(sizinti_npz, logitler=logit, gercek=y, nesne_id=np.array(["pet-tc0001"] + [f"pet-tn{i}" for i in range(39)]))
            red = subprocess.run(
                [
                    sys.executable,
                    str(KALIBRE_PY),
                    "--val-logitler",
                    "sizinti.npz",
                    "--bolme-raporu",
                    "bolme.json",
                    "--esik-cikti",
                    "esik2.json",
                    "--rapor-cikti",
                    "kalibrasyon2.json",
                ],
                cwd=kok,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(red.returncode, 2)


class RepoKalibrasyonTesti(unittest.TestCase):
    def test_repodaki_esik_json_ve_kalibrasyon_raporu_tutarli(self) -> None:
        esik_yolu = TAKIM_DIZINI / "model" / "esik.json"
        rapor_yolu = TAKIM_DIZINI / "docs" / "kalibrasyon_raporu.json"
        self.assertTrue(rapor_yolu.is_file(), "docs/kalibrasyon_raporu.json eksik (G-27 çıktısı)")

        ayar = karar.esik_yukle(esik_yolu)
        bulgular = mk.esik_denetle(ayar)
        self.assertEqual([b.seviye for b in bulgular], [mk.TAMAM, mk.TAMAM])

        rapor = json.loads(rapor_yolu.read_text(encoding="utf-8"))
        self.assertTrue(rapor["k12_test_seti_haric"])
        self.assertEqual(rapor["val_ornek_sayisi"], 393)
        self.assertAlmostEqual(ayar["T"], rapor["sicaklik_olcekleme"]["T_kalibre"], places=4)
        self.assertAlmostEqual(ayar["esik"], rapor["enerji_esigi"]["esik"], places=4)
        self.assertLess(rapor["sicaklik_olcekleme"]["ece_sonra"], rapor["sicaklik_olcekleme"]["ece_once"])

        # G-34 O1 TIDL 16-bit val logit doğrulama bloğu tutarlılığı
        o1 = rapor.get("o1_tidl_val_dogrulama")
        self.assertIsInstance(o1, dict)
        self.assertTrue(o1["k12_test_seti_haric"])
        self.assertEqual(o1["val_ornek_sayisi"], 393)
        kp = o1["kilitli_esik_performansi"]
        self.assertAlmostEqual(ayar["T"], kp["T"], places=4)
        self.assertAlmostEqual(ayar["esik"], kp["esik"], places=4)
        self.assertLess(kp["ece_sonra"], kp["ece_once"])
        self.assertGreaterEqual(o1["serbest_yeniden_kalibrasyon"]["val_karar_uyum_orani"], 0.99)


if __name__ == "__main__":
    unittest.main()
