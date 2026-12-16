"""training/enerji_olcum_raporla.py birim testleri (ek paket gerektirmez).

Çalıştırma:
    cd takimlar/game-of-stones && python3 -m unittest discover -s tests
"""
from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

TAKIM_DIZINI = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TAKIM_DIZINI / "training"))

import enerji_olcum_raporla as eor  # noqa: E402


class EnerjiOlcumRaporlaTesti(unittest.TestCase):
    def test_guvenli_yol_coz_kok_disini_reddeder(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            kok = Path(tmp).resolve()
            self.assertEqual(eor.guvenli_yol_coz("cikti/enerji.json", kok), kok / "cikti" / "enerji.json")
            with self.assertRaises(ValueError):
                eor.guvenli_yol_coz("../disari.json", kok)

    def test_birim_donusumleri_dogru_hesaplanir(self) -> None:
        rapor = eor.enerji_raporu_olustur(
            bosta_watt=[2.0, 2.0],
            tidl_watt=[5.0, 5.0],
            tidl_ms=10.0,
        )
        tidl = rapor["tidl"]
        self.assertIsNone(rapor["cpu"])
        self.assertIsNone(rapor["karsilastirma"])
        self.assertAlmostEqual(tidl["guc_ort_w"], 5.0)
        self.assertAlmostEqual(tidl["net_guc_w"], 3.0)
        self.assertAlmostEqual(tidl["fps"], 100.0)
        self.assertAlmostEqual(tidl["toplam_enerji_mj"], 50.0)
        self.assertAlmostEqual(tidl["net_enerji_mj"], 30.0)
        self.assertAlmostEqual(tidl["bin_cikarim_mwh"], 50.0 / 3.6, places=4)
        self.assertAlmostEqual(tidl["fps_bolu_watt"], 20.0)
        self.assertIsNone(tidl["uyari"])

    def test_cpu_tidl_karsilastirma_ve_markdown(self) -> None:
        rapor = eor.enerji_raporu_olustur(
            bosta_watt=[2.0, 2.2, 2.1],
            cpu_watt=[4.0, 4.0],
            cpu_ms=50.0,
            tidl_watt=[4.0, 4.0],
            tidl_ms=10.0,
            olcer="USB-C",
            besleme="5V 5A",
            not_metni="LED ayri beslemede",
        )
        kars = rapor["karsilastirma"]
        self.assertAlmostEqual(kars["enerji_farki_mj"], 160.0)
        self.assertAlmostEqual(kars["enerji_tasarruf_orani"], 0.8)
        self.assertAlmostEqual(kars["enerji_verimlilik_kati"], 5.0)
        self.assertAlmostEqual(kars["fps_watt_kati"], 5.0)

        md = eor.markdown_rapor_olustur(rapor)
        self.assertIn("CPU (`CPUExecutionProvider`)", md)
        self.assertIn("TIDL (`TIDLExecutionProvider`)", md)
        self.assertIn("%80.00", md)
        self.assertIn("LED ayri beslemede", md)
        self.assertTrue(md.endswith("\n"))

    def test_o1_rapor_ve_sonuc_json_ile_cli_calisir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            kok = Path(tmp).resolve()
            o1_yolu = kok / "o1.json"
            o1_yolu.write_text(
                json.dumps({"cpu": {"gecikme_ort_ms": 40.0}, "tidl": None}),
                encoding="utf-8",
            )
            sonuc_yolu = kok / "sonuc.json"
            sonuc_yolu.write_text(
                json.dumps({"gecikme_ort_ms": 8.0, "ek_metrikler": {"tidl_kullanildi": 1.0}}),
                encoding="utf-8",
            )
            with mock.patch("pathlib.Path.cwd", return_value=kok):
                with contextlib.redirect_stdout(io.StringIO()):
                    kod = eor.main(
                        [
                            "--o1-rapor",
                            "o1.json",
                            "--sonuc-json",
                            "sonuc.json",
                            "--bosta-watt",
                            "2.0",
                            "--cpu-watt",
                            "5.0",
                            "--tidl-watt",
                            "4.0",
                            "--cikti-json",
                            "cikti/enerji.json",
                            "--cikti-md",
                            "cikti/enerji.md",
                        ]
                    )
            self.assertEqual(kod, 0)
            kayitli = json.loads((kok / "cikti" / "enerji.json").read_text(encoding="utf-8"))
            self.assertAlmostEqual(kayitli["cpu"]["toplam_enerji_mj"], 200.0)
            self.assertAlmostEqual(kayitli["tidl"]["toplam_enerji_mj"], 32.0)
            self.assertEqual(kayitli["o1_rapor_kaynagi"], "o1.json")
            self.assertEqual(kayitli["sonuc_json_kaynagi"], "sonuc.json")
            self.assertTrue((kok / "cikti" / "enerji.md").is_file())

    def test_yuk_bostadan_dusukse_uyari_uretilir(self) -> None:
        rapor = eor.enerji_raporu_olustur(bosta_watt=[3.0], cpu_watt=[2.5], cpu_ms=10.0)
        self.assertEqual(rapor["cpu"]["net_guc_w"], 0.0)
        self.assertAlmostEqual(rapor["cpu"]["ham_net_guc_w"], -0.5)
        self.assertIsNotNone(rapor["cpu"]["uyari"])
        self.assertIn("Uyarı (CPU)", eor.markdown_rapor_olustur(rapor))

    def test_gecersiz_girdiler_reddedilir(self) -> None:
        with self.assertRaises(ValueError):
            eor.enerji_raporu_olustur(bosta_watt=[2.0])
        with self.assertRaises(ValueError):
            eor.enerji_raporu_olustur(bosta_watt=[-1.0], cpu_watt=[3.0], cpu_ms=10.0)
        with self.assertRaises(ValueError):
            eor.enerji_raporu_olustur(bosta_watt=[2.0], cpu_watt=[float("nan")], cpu_ms=10.0)
        with self.assertRaises(ValueError):
            eor.enerji_raporu_olustur(bosta_watt=[2.0], cpu_watt=[3.0], cpu_ms=0.0)
        with self.assertRaises(ValueError):
            eor.enerji_raporu_olustur(bosta_watt=[2.0], cpu_watt=[3.0], cpu_ms=None)
        with self.assertRaises(ValueError):
            eor.enerji_raporu_olustur(bosta_watt=[], cpu_watt=[3.0], cpu_ms=10.0)


if __name__ == "__main__":
    unittest.main()
