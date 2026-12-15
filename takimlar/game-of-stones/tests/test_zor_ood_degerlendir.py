"""training/zor_ood_degerlendir.py birim testleri (ONNX/model olmadan çalışır).

Çalıştırma:
    cd takimlar/game-of-stones && python3 -m unittest discover -s tests
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

TAKIM_DIZINI = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TAKIM_DIZINI / "training"))

import zor_ood_degerlendir as zod  # noqa: E402

SINIFLAR = ["pet", "cam", "metal", "kagit-karton"]


class ZorOodDegerlendirTesti(unittest.TestCase):
    def test_guvenli_yol_coz_kok_disini_reddeder(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            kok = Path(tmp).resolve()
            self.assertEqual(zod.guvenli_yol_coz("docs/zor_ood_raporu.json", kok), kok / "docs" / "zor_ood_raporu.json")
            with self.assertRaises(ValueError):
                zod.guvenli_yol_coz("../disari.json", kok)

    def test_zor_ornekleri_analiz_et_doa_ve_secici_dogruluk(self) -> None:
        # 4 örnek: 0=pet (doğru, yüksek güven), 1=cam (yanlış pet ama DOA doğru, düşük güven),
        # 2=metal (doğru, yüksek güven), 3=kagit-karton (yanlış pet, düşük güven -> reddedilir)
        logitler = np.array([
            [5.0, -1.0, -1.0, -1.0],
            [0.4, 0.2, 0.1, 0.0],
            [-1.0, -1.0, 5.0, -1.0],
            [0.3, 0.1, 0.0, 0.2],
        ], dtype=np.float64)
        gercek = np.array([0, 1, 2, 3], dtype=int)
        adlar = ["a.jpg", "b.jpg", "c.jpg", "d.jpg"]
        etiket = {
            "a.jpg": {"taco_kategori": "Clear plastic bottle", "alan_orani": "0.10"},
            "b.jpg": {"taco_kategori": "Broken glass", "alan_orani": "0.05"},
            "c.jpg": {"taco_kategori": "Drink can", "alan_orani": "0.08"},
            "d.jpg": {"taco_kategori": "Other carton", "alan_orani": "0.12"},
        }
        sonuc = zod.zor_ornekleri_analiz_et(
            logitler, gercek, adlar, SINIFLAR, {"T": 1.0, "esik": -2.5}, etiket_bilgi=etiket
        )
        self.assertEqual(sonuc["ornek_sayisi"], 4)
        self.assertAlmostEqual(sonuc["dogruluk"], 0.5)
        self.assertAlmostEqual(sonuc["doa_3lu_dogruluk"], 0.75)
        self.assertAlmostEqual(sonuc["emin_degilim_orani"], 0.5)
        self.assertAlmostEqual(sonuc["kabul_edilenlerde_dogruluk"], 1.0)
        self.assertAlmostEqual(sonuc["hata_ayirma_auroc"], 1.0)
        self.assertIn("Broken glass", sonuc["kategori_bazli"])

    def test_ood_grubu_analiz_et_red_ve_yanlis_doa(self) -> None:
        # 0: yüksek enerji (red), 1: düşük enerji pet (yanlış DOA), 2: düşük enerji kagit-karton (yanlış mavi)
        logitler = np.array([
            [0.1, 0.1, 0.1, 0.1],
            [5.0, -1.0, -1.0, -1.0],
            [-1.0, -1.0, -1.0, 5.0],
        ], dtype=np.float64)
        adlar = ["o1.jpg", "o2.jpg", "o3.jpg"]
        kat = {"o1.jpg": "Crisp packet", "o2.jpg": "Aluminium foil", "o3.jpg": "Food waste"}
        ref_val = np.array([-6.0, -5.5, -5.0])
        sonuc, _, _, _ = zod.ood_grubu_analiz_et(
            logitler, adlar, SINIFLAR, {"T": 1.0, "esik": -2.0}, ref_val_enerji=ref_val, kat_esleme=kat
        )
        self.assertEqual(sonuc["red_sayisi"], 1)
        self.assertAlmostEqual(sonuc["yanlis_doa_kabul_orani"], round(1 / 3, 4))
        self.assertAlmostEqual(sonuc["yanlis_mavi_kabul_orani"], round(1 / 3, 4))
        self.assertIn("Aluminium foil", sonuc["kategori_bazli"])
        self.assertEqual(sonuc["kategori_bazli"]["Aluminium foil"]["en_sik_kabul_tahmini"], "pet")

    def test_manifest_ve_csv_yukleyicileri_ve_markdown(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            kok = Path(tmp)
            csv_yolu = kok / "zor_etiketler.csv"
            csv_yolu.write_text(
                "dosya,gercek_sinif,taco_kategori,image_id,alan_orani,lisans,kaynak_url\n"
                "zor_ornekler/cam/cam-zor1_1.jpg,cam,Broken glass,1,0.04,CC,https://example.org\n",
                encoding="utf-8",
            )
            man_yolu = kok / "manifest.json"
            man_yolu.write_text(
                json.dumps([{"dosya": "ood_seti/ood/ood-1_1.jpg", "taco_kategori": "Crisp packet"}]),
                encoding="utf-8",
            )
            etiket = zod.zor_etiketleri_yukle(csv_yolu)
            self.assertEqual(etiket["cam-zor1_1.jpg"]["taco_kategori"], "Broken glass")
            kat = zod.manifest_ood_kategorileri_yukle(man_yolu)
            self.assertEqual(kat["ood-1_1.jpg"], "Crisp packet")

            md = zod.markdown_rapor_olustur({
                "saglayici": "CPUExecutionProvider",
                "sicaklik_T": 0.757,
                "enerji_esigi": -1.0159,
                "val_referans_kaynagi": "val_logit_npz",
                "zor_ornekler": None,
                "ood_degerlendirme": None,
            })
            self.assertIn("Zor Örnek ve OOD Değerlendirme Raporu", md)
            self.assertTrue(md.endswith("\n"))


if __name__ == "__main__":
    unittest.main()
