"""Ölçüm raporları model, veri ve tahmin ayrıntılarıyla tutarlı olmalı."""
from unittest.mock import patch
import json
import unittest

from sonuc_kontrolu import check, compare_reports, ROOT

PC = ROOT / "docs" / "olcum-pc"


class OlcumTesti(unittest.TestCase):
    def test_referans_ozet_ve_3456_tahmin(self):
        result = compare_reports(PC, PC, "OpenCV CPU")
        self.assertEqual(result["degisen_goz"], 0)
        self.assertEqual(result["cift"], 288)

    def test_yanlis_motor(self):
        with self.assertRaisesRegex(ValueError, "motor"):
            check(PC, "TIDL EP")

    def test_gecersiz_rapor(self):
        original = json.loads
        for key, change in [
            ("model_sha256", "0"*64), ("test_sha256", "1"*64),
            ("metrik_degeri", 0.1), ("esik", 99.0), ("tahminler", {}),
            ("matris", []), ("ornek_sayisi", 1),
        ]:
            def tamper(text):
                value = original(text)
                if key in value:
                    value[key] = change
                return value
            with self.subTest(key=key), patch.object(json, "loads", side_effect=tamper):
                with self.assertRaises(ValueError):
                    check(PC)
