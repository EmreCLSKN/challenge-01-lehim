"""Aynı kare farklı bir adla gelse de testten doğrulamaya taşınmamalı."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
from photo_pairs import split_sources


class KaynakAyrimi(unittest.TestCase):
    def test_farkli_adla_ayni_pikseller(self):
        rng = np.random.default_rng(4242)
        order = np.stack([rng.permutation(578)+578*k for k in range(3)])
        data = np.arange(1734, dtype=np.uint16).reshape(-1, 1, 1)
        # İlk on doğrulama adayı, dosya kimlikleri farklı olsa da testle aynı.
        data[order[:, 384:394]] = data[order[:, :10]]
        data[order[:, 394:399]] = data[order[:, 399:404]]
        test, val = split_sources(data)
        self.assertTrue(np.array_equal(test, order[:, :384]))
        valid = val[val >= 0]
        self.assertFalse(set(data[valid].ravel()) & set(data[test].ravel()))
        self.assertEqual(valid.size, np.unique(data[valid]).size)
        for i in range(48):
            block = val[:, 4*i:4*i+4]
            self.assertTrue(np.all(block[:, :3] >= 0))
            for category in range(3):
                selected = block[category][block[category] >= 0]
                self.assertTrue(np.all(selected//578 == category))
            self.assertEqual(bool((block[:, 3] >= 0).all()), i % 8 in (3, 5, 7))

    def test_yetersiz_kaynak_sessizce_kullanilmaz(self):
        with self.assertRaisesRegex(ValueError, "benzersiz"):
            split_sources(np.zeros((1734, 1, 1), dtype=np.uint8))


if __name__ == "__main__":
    unittest.main()
