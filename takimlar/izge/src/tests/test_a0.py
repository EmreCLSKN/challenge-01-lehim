"""Kamera, veri dosyası ve ağ gerektirmeyen A0 sözleşme testleri."""

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from a0 import combine  # noqa: E402
from durus import scores  # noqa: E402
from yama import CLASSES, patch, tensor  # noqa: E402
from yolox import decode, prepare  # noqa: E402


class Baseline(unittest.TestCase):
    def test_jury_rejects_wrong_weights_before_inference(self):
        from contextlib import redirect_stderr
        from io import StringIO
        from tempfile import TemporaryDirectory
        from unittest.mock import patch as mock_patch

        import degerlendir

        with TemporaryDirectory() as tmp:
            model = Path(tmp) / "durus.onnx"
            model.write_bytes(b"wrong model")
            out = Path(tmp) / "output"
            args = ["jury", "--test-seti", tmp, "--model", str(model), "--cikti", str(out)]
            errors = StringIO()
            with mock_patch.object(sys, "argv", args), mock_patch.object(degerlendir, "evaluate") as run:
                with redirect_stderr(errors), self.assertRaises(SystemExit) as exc:
                    degerlendir.main()
                self.assertEqual(exc.exception.code, 2)
                self.assertIn("SHA-256 mismatch", errors.getvalue())
                run.assert_not_called()
                self.assertFalse(out.exists())

    def test_bgr_ve_dolgu(self):
        img = np.full((16, 32, 3), (10, 20, 30), dtype=np.uint8)
        x, a, b = prepare(img, 640)
        self.assertEqual((x.shape, a, b), ((1, 3, 640, 640), 640, 320))
        np.testing.assert_array_equal(x[0, :, 0, 0], [30, 20, 10])
        self.assertTrue((x[0, :, b:, :] == 114).all())

    def test_sinif_guven_ve_sinir(self):
        rows = np.array([[0, 0, 320, 400, s] for s in (0.4, 0.8, 0.39)])
        val = decode((rows, np.array([19, 1, 19])), 640, 320, 19, 0.4, dynamic=True)
        self.assertEqual(val, [[0, 0, 0.5, 1, 0.4]])

    def test_gecersiz_cikti(self):
        with self.assertRaises(RuntimeError):
            decode((np.full((1, 5), np.nan), np.array([19])), 32, 32, 19, 0.4, dynamic=True)
        with self.assertRaises(ValueError):
            combine([], np.zeros((5, 48, 24)))

    def test_birlestirme(self):
        grid = np.zeros((5, 24, 48), dtype=np.float32)
        grid[0] = -10
        self.assertEqual(combine([], grid), [])
        grid[0, 11, 12] = 1
        (candidate,) = combine([], grid)
        high = [*candidate[:4], 0.95]
        low = [*candidate[:4], 0.7]
        self.assertEqual(combine([low, high], grid), [high])
        grid[0, 11, 34] = 1
        self.assertEqual(len(combine([low, high], grid)), 2)

    def test_kirpim(self):
        x = patch(np.zeros((30, 60, 3), np.uint8), (0, 0, 1, 1))
        self.assertEqual(x.shape, (80, 80))
        self.assertTrue((x[:20] == 127).all())
        self.assertEqual(tensor([x]).shape, (1, 1, 80, 80))
        self.assertEqual(float(tensor([x])[0, 0, 25, 20]), -1.0)
        with self.assertRaises(ValueError):
            patch(x, (-0.1, 0, 1, 1))

    def test_dengeli_dogruluk(self):
        self.assertEqual(CLASSES, ("ayakta", "yatiyor"))
        report = scores([0, 0, 0, 1], [0, 0, 0, 0])
        self.assertEqual((report["accuracy"], report["balanced"]), (0.75, 0.50))
