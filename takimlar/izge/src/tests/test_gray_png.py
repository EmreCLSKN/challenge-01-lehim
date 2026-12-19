"""Exercise the jury path independently of optional full-frame dependencies."""

import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
import zlib

import numpy as np

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))
from gray_png import read_gray  # noqa: E402


def chunk(tag, data):
    return (
        struct.pack(">I", len(data))
        + tag
        + data
        + struct.pack(">I", zlib.crc32(tag + data))
    )


def png(raw, color=0):
    header = struct.pack(">IIBBBBB", 2, 2, 8, color, 0, 0, 0)
    buf = zlib.compress(raw)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", buf[:3])
        + chunk(b"IDAT", buf[3:])
        + chunk(b"IEND", b"")
    )


class GrayPNG(unittest.TestCase):
    def test_filters(self):
        # First row [250, 8], second row [10, 20], including modulo wrap.
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.png"
            for mode, pair in enumerate(
                [(10, 20), (10, 10), (16, 12), (141, 11), (16, 12)]
            ):
                path.write_bytes(png(bytes([0, 250, 8, mode, *pair])))
                np.testing.assert_array_equal(read_gray(path, 2), [[250, 8], [10, 20]])

    def test_corrupt_or_unsupported(self):
        good = png(bytes(6))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.png"
            for data in (
                good[:-1],
                good + b"x",
                good[:30] + b"x" + good[31:],
                png(bytes(6), 2),
                png(bytes(5)),
                png(bytes(100000)),
                png(bytes([5, 0, 0, 0, 0, 0])),
            ):
                path.write_bytes(data)
                with self.assertRaises(ValueError):
                    read_gray(path, 2)

    def test_jury_without_cv2(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = dict(os.environ, PYTHONPATH=str(SRC))
            subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-c",
                    "import sys; sys.modules['cv2']=None; import evaluate; evaluate.main()",
                    "--test-seti",
                    str(SRC.parent / "test-seti"),
                    "--model",
                    str(SRC.parent / "model/durus.onnx"),
                    "--cikti",
                    tmp,
                ],
                env=env,
                check=True,
            )
