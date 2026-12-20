"""Canli hatta kamera secimi (src/canli.py: _kamera_ac)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def test_kamera_ac_istenen_acilmazsa_kare_veren_ilk_kamerayi_bulur(monkeypatch):
    """Kartta /dev/video0-1 donanim cozucusu: --kaynak 0 kare veren ilk kameraya (USB, genelde 2) duser."""
    pytest.importorskip("onnxruntime")
    import canli

    class Sahte:
        def __init__(self, i):
            self.i, self.birakildi = i, False

        def isOpened(self):
            return self.i in (1, 2)  # 1 acilir ama kare vermez (cozucu), 2 gercek kamera

        def read(self):
            return (self.i == 2), None

        def release(self):
            self.birakildi = True

    monkeypatch.setattr(canli.cv2, "VideoCapture", Sahte)
    cap, i = canli._kamera_ac(0)
    assert i == 2 and cap.i == 2
    cap, i = canli._kamera_ac(2)
    assert i == 2
    monkeypatch.setattr(canli.cv2, "VideoCapture", lambda i: type("Yok", (), {
        "isOpened": lambda s: False, "release": lambda s: None})())
    assert canli._kamera_ac(0) == (None, 0)
