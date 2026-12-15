"""Cevrimdisi hafif MJPEG web paneli birim testleri."""

from __future__ import annotations

import json
import sys
import urllib.request
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from web_panel import WebPanelSunucu  # noqa: E402


def test_web_panel_html_json_ve_mjpeg() -> None:
    sunucu = WebPanelSunucu(host="127.0.0.1", port=0)
    sunucu.baslat()
    try:
        base = f"http://127.0.0.1:{sunucu.gercek_port}"
        kare = np.zeros((120, 160, 3), dtype=np.uint8)
        kare[:, :, 1] = 200
        sunucu.guncelle(
            kare,
            {
                "durum": "TEHLIKE",
                "fps": 23.9,
                "gecikme_ms": 41.8,
                "saglayici": "TIDLExecutionProvider",
                "kare_no": 42,
                "yaya_sayisi": 1,
                "arac_sayisi": 1,
                "ttc_s": 0.95,
                "uyarilar": [{"seviye": "TEHLIKE", "ttc_s": 0.95, "yaya_id": 1, "arac_id": 1}],
                "kaynak": "dizi_001",
            },
        )

        with urllib.request.urlopen(f"{base}/", timeout=3) as resp:
            assert resp.status == 200
            html = resp.read().decode("utf-8")
            assert "Aziz<span>Vision</span>" in html
            assert "/stream.mjpg" in html

        with urllib.request.urlopen(f"{base}/api/durum", timeout=3) as resp:
            assert resp.status == 200
            veri = json.loads(resp.read().decode("utf-8"))
            assert veri["durum"] == "TEHLIKE"
            assert veri["kare_no"] == 42
            assert veri["ttc_s"] == 0.95

        with urllib.request.urlopen(f"{base}/stream.mjpg", timeout=3) as resp:
            assert resp.status == 200
            assert "multipart/x-mixed-replace" in resp.headers.get("Content-Type", "")
            ilk_parca = resp.read(512)
            assert b"--frame" in ilk_parca
            assert b"image/jpeg" in ilk_parca
            assert b"\xff\xd8" in ilk_parca
    finally:
        sunucu.durdur()


def test_web_panel_video_yukleme(tmp_path: Path) -> None:
    import cv2

    ornek_mp4 = tmp_path / "ornek.mp4"
    yazici = cv2.VideoWriter(str(ornek_mp4), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (64, 48))
    for _ in range(4):
        yazici.write(np.zeros((48, 64, 3), dtype=np.uint8))
    yazici.release()
    ham = ornek_mp4.read_bytes()

    yukleme_dir = tmp_path / "yuklenenler"
    sunucu = WebPanelSunucu(host="127.0.0.1", port=0, yukleme_dizini=yukleme_dir)
    sunucu.baslat()
    try:
        base = f"http://127.0.0.1:{sunucu.gercek_port}"
        req = urllib.request.Request(
            f"{base}/api/video-yukle",
            data=ham,
            headers={"Content-Type": "application/octet-stream", "X-Filename": "sokak_test.mp4"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            assert resp.status == 200
            sonuc = json.loads(resp.read().decode("utf-8"))
            assert sonuc["ok"] is True
        bekleyen = sunucu.bekleyen_video_al()
        assert bekleyen is not None and bekleyen.is_file()
        assert sunucu.bekleyen_video_al() is None
    finally:
        sunucu.durdur()
