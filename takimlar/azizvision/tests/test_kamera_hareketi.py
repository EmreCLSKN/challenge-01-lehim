"""KameraHareketi: bilinen titreme donusumunu goruntuden geri kestirebilmeli; izler dogru tasinmali."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK / "src"))

from kamera_hareketi import KameraHareketi, afin_uygula  # noqa: E402
from ongoru import SingerKalman2D  # noqa: E402
from takipci import CokluTakipci  # noqa: E402


def _dokulu_sahne(W=640, H=360, seed=0):
    rng = np.random.default_rng(seed)
    img = np.full((H, W, 3), 90, np.uint8)
    for _ in range(160):
        x, y = int(rng.integers(0, W)), int(rng.integers(0, H))
        r = int(rng.integers(3, 14))
        cv2.rectangle(img, (x, y), (x + r, y + r), tuple(int(c) for c in rng.integers(0, 255, 3)), -1)
    return img


def test_bilinen_otelemeyi_ve_donmeyi_kestirir():
    img = _dokulu_sahne()
    H, W = img.shape[:2]
    M_gercek = cv2.getRotationMatrix2D((W / 2, H / 2), 0.4, 1.0)
    M_gercek[:, 2] += (6.0, -3.5)
    kayik = cv2.warpAffine(img, M_gercek, (W, H), borderMode=cv2.BORDER_REFLECT)
    kh = KameraHareketi(olcek_genislik=640)
    kh.guncelle(img)
    M = kh.guncelle(kayik)
    assert kh.son_gecerli
    noktalar = np.array([[100.0, 80.0], [500.0, 300.0], [320.0, 180.0]])
    assert np.abs(afin_uygula(M, noktalar) - afin_uygula(M_gercek, noktalar)).max() < 0.6


def test_sabit_kamerada_esik_altinda_kalir():
    img = _dokulu_sahne(seed=1)
    kh = KameraHareketi(olcek_genislik=640)
    for _ in range(12):
        kh.guncelle(img)
    assert not kh.titreme_var
    assert kh.titreme_rms_px < 0.1


def test_titreyen_kamerada_esik_asilir():
    img = _dokulu_sahne(seed=2)
    H, W = img.shape[:2]
    kh = KameraHareketi(olcek_genislik=640)
    rng = np.random.default_rng(3)
    for _ in range(12):
        M = np.array([[1.0, 0.0, rng.normal(0, 4)], [0.0, 1.0, rng.normal(0, 4)]])
        kh.guncelle(cv2.warpAffine(img, M, (W, H), borderMode=cv2.BORDER_REFLECT))
    assert kh.titreme_var


def test_takipci_izleri_donusturulur():
    tk = CokluTakipci(pencere=20)
    poz = np.tile(np.array([[300.0, 200.0]], np.float32), (17, 1))
    poz[11] = (295, 250); poz[12] = (305, 250)
    for i in range(3):
        tk.guncelle(i * 0.05, i, [((280, 150, 320, 300), poz + i * 2, np.ones(17, np.float32))], [])
    iz = next(iter(tk.yayalar.values()))
    once = iz.gecmis_dizi().copy()
    kok_once = iz.kok_filtre.konum
    M = np.array([[1.0, 0.0, 10.0], [0.0, 1.0, -4.0]])
    tk.kamera_hareketi_uygula(M)
    assert np.allclose(iz.gecmis_dizi(), once + np.array([10.0, -4.0], np.float32), atol=1e-4)
    assert np.allclose(iz.kok_filtre.konum, (kok_once[0] + 10.0, kok_once[1] - 4.0), atol=1e-6)


def test_kalman_donusumu_hizi_dondurur():
    kf = SingerKalman2D()
    for i in range(10):
        kf.guncelle(i * 0.05, 100.0 + 5 * i, 50.0)
    vx, vy = kf.hiz
    th = np.deg2rad(90.0)
    kf.donustur(np.array([[np.cos(th), -np.sin(th), 0.0], [np.sin(th), np.cos(th), 0.0]]))
    vx2, vy2 = kf.hiz
    assert abs(vx2 - (-vy)) < 1e-6 and abs(vy2 - vx) < 1e-6
