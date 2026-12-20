"""JAAD gercek-video veri hattinin (pencereleme, yeniden ornekleme, normalizasyon) birim testleri."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK / "training"))
sys.path.insert(0, str(KOK / "src"))

from jaad_poz_pencere import iz_segmentleri, yatay_cevir, yerel_normalize  # noqa: E402


def _yuruyen_iz(n: int = 120, hiz: float = 3.0):
    kare = np.arange(n, dtype=np.int32)
    taban = np.random.default_rng(1).normal(0, 10, (17, 2)).astype(np.float32) + 500
    xy = taban[None] + np.stack([kare * hiz, kare * 0.0], axis=-1)[:, None, :].astype(np.float32)
    guven = np.full((n, 17), 0.9, dtype=np.float32)
    return kare, xy, guven


def test_yeniden_ornekleme_30_to_20_fps_dogrusal_hareketi_korur():
    kare, xy, g = _yuruyen_iz()
    segler = iz_segmentleri(kare, xy, g, 30.0, 20.0, 0.45, 0.35, 3, 2.0)
    assert len(segler) == 1
    kz, poz, _ = segler[0]
    # 20 FPS'te kare araligi 1.5 kaynak kare; x hizi kare basina 3 px -> 4.5 px
    assert np.allclose(np.diff(kz), 1.5)
    assert np.allclose(np.diff(poz[:, 0, 0]), 4.5, atol=1e-3)


def test_uzun_bosluk_izi_boler_kisa_bosluk_doldurulur():
    kare, xy, g = _yuruyen_iz(200)
    g[50:52] = 0.0   # 2 karelik bosluk: doldurulur
    g[120:130] = 0.0  # 10 karelik bosluk: izi boler
    segler = iz_segmentleri(kare, xy, g, 30.0, 20.0, 0.45, 0.35, 3, 2.0)
    assert len(segler) == 2


def test_yerel_normalize_olcegi_yalniz_gecmisten_alir():
    _, xy, _ = _yuruyen_iz(60)
    w = xy.copy()
    w[20:] *= 3.0  # gelecekte olcek degisse de normalizasyon gecmise bagli kalmali
    p1 = yerel_normalize(w, 20)
    p2 = yerel_normalize(xy, 20)
    assert np.allclose(p1[:20], p2[:20], atol=1e-5)
    assert np.allclose(0.5 * (p1[:, 11] + p1[:, 12]), 0.0, atol=1e-5)


def test_yatay_cevirme_iki_kez_kimlik():
    _, xy, _ = _yuruyen_iz(10)
    p = yerel_normalize(xy, 5)
    assert np.allclose(yatay_cevir(yatay_cevir(p)), p)
