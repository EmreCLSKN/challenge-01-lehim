"""Hizli Singer kok ongorucusu ve uyarlanir olcum gurultusu testleri."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ongoru import SingerKalman2D, olcum_gurultusu_tahmini, singer_kok_ongor  # noqa: E402


def _yavas_referans(kok, dt, N, alpha, sigma_a, r):
    kf = SingerKalman2D(alpha=alpha, sigma_a=sigma_a, r=r)
    for i in range(kok.shape[0]):
        kf.guncelle(i * dt, float(kok[i, 0]), float(kok[i, 1]))
    return np.array([kf.ongor((j + 1) * dt)[0] for j in range(N)], dtype=np.float32)


def test_hizli_singer_yavas_sinifla_ayni():
    rng = np.random.default_rng(0)
    for _ in range(20):
        t = np.arange(20) / 20.0
        kok = np.stack([200 + 40 * t + rng.normal(0, 1.5, 20), 150 + 25 * t ** 2 + rng.normal(0, 1.5, 20)], -1)
        alpha, sigma_a, r = rng.uniform(1.5, 2.5), rng.uniform(2, 30), rng.uniform(0.5, 20)
        hizli = singer_kok_ongor(kok, 0.05, 40, alpha=alpha, sigma_a=sigma_a, r=r)
        yavas = _yavas_referans(kok, 0.05, 40, alpha, sigma_a, r)
        assert hizli.shape == (40, 2)
        assert np.abs(hizli - yavas).max() < 1e-3


def test_olcum_gurultusu_artan_gurultuyle_artar():
    rng = np.random.default_rng(1)
    t = np.arange(20) / 20.0
    temiz = np.stack([100 + 30 * t, 120 + 10 * t], -1)
    r_dusuk = olcum_gurultusu_tahmini(temiz + rng.normal(0, 0.5, temiz.shape))
    r_yuksek = olcum_gurultusu_tahmini(temiz + rng.normal(0, 4.0, temiz.shape))
    assert r_yuksek > r_dusuk > 0.0
    # Gurultusuz dogrusal harekette taban degere duser
    assert abs(olcum_gurultusu_tahmini(temiz) - 2.0 * 0.25) < 1e-9
