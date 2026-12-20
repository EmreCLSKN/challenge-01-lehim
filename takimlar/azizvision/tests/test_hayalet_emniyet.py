"""Iz sureksizligi sifirlamasi ve canli hayalet emniyet siniri."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ongoru import makul_gelecek  # noqa: E402
from takipci import YayaIzi  # noqa: E402


def _poz(x: float, y: float, govde: float = 40.0) -> np.ndarray:
    p = np.zeros((17, 2), dtype=np.float32)
    p[:, 0], p[:, 1] = x, y
    p[5], p[6] = (x - 10, y - govde), (x + 10, y - govde)
    p[11], p[12] = (x - 8, y), (x + 8, y)
    p[15], p[16] = (x - 8, y + 2 * govde), (x + 8, y + 2 * govde)
    p[0] = (x, y - 1.4 * govde)
    return p


G = np.ones(17, dtype=np.float32)


def test_kimlik_karismasinda_gecmis_sifirlanir():
    iz = YayaIzi(1, (0, 0, 1, 1), 0)
    for k in range(10):
        iz.ekle(k / 30, k, (0, 0, 1, 1), _poz(100 + 2 * k, 200), G)
    assert len(iz.poz_tampon) == 10 and iz.sifirlama_sayisi == 0
    iz.ekle(10 / 30, 10, (0, 0, 1, 1), _poz(300, 200), G)  # 5 govde sicrama: baska kisi
    assert iz.sifirlama_sayisi == 1 and len(iz.poz_tampon) == 1
    iz.ekle(11 / 30, 11, (0, 0, 1, 1), _poz(302, 200, govde=90.0), G)  # olcek x2.25
    assert iz.sifirlama_sayisi == 2


def test_normal_yuruyus_ve_kisa_kayip_sifirlamaz():
    iz = YayaIzi(1, (0, 0, 1, 1), 0)
    for k in range(10):
        iz.ekle(k / 30, k, (0, 0, 1, 1), _poz(100 + 3 * k, 200), G)
    iz.ekle(13 / 30, 13, (0, 0, 1, 1), _poz(100 + 3 * 13, 200), G)  # 3 kare kayip sonrasi
    assert iz.sifirlama_sayisi == 0 and len(iz.poz_tampon) == 11


def test_makul_gelecek_hiz_ve_boy_sinirlar():
    m = _poz(100, 200)
    N, dt, olcek = 40, 1 / 30, 40.0
    gel = np.stack([_poz(100 + 50 * (i + 1), 200 - 30 * (i + 1), govde=40 * (1 + 0.1 * i)) for i in range(N)])
    s = makul_gelecek(gel, m, dt, olcek)
    kok = 0.5 * (s[:, 11] + s[:, 12])
    t = np.arange(1, N + 1) * dt
    assert np.all(np.linalg.norm(kok - 0.5 * (m[11] + m[12]), axis=-1) <= 4.0 * olcek * t + 1e-3)
    yay = lambda p: np.sqrt(((p - 0.5 * (p[11] + p[12])) ** 2).sum(-1).mean())
    assert all(0.8 - 1e-4 <= yay(s[i]) / yay(m) <= 1.25 + 1e-4 for i in range(N))


def test_makul_gelecek_dikey_ucusu_sinirlar():
    """Gurultulu dikey hiz hayaleti havaya ucurmasin: dikey kok hizi <= V_DIKEY_GORSEL govde/sn."""
    from ongoru import V_DIKEY_GORSEL, makul_gelecek_toplu
    m = _poz(100, 200)
    N, dt, olcek = 40, 1 / 20, 40.0
    gel = np.stack([_poz(100, 200 - 4 * (i + 1)) for i in range(N)])  # 80 px/s = 2 govde/s yukari
    t = np.arange(1, N + 1) * dt
    for s in (makul_gelecek(gel, m, dt, olcek), makul_gelecek_toplu(gel[None], m[None], dt, np.array([olcek]))[0]):
        dy = 0.5 * (s[:, 11, 1] + s[:, 12, 1]) - 200
        assert np.all(np.abs(dy) <= V_DIKEY_GORSEL * olcek * t + 1e-3)


def test_makul_gelecek_makul_ongoruye_dokunmaz():
    m = _poz(100, 200)
    gel = np.stack([_poz(100 + 1.5 * (i + 1), 200) for i in range(40)])
    np.testing.assert_allclose(makul_gelecek(gel, m, 1 / 30, 40.0), gel, atol=1e-4)
