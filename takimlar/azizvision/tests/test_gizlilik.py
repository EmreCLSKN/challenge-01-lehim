"""Canli ciktida yuz ve plaka piksellestirme (src/gizlilik.py ve canli.py entegrasyonu)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK / "src"))

import gizlilik  # noqa: E402


def _poz(x: float, y: float, govde: float = 40.0) -> np.ndarray:
    """Ayakta kisi: kalca ortasi (x, y), omuzlar govde kadar yukarida, bas omuzlarin ustunde."""
    p = np.zeros((17, 2), dtype=np.float32)
    p[:, 0], p[:, 1] = x, y
    p[0] = (x, y - 1.45 * govde)                                  # burun
    p[1], p[2] = (x - 3, y - 1.5 * govde), (x + 3, y - 1.5 * govde)  # gozler
    p[3], p[4] = (x - 7, y - 1.45 * govde), (x + 7, y - 1.45 * govde)  # kulaklar
    p[5], p[6] = (x - 12, y - govde), (x + 12, y - govde)
    p[7], p[8] = (x - 14, y - 0.5 * govde), (x + 14, y - 0.5 * govde)
    p[9], p[10] = (x - 15, y), (x + 15, y)
    p[11], p[12] = (x - 8, y), (x + 8, y)
    p[13], p[14] = (x - 8, y + govde), (x + 8, y + govde)
    p[15], p[16] = (x - 8, y + 2 * govde), (x + 8, y + 2 * govde)
    return p


def _kutu(p: np.ndarray) -> tuple:
    return (float(p[:, 0].min() - 4), float(p[:, 1].min() - 12), float(p[:, 0].max() + 4), float(p[:, 1].max() + 4))


def _icinde(kutu, nokta) -> bool:
    return kutu[0] <= nokta[0] <= kutu[2] and kutu[1] <= nokta[1] <= kutu[3]


def test_yuz_kutusu_bas_eklemlerini_kapsar_govdeyi_kapsamaz():
    p = _poz(200, 200)
    k = gizlilik.yuz_kutulari([_kutu(p)], [p], [np.ones(17, np.float32)])[0]
    assert all(_icinde(k, p[i]) for i in range(5))
    assert not _icinde(k, p[11]) and not _icinde(k, p[5] + (0, 6))  # kalca ve omuz alti disarida


def test_yuz_eklemi_yoksa_omuz_ustu_o_da_yoksa_kutu_ustu():
    p = _poz(200, 200)
    g = np.ones(17, np.float32)
    g[:5] = 0.0  # arkasi donuk: bas eklemleri guvensiz
    k = gizlilik.yuz_kutulari([_kutu(p)], [p], [g])[0]
    assert _icinde(k, p[0]) and k[3] <= p[5][1] + 1.0  # bas bolgesi, omuz hizasinin ustu
    g[:] = 0.0
    b = _kutu(p)
    k2 = gizlilik.yuz_kutulari([b], [p], [g])[0]
    assert k2[1] <= b[1] + 1.0 and k2[3] < b[1] + 0.35 * (b[3] - b[1])  # kisi kutusunun ustu


def test_gizle_yalniz_kutuyu_degistirir_hucreler_merkez_pikseli_tasir():
    rng = np.random.default_rng(0)
    kare = rng.integers(0, 256, (120, 160, 3), dtype=np.uint8)
    orj = kare.copy()
    gizlilik.gizle(kare, np.array([[40, 30, 80, 70]], np.float32), [8])
    roi, roi_orj = kare[30:70, 40:80], orj[30:70, 40:80]
    for y in range(0, 40, 8):
        for x in range(0, 40, 8):
            hucre = roi[y:y + 8, x:x + 8].reshape(-1, 3)
            assert np.all(hucre == roi_orj[y + 4, x + 4])  # tek renk = hucre merkez pikseli
    disari = np.ones(kare.shape[:2], bool)
    disari[30:70, 40:80] = False
    assert np.array_equal(kare[disari], orj[disari])
    assert np.mean(np.all(roi == roi_orj, axis=-1)) < 0.02


def _bolge_maskesi(bolgeler, h, w):
    m = np.zeros((h, w), bool)
    for x1, y1, x2, y2, _c, _y in bolgeler:
        m[y1:y2, x1:x2] = True
    return m


def test_mozaik_kutulari_kapsar_kare_icinde_kalir_kucugu_atlar():
    kutular = np.array([[40, 30, 61, 55], [150, 100, 175, 130], [-10, -5, 12, 20], [5, 5, 6, 6]], np.float32)
    hucre = gizlilik.hucre_boyu(kutular, [False, False, True, False])
    assert all(c in (4, 8, 16, 32) for c in hucre.tolist())
    bolgeler = gizlilik.mozaik_kutulari(kutular, hucre, 120, 160)
    assert len(bolgeler) == 3  # 1 px kutu atlandi
    for (x1, y1, x2, y2, c, _y), (a, b, c_, d) in zip(bolgeler, ((40, 30, 61, 55), (150, 100, 160, 120), (0, 0, 12, 20))):
        assert 0 <= x1 <= a and 0 <= y1 <= b and c_ <= x2 <= 160 and d <= y2 <= 120  # kutuyu kapsar, kare icinde
        assert (x2 - x1) % c == 0 and (y2 - y1) % c == 0 and x2 - x1 < (c_ - a) + c + (a - x1)
    rng = np.random.default_rng(3)
    kare = rng.integers(0, 256, (120, 160, 3), dtype=np.uint8)
    orj = kare.copy()
    gizlilik.gizle(kare, kutular, hucre)
    for x1, y1, x2, y2 in ((40, 30, 61, 55), (150, 100, 160, 120), (0, 0, 12, 20)):
        assert np.any(kare[y1:y2, x1:x2] != orj[y1:y2, x1:x2], axis=-1).mean() > 0.9
    uzak = ~_bolge_maskesi(bolgeler, 120, 160)
    assert np.array_equal(kare[uzak], orj[uzak])


def test_dst_yolu_atama_yolu_ve_bitisik_olmayan_kare_ayni_sonuc(monkeypatch):
    rng = np.random.default_rng(5)
    buyuk = rng.integers(0, 256, (120, 200, 3), dtype=np.uint8)
    kutular = np.array([[40, 30, 70, 64], [100, 80, 158, 118], [-6, 90, 20, 130]], np.float32)
    hucre = gizlilik.hucre_boyu(kutular, [False, True, False])
    a = buyuk[:, 20:180].copy()
    gizlilik.gizle(a, kutular, hucre)
    monkeypatch.setattr(gizlilik, "_DST_YERINDE", False)
    b = buyuk[:, 20:180].copy()
    gizlilik.gizle(b, kutular, hucre)
    monkeypatch.setattr(gizlilik, "_DST_YERINDE", None)
    c = buyuk.copy()
    gorunum = c[:, 20:180]  # bitisik degil: atama yoluna duser, yine yerinde
    assert not gorunum.flags.c_contiguous
    gizlilik.gizle(gorunum, kutular, hucre)
    assert np.array_equal(a, b) and np.array_equal(a, c[:, 20:180])
    assert np.array_equal(c[:, :20], buyuk[:, :20]) and np.array_equal(c[:, 180:], buyuk[:, 180:])
    assert not np.array_equal(a, buyuk[:, 20:180])


def test_kenara_tasan_kareyi_kaplayan_ve_kucuk_kutular_guvenli():
    kare = np.full((50, 50, 3), 7, np.uint8)
    gizlilik.gizle(kare, np.array([[-20, -20, 10, 10], [45, 45, 90, 90], [5, 5, 6, 6]], np.float32), [4, 4, 4])
    assert kare.shape == (50, 50, 3)
    # kareyi tumden kaplayan kutu, kareye sigmayan iri hucre: hucre kuculur, tum kare kapsanir
    bolgeler = gizlilik.mozaik_kutulari(np.array([[-5, -5, 60, 60]], np.float32), [32], 50, 50)
    (x1, y1, x2, y2, c, _y), = bolgeler
    assert (x1, y1, x2, y2) == (0, 0, 50, 50) and 50 % c == 0
    rng = np.random.default_rng(2)
    k = rng.integers(0, 256, (50, 50, 3), dtype=np.uint8)
    o = k.copy()
    gizlilik.mozaikle(k, bolgeler)
    assert np.any(k != o, axis=-1).mean() > 0.6


def test_plaka_bandi_aracin_alt_bolumu_bisiklet_haric():
    assert gizlilik.plakali("car") and gizlilik.plakali("motorcycle") and not gizlilik.plakali("bicycle")
    b = gizlilik.plaka_kutulari([(100, 100, 300, 200)], ["car"])[0]
    assert b[0] == 100 and b[2] == 300 and 145 <= b[1] <= 155 and 190 <= b[3] <= 200  # tampon/bagaj bandi


def test_plaka_yumusak_bulaniklik_yalniz_hucre_merkezine_bagli():
    """Geri dondurulemezlik: hucrelerin merkez disindaki pikselleri degisse de cikti ayni."""
    rng = np.random.default_rng(7)
    a = rng.integers(0, 256, (120, 160, 3), dtype=np.uint8)
    b = rng.integers(0, 256, (120, 160, 3), dtype=np.uint8)
    b[44:72:8, 36:96:8] = a[44:72:8, 36:96:8]  # yalniz 8x8 hucre merkezleri ortak
    b[:40], b[72:], b[:, :32], b[:, 96:] = a[:40], a[72:], a[:, :32], a[:, 96:]
    assert not np.array_equal(a, b)
    oa, ob = a.copy(), b.copy()
    kutu = np.array([[32, 40, 96, 72]], np.float32)
    gizlilik.gizle(oa, kutu, [8], [True])
    gizlilik.gizle(ob, kutu, [8], [True])
    assert np.array_equal(oa[40:72, 32:96], ob[40:72, 32:96])
    assert np.any(oa[40:72, 32:96] != a[40:72, 32:96], axis=-1).mean() > 0.98
    disari = np.ones(a.shape[:2], bool)
    disari[40:72, 32:96] = False
    assert np.array_equal(oa[disari], a[disari])


def _canli_kos(gizli_acik: bool, hayalet: bool = False):
    pytest.importorskip("onnxruntime")
    import canli
    from guvenlik import GuvenlikMotoru
    from ongoru import PozOngorucu
    from takipci import CokluTakipci

    canli.GIZLILIK = gizli_acik
    ong = PozOngorucu(onnx_yolu=KOK / "model" / "simlpe_2d.onnx", tidl_dizin=KOK / "model" / "yok_tidl",
                      kalibrasyon_yolu=KOK / "model" / "kalibrasyon.json", cpu_only=True, fps=20.0)
    tak = CokluTakipci(pencere=canli.IZ_PENCERE, iou_esigi=0.18)
    guv = GuvenlikMotoru(fps=canli.TAHMIN_FPS)
    rng = np.random.default_rng(1)
    g = np.ones(17, np.float32)
    if not hayalet:  # 8 eklem guvensiz: hayalet siluet cizilmez (yuz bolgesine yalniz gizleme dokunur)
        g[7:11] = 0.0
        g[13:17] = 0.0
    son = None
    for k in range(8):
        kare = rng.integers(0, 256, (360, 640, 3), dtype=np.uint8)
        p = _poz(200 + 2 * k, 200)
        orj = kare.copy()
        out, _ = canli._hud_ve_panel_isle(kare, k, k / 20.0, [(_kutu(p), p, g)],
                                          [((420.0, 220.0, 600.0, 330.0), "car")], tak, ong, guv, 20.0, "test",
                                          0.0, arac_aralik=1)
        son = (orj, out, p)
    ara = rng.integers(0, 256, (360, 640, 3), dtype=np.uint8)
    ara_orj = ara.copy()
    ara_out, _ = canli._ara_kare_isle(ara, 8, tak, 0.0, "test")
    return son, (ara_orj, ara_out), tak


def _degisen(orj, out, kutu) -> float:
    x1, y1, x2, y2 = [int(round(v)) for v in kutu]
    return float(np.mean(np.any(orj[y1:y2, x1:x2] != out[y1:y2, x1:x2], axis=-1)))


def test_canli_tam_ve_ara_karede_yuz_ve_plaka_gizlenir():
    (orj, out, p), (ara_orj, ara_out), _ = _canli_kos(True)
    yuz = gizlilik.yuz_kutulari([_kutu(p)], [p], [np.ones(17, np.float32)])[0]
    ic = (yuz[0] + 2, yuz[1] + 2, yuz[2] - 2, yuz[3] - 2)
    assert _degisen(orj, out, ic) > 0.98
    assert _degisen(orj, out, (430, 285, 590, 322)) > 0.98       # plaka bandi
    assert _degisen(orj, out, (440, 60, 600, 120)) == 0.0         # kimse yok: dokunulmaz
    assert _degisen(ara_orj, ara_out, ic) > 0.98                  # ara kare (kaydirilmis kutu)
    assert _degisen(ara_orj, ara_out, (430, 285, 590, 322)) > 0.98


def test_canli_gizlilik_kapaliyken_yuz_degismez():
    try:
        (orj, out, p), (ara_orj, ara_out), _ = _canli_kos(False)
    finally:
        import canli
        canli.GIZLILIK = True
    yuz = gizlilik.yuz_kutulari([_kutu(p)], [p], [np.ones(17, np.float32)])[0]
    ic = (yuz[0] + 2, yuz[1] + 2, yuz[2] - 2, yuz[3] - 2)
    assert _degisen(orj, out, ic) == 0.0 and _degisen(ara_orj, ara_out, ic) == 0.0


def test_hayalet_kaynagi_gizlenmis_kareden():
    """Hayalet kisinin kendi pikselinden kurulur: kaynak (ham) karede yuz zaten piksellenmis olmali."""
    (orj, _out, p), _, tak = _canli_kos(True, hayalet=True)
    katman = tak.cizim_onbellek["katman"]
    assert katman.sayi > 0  # hayalet cizildi
    yuz = gizlilik.yuz_kutulari([_kutu(p)], [p], [np.ones(17, np.float32)])[0]
    assert _degisen(orj, katman.ham, (yuz[0] + 2, yuz[1] + 2, yuz[2] - 2, yuz[3] - 2)) > 0.98
