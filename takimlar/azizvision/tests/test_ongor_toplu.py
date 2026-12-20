"""ongor_toplu (cok yaya, vektorize) ile kisi basina ongor(.., "hibrit") ayni sonucu vermeli."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK / "src"))

from ongoru import PozOngorucu  # noqa: E402


def _gercek_gecmisler(adet: int = 12, T: int = 20):
    """test-seti'deki gercek (JAAD) ve sentetik dizilerden T karelik gecmisler."""
    out = []
    for d in sorted((KOK / "test-seti" / "diziler").glob("dizi_*")):
        veri = json.loads((d / "etiketler.json").read_text(encoding="utf-8"))
        izler = {}
        for k in veri["kareler"]:
            for y in k.get("yayalar", []):
                izler.setdefault(y["id"], []).append(y["eklemler"])
        for iz in izler.values():
            p = np.asarray(iz, dtype=np.float32)
            for s in range(0, len(p) - T + 1, 37):
                out.append(p[s : s + T])
        if len(out) >= adet:
            break
    return out[:adet]


@pytest.mark.parametrize("onnx_var", [True, False])
def test_toplu_tekil_ile_ayni(onnx_var):
    m = KOK / "model"
    ong = PozOngorucu(
        onnx_yolu=m / "simlpe_2d.onnx" if onnx_var else None,
        kalibrasyon_yolu=m / "kalibrasyon.json",
        cpu_only=True,
    )
    gecmisler = _gercek_gecmisler()
    # Hiz sinirlamasini tetiklemek icin bir sicrama ekle
    sicrama = gecmisler[0].copy()
    sicrama[-1, 9] += 400.0
    gecmisler.append(sicrama)
    assert len(gecmisler) >= 5

    toplu = ong.ongor_toplu(gecmisler, fps=20.0)
    for g, (p_t, b_t) in zip(gecmisler, toplu):
        p_s, b_s = ong.ongor(g, mod="hibrit", fps=20.0)
        assert p_t.shape == p_s.shape == (40, 17, 2)
        assert np.abs(p_t - p_s).max() < 1e-2  # piksel
        assert b_t.keys() == b_s.keys()
        for k in b_s:
            assert abs(b_t[k] - b_s[k]) < 1e-3


def test_toplu_bos_liste():
    assert PozOngorucu().ongor_toplu([]) == []


def test_ml_onbellek_ayni_sonuc_ve_model_atlanir():
    """ml_onbellek'e modelin kendi lokal ongorusu verilirse sonuc ayni olmali ve model cagrilmamali."""
    pytest.importorskip("onnxruntime")
    m = KOK / "model"
    ong = PozOngorucu(onnx_yolu=m / "simlpe_2d.onnx", kalibrasyon_yolu=m / "kalibrasyon.json", cpu_only=True)
    gecmisler = _gercek_gecmisler(6)
    ilk = ong.ongor_toplu(gecmisler)
    lokal = list(ong.son_lokal_ml)
    assert len(lokal) == len(gecmisler)

    # Model girdisi (DCT) kisi basina bir kez kurulur: hem tekli hem toplu (tek run) yolda modelin kac kisi
    # icin calistigini sayar.
    cagri = {"n": 0}
    asil = ong._ml_dct_girdi

    def sayac(p):
        cagri["n"] += 1
        return asil(p)

    ong._ml_dct_girdi = sayac
    onbellek = [lokal[0], None, lokal[2], None, lokal[4], None]
    ikinci = ong.ongor_toplu(gecmisler, ml_onbellek=onbellek)
    assert cagri["n"] == 3
    for (a, _), (b, _) in zip(ilk, ikinci):
        np.testing.assert_allclose(a, b, atol=1e-4)
