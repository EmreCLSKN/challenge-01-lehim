"""Sahte ONNX modeliyle canlı demo karar hattının uçtan uca testi (G-23).

Gerçek bir onnxruntime oturumu (degerlendir.oturum_ac, CPU) ve gerçek önişleme
(onisleme.dizi_hazirla) kullanılır; yalnızca model sahtedir. Model, kartta beklenen biçimdedir:
giriş (1, 3, 224, 224) float32, çıkış 4 ham logit (Softmax yok), opset 13.

Sahte modelin kuralı (kanal ortalamalarından):
  pet          = 10 · (R - G)   -> kırmızı nesne "pet"         -> "DOA'ya uygun"
  kagit-karton = 10 · (B - G)   -> mavi nesne "kagit-karton"    -> "mavi kutuya"

onnx ya da onnxruntime kurulu değilse testler atlanır. Çalıştırma (takım klasöründen):
  python3 -m unittest discover -s tests
"""
from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import karar  # noqa: E402
import onisleme  # noqa: E402
from canli_mantik import CanliKarar, KareKapisi, Oylama, kirp  # noqa: E402

EKSIK_PAKET = [ad for ad in ("onnx", "onnxruntime") if importlib.util.find_spec(ad) is None]
ONNX_VAR = not EKSIK_PAKET
SINIFLAR = ["pet", "cam", "metal", "kagit-karton"]
# Zemin ImageNet ortalama rengidir: normalizasyondan sonra ~0, logitlere katkısı yok.
ARKA_PLAN = (124, 116, 104)
# Normalizasyondan sonra üç kanalda da aynı değer (z ≈ 1.5): R = G = B, logitler ~0.
NOTR_NESNE = (211, 202, 190)


def sahte_model_yaz(yol: Path, cikis_sayisi: int = 4) -> None:
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    W = np.zeros((3, cikis_sayisi), dtype=np.float32)
    W[:, 0] = [10, -10, 0]   # pet: R - G
    if cikis_sayisi > 3:
        W[:, 3] = [0, -10, 10]  # kagit-karton: B - G
    b = np.zeros(cikis_sayisi, dtype=np.float32)
    graf = helper.make_graph(
        [helper.make_node("GlobalAveragePool", ["x"], ["p"]),
         helper.make_node("Flatten", ["p"], ["f"]),
         helper.make_node("MatMul", ["f", "W"], ["m"]),
         helper.make_node("Add", ["m", "b"], ["logit"])],
        "sahte_doa",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, 224, 224])],
        [helper.make_tensor_value_info("logit", TensorProto.FLOAT, [1, cikis_sayisi])],
        [numpy_helper.from_array(W, "W"), numpy_helper.from_array(b, "b")],
    )
    model = helper.make_model(graf, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, str(yol))


def kare(renk: tuple[int, int, int] | None) -> np.ndarray:
    """120x160 RGB ışık kutusu karesi; renk verilirse ortada bir nesne."""
    rgb = np.empty((120, 160, 3), dtype=np.uint8)
    rgb[:] = ARKA_PLAN
    if renk is not None:
        rgb[30:90, 40:120] = renk
    return rgb


@unittest.skipUnless(ONNX_VAR, f"eksik paket: {', '.join(EKSIK_PAKET)}")
class SahteOnnxUctanUcaTesti(unittest.TestCase):
    def setUp(self):
        from degerlendir import oturum_ac

        self.gecici = tempfile.TemporaryDirectory()
        tmp = Path(self.gecici.name)
        sahte_model_yaz(tmp / "sahte.onnx")
        self.oturum, self.saglayici = oturum_ac(tmp / "sahte.onnx", tmp / "artifacts-yok")
        self.girdi = self.oturum.get_inputs()[0].name

    def tearDown(self):
        self.gecici.cleanup()

    def oynat(self, kareler: list[np.ndarray], esik=None) -> list[dict]:
        kapi = KareKapisi(sabit_kare=3)
        kapi.referans_al(kare(None))
        ck = CanliKarar(SINIFLAR, {"T": 1.0, "esik": esik}, kapi, Oylama(5))
        durumlar = []
        for rgb in kareler:
            durumlar.append(ck.isle(rgb, lambda kutu, r=rgb: self.oturum.run(
                None, {self.girdi: onisleme.dizi_hazirla(kirp(r, kutu))})[0]))
        return durumlar

    def test_cpu_saglayicisi_acilir(self):
        self.assertEqual(self.saglayici, "CPUExecutionProvider")

    def test_kirmizi_nesne_doaya_uygun(self):
        son = self.oynat([kare(None)] * 3 + [kare((220, 40, 40))] * 10)[-1]
        self.assertEqual(son["anlik_sinif"], "pet")
        self.assertEqual(son["karar"], karar.KARAR_DOA)
        self.assertGreater(son["guven"], 0.9)

    def test_mavi_nesne_mavi_kutuya(self):
        son = self.oynat([kare((40, 40, 220))] * 10)[-1]
        self.assertEqual(son["anlik_sinif"], "kagit-karton")
        self.assertEqual(son["karar"], karar.KARAR_MAVI)

    def test_tam_dongu_bos_nesne_karar_bos(self):
        akis = [kare(None)] * 3 + [kare((220, 40, 40))] * 8 + [kare(None)] * 3
        durumlar = self.oynat(akis)
        self.assertEqual([d["durum"] for d in durumlar[:3]], ["bos"] * 3)
        self.assertIn(karar.KARAR_DOA, [d["karar"] for d in durumlar[3:11]])
        self.assertEqual(durumlar[-1]["durum"], "bos")
        self.assertIsNone(durumlar[-1]["karar"])
        cikarimlar = [d for d in durumlar if d["cikarim_yapildi"]]
        self.assertTrue(cikarimlar)
        self.assertTrue(all(d["durum"] == "sabit" for d in cikarimlar))

    def test_notr_nesne_esikle_emin_degilim(self):
        # Normalize R = G = B: logitler ~0, enerji ~ -log 4 ≈ -1.39 > -3 eşiği; güven ~0.25.
        son = self.oynat([kare(NOTR_NESNE)] * 10, esik=-3.0)[-1]
        self.assertEqual(son["karar"], karar.KARAR_EMIN_DEGIL)
        self.assertLess(son["guven"], 0.5)

    def test_sinif_sayisi_uyusmayan_model_hata_verir(self):
        from degerlendir import oturum_ac

        yol = Path(self.gecici.name) / "yanlis.onnx"
        sahte_model_yaz(yol, cikis_sayisi=3)
        self.oturum, _ = oturum_ac(yol, Path(self.gecici.name) / "artifacts-yok")
        kareler = [kare((220, 40, 40))] * 4
        with self.assertRaises(ValueError):
            self.oynat(kareler)


if __name__ == "__main__":
    unittest.main()
