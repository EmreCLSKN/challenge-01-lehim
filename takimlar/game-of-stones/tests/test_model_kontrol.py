"""src/model_kontrol.py testleri: model/model.onnx sözleşmesi (G-26 çıktısı, G-32 girdisi).

Saf numpy denetimleri her ortamda çalışır. Sahte ONNX modeli gerektiren testler onnx ve
onnxruntime kurulu değilse atlanır.
"""
from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import model_kontrol as mk  # noqa: E402

EKSIK_PAKET = [ad for ad in ("onnx", "onnxruntime") if importlib.util.find_spec(ad) is None]
ONNX_VAR = not EKSIK_PAKET
SINIFLAR = ["pet", "cam", "metal", "kagit-karton"]

# Sahte modelin kuralı (normalize kanal ortalamaları r, g, b üzerinden):
#   pet = r-g-b (kırmızı), cam = g-r-b (yeşil), metal = r+g+b (beyaz), kagit-karton = b-r-g (mavi)
AGIRLIK = {"pet": [1, -1, -1], "cam": [-1, 1, -1], "metal": [1, 1, 1], "kagit-karton": [-1, -1, 1]}
RENK = {"pet": (255, 0, 0), "cam": (0, 255, 0), "metal": (255, 255, 255), "kagit-karton": (0, 0, 255)}


def seviyeler(bulgular, kontrol: str) -> list[str]:
    return [b.seviye for b in bulgular if b.kontrol == kontrol]


class GuvenliYolTesti(unittest.TestCase):
    def test_kok_icindeki_yol_cozulur(self):
        with tempfile.TemporaryDirectory() as tmp:
            kok = Path(tmp).resolve()
            self.assertEqual(mk.guvenli_yol("model/model.onnx", kok), kok / "model" / "model.onnx")
            self.assertEqual(mk.guvenli_yol(kok / "a.json", kok), kok / "a.json")

    def test_kok_disina_cikan_yol_reddedilir(self):
        with tempfile.TemporaryDirectory() as tmp:
            kok = Path(tmp).resolve()
            for yol in ("../disari.json", "/etc/passwd", "model/../../disari.onnx"):
                with self.assertRaises(ValueError):
                    mk.guvenli_yol(yol, kok)


class CiktiDenetimiTesti(unittest.TestCase):
    def test_ham_logit_tamam(self):
        logit = np.array([[3.0, -1.0, 0.5, -2.0], [-1.0, 4.0, 0.0, 1.0]])
        b = mk.cikti_denetle(logit, 4)
        self.assertNotIn(mk.HATA, [x.seviye for x in b])

    def test_sinif_sayisi_uyusmazsa_hata(self):
        b = mk.cikti_denetle(np.zeros((2, 1000)), 4)
        self.assertEqual(seviyeler(b, "cikti_boyutu"), [mk.HATA])

    def test_nan_logit_hata(self):
        b = mk.cikti_denetle(np.array([[1.0, np.nan, 0.0, 0.0]]), 4)
        self.assertEqual(seviyeler(b, "sonlu_deger"), [mk.HATA])

    def test_olasilik_gibi_cikti_softmax_hatasi(self):
        # Her satır [0, 1] aralığında ve toplamı 1: model sonunda Softmax var demektir.
        olasilik = np.array([[0.7, 0.1, 0.1, 0.1], [0.05, 0.05, 0.8, 0.1]])
        b = mk.cikti_denetle(olasilik, 4)
        self.assertEqual(seviyeler(b, "softmaxsiz_cikti"), [mk.HATA])


class SiraDenetimiTesti(unittest.TestCase):
    def test_dogru_sira_tamam(self):
        gercek = [0, 1, 2, 3] * 3
        self.assertEqual(mk.sira_denetle(gercek, list(gercek), SINIFLAR).seviye, mk.TAMAM)

    def test_karisik_sira_hata_ve_dogru_sirayi_soyler(self):
        # Model cam ile metal çıkışlarını ters sırada vermiş.
        gercek = [0, 1, 2, 3] * 3
        tahmin = [{1: 2, 2: 1}.get(g, g) for g in gercek]
        b = mk.sira_denetle(gercek, tahmin, SINIFLAR)
        self.assertEqual(b.seviye, mk.HATA)
        self.assertIn("pet, metal, cam, kagit-karton", b.mesaj)

    def test_zayif_ama_dogru_sirali_model_hata_degil(self):
        # Eğitimi zayıf model: yer yer yanılıyor ama başka bir sıra daha iyi açıklamıyor.
        gercek = [0, 1, 2, 3] * 3
        tahmin = list(gercek)
        tahmin[1], tahmin[6] = 3, 0
        self.assertNotEqual(mk.sira_denetle(gercek, tahmin, SINIFLAR).seviye, mk.HATA)


class EsikDenetimiTesti(unittest.TestCase):
    def test_varsayilan_tamam(self):
        self.assertNotIn(mk.HATA, [b.seviye for b in mk.esik_denetle({"T": 1.0, "esik": None})])

    def test_esik_kapaliysa_uyari(self):
        self.assertEqual(seviyeler(mk.esik_denetle({"T": 1.0, "esik": None}), "esik"), [mk.UYARI])

    def test_sayi_olmayan_esik_hata(self):
        self.assertEqual(seviyeler(mk.esik_denetle({"T": 1.0, "esik": "yarim"}), "esik"), [mk.HATA])

    def test_gecersiz_T_hata(self):
        self.assertEqual(seviyeler(mk.esik_denetle({"T": 0.0, "esik": -3.0}), "sicaklik"), [mk.HATA])


def sahte_model_yaz(yol: Path, sira=tuple(SINIFLAR), softmax=False, opset=13, boyut=224) -> None:
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    W = np.array([AGIRLIK[s] for s in sira], dtype=np.float32).T  # (3, sınıf)
    dugumler = [helper.make_node("GlobalAveragePool", ["x"], ["p"]),
                helper.make_node("Flatten", ["p"], ["f"]),
                helper.make_node("MatMul", ["f", "W"], ["m"]),
                helper.make_node("Add", ["m", "b"], ["z"])]
    dugumler.append(helper.make_node("Softmax" if softmax else "Identity", ["z"], ["logit"]))
    graf = helper.make_graph(
        dugumler, "sahte",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, boyut, boyut])],
        [helper.make_tensor_value_info("logit", TensorProto.FLOAT, [1, len(sira)])],
        [numpy_helper.from_array(W, "W"), numpy_helper.from_array(np.zeros(len(sira), np.float32), "b")],
    )
    model = helper.make_model(graf, opset_imports=[helper.make_opsetid("", opset)])
    model.ir_version = 8
    onnx.save(model, str(yol))


@unittest.skipUnless(ONNX_VAR, f"eksik paket: {', '.join(EKSIK_PAKET)}")
class SahteModelDenetimiTesti(unittest.TestCase):
    def setUp(self):
        from PIL import Image

        self.gecici = tempfile.TemporaryDirectory()
        self.kok = Path(self.gecici.name)
        (self.kok / "siniflar.txt").write_text("\n".join(SINIFLAR) + "\n", encoding="utf-8")
        (self.kok / "esik.json").write_text(json.dumps({"T": 1.0, "esik": -3.0}), encoding="utf-8")
        for sinif, renk in RENK.items():
            klasor = self.kok / "goruntuler" / sinif
            klasor.mkdir(parents=True)
            for i in range(3):
                Image.new("RGB", (64, 48), renk).save(klasor / f"{sinif}-n{i}_1.png")

    def tearDown(self):
        self.gecici.cleanup()

    def denetle(self, **model_ayari):
        yol = self.kok / "model.onnx"
        sahte_model_yaz(yol, **model_ayari)
        return mk.denetle(yol, self.kok / "siniflar.txt", self.kok / "esik.json",
                          self.kok, artifacts=self.kok / "artifacts-yok", ornek=3)

    def test_uygun_model_hatasiz(self):
        b = self.denetle()
        self.assertEqual([x for x in b if x.seviye == mk.HATA], [])
        self.assertEqual(seviyeler(b, "sinif_sirasi"), [mk.TAMAM])
        self.assertEqual(mk.cikis_kodu(b), 0)

    def test_softmaxli_model_hata(self):
        b = self.denetle(softmax=True)
        self.assertIn(mk.HATA, seviyeler(b, "softmax_dugumu"))
        self.assertEqual(mk.cikis_kodu(b), 1)

    def test_yanlis_opset_hata(self):
        self.assertEqual(seviyeler(self.denetle(opset=17), "opset"), [mk.HATA])

    def test_yanlis_giris_boyutu_hata(self):
        # Önişleme 224 verir; 256 bekleyen model çalıştırılmaz, giriş bulgusu hata olur.
        self.assertEqual(seviyeler(self.denetle(boyut=256), "giris_boyutu"), [mk.HATA])

    def test_karisik_sinif_sirasi_yakalanir(self):
        b = self.denetle(sira=("pet", "metal", "cam", "kagit-karton"))
        self.assertEqual(seviyeler(b, "sinif_sirasi"), [mk.HATA])

    def oturum(self, **model_ayari):
        import onnxruntime as ort

        yol = self.kok / "hizli.onnx"
        sahte_model_yaz(yol, **model_ayari)
        return ort.InferenceSession(str(yol), providers=["CPUExecutionProvider"])

    def test_hizli_denetim_uygun_modelde_hatasiz(self):
        self.assertEqual(mk.cikis_kodu(mk.hizli_denetim(self.oturum(), 4)), 0)

    def test_hizli_denetim_cikis_sayisi_uyusmazsa_hata(self):
        b = mk.hizli_denetim(self.oturum(sira=("pet", "cam", "metal")), 4)
        self.assertEqual(seviyeler(b, "cikti_boyutu"), [mk.HATA])

    def test_hizli_denetim_giris_uyumsuzsa_calistirmaz(self):
        b = mk.hizli_denetim(self.oturum(boyut=256), 4)
        self.assertEqual([x.kontrol for x in b], ["giris_boyutu"])
        self.assertEqual(b[0].seviye, mk.HATA)

    def test_model_yoksa_tek_hata(self):
        b = mk.denetle(self.kok / "yok.onnx", self.kok / "siniflar.txt", self.kok / "esik.json",
                       self.kok, artifacts=self.kok / "artifacts-yok")
        self.assertEqual([x.kontrol for x in b], ["model_dosyasi"])
        self.assertEqual(b[0].seviye, mk.HATA)


class ArtifactsUyumuTesti(unittest.TestCase):
    """TIDL derlenmiş dosyaları (model/artifacts) model.onnx'in o anki hâlinden mi üretildi?"""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.kok = Path(self.tmp.name)
        self.model = self.kok / "model.onnx"
        self.model.write_bytes(b"sahte-model")
        self.rapor = self.kok / "tidl_derleme_raporu.json"
        import hashlib

        self.ozet = hashlib.sha256(b"sahte-model").hexdigest()

    def tearDown(self):
        self.tmp.cleanup()

    def test_ozet_uyusursa_tamam(self):
        self.rapor.write_text(json.dumps({"model_sha256": self.ozet}), encoding="utf-8")
        self.assertEqual(mk.artifacts_denetle(self.model, self.rapor).seviye, mk.TAMAM)

    def test_model_degismisse_hata(self):
        self.rapor.write_text(json.dumps({"model_sha256": "0" * 64}), encoding="utf-8")
        bulgu = mk.artifacts_denetle(self.model, self.rapor)
        self.assertEqual(bulgu.seviye, mk.HATA)
        self.assertIn("yeniden derlenmeli", bulgu.mesaj)

    def test_raporda_ozet_yoksa_atlanir(self):
        self.rapor.write_text(json.dumps({"tensor_bits": 16}), encoding="utf-8")
        self.assertEqual(mk.artifacts_denetle(self.model, self.rapor).seviye, mk.ATLANDI)

    def test_rapor_yoksa_atlanir(self):
        self.assertEqual(mk.artifacts_denetle(self.model, self.kok / "yok.json").seviye, mk.ATLANDI)

    def test_bozuk_rapor_hata(self):
        self.rapor.write_text("{bozuk", encoding="utf-8")
        self.assertEqual(mk.artifacts_denetle(self.model, self.rapor).seviye, mk.HATA)


class VarsayilanYollarTesti(unittest.TestCase):
    def test_takim_klasoru_disindan_calisinca_varsayilanlar_reddedilmez(self):
        # Varsayılan yollar betiğin yerinden hesaplanır; yalnızca kullanıcının verdiği yollar
        # çalışma dizini içinde olmalı (path traversal denetimi).
        import contextlib
        import io
        import os

        eski = os.getcwd()
        with tempfile.TemporaryDirectory() as tmp:
            os.chdir(tmp)
            try:
                yollar = mk.yollari_coz(mk.argumanlar([]), Path(tmp))
                with self.assertRaises(ValueError), contextlib.redirect_stdout(io.StringIO()):
                    mk.yollari_coz(mk.argumanlar(["--model", "../disari.onnx"]), Path(tmp))
            finally:
                os.chdir(eski)
        self.assertEqual(yollar["model_yolu"], mk.TAKIM / "model" / "model.onnx")
        self.assertEqual(yollar["tidl_raporu"], mk.TAKIM / "docs" / "tidl_derleme_raporu.json")


if __name__ == "__main__":
    unittest.main()
