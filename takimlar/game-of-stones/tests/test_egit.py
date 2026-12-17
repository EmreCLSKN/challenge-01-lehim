"""training/egit.py birim testleri (torch/onnx/onnxruntime olmadan çekirdek testler çalışır).

Çalıştırma:
    cd takimlar/game-of-stones && python3 -m unittest discover -s tests
"""
from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import pickle
import random
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

TAKIM_DIZINI = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TAKIM_DIZINI / "training"))
sys.path.insert(0, str(TAKIM_DIZINI / "src"))

import egit  # noqa: E402
import model_kontrol as mk  # noqa: E402
import onisleme  # noqa: E402

SINIFLAR = ("pet", "cam", "metal", "kagit-karton")
ML_VAR = all(importlib.util.find_spec(m) is not None for m in ("torch", "torchvision", "onnx", "onnxruntime"))
_BILINEAR = getattr(Image, "Resampling", Image).BILINEAR


def _sentetik_gorsel(tohum: int) -> Image.Image:
    rng = np.random.default_rng(tohum)
    kaba = rng.integers(30, 225, size=(12, 16, 3), dtype=np.uint8)
    return Image.fromarray(kaba, mode="RGB").resize((256, 256), _BILINEAR)


def _kaydet(yol: Path, tohum: int) -> Path:
    yol.parent.mkdir(parents=True, exist_ok=True)
    _sentetik_gorsel(tohum).save(yol, format="JPEG", quality=92)
    return yol


class EgitCekirdekTesti(unittest.TestCase):
    def test_guvenli_yol_coz_kok_disini_reddeder(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            kok = Path(tmp).resolve()
            self.assertEqual(egit.guvenli_yol_coz("model/model.onnx", kok), kok / "model" / "model.onnx")
            with self.assertRaises(ValueError):
                egit.guvenli_yol_coz("../disari.onnx", kok)

    def test_sinif_eslemesi_sirayi_korur(self) -> None:
        siniflar, esleme = egit.sinif_eslemesi_oku(TAKIM_DIZINI / "test-seti" / "siniflar.txt")
        self.assertEqual(siniflar, list(SINIFLAR))
        self.assertEqual(esleme, {"pet": 0, "cam": 1, "metal": 2, "kagit-karton": 3})

    def test_k26_onisleme_birebir_ayni(self) -> None:
        ornek = next((TAKIM_DIZINI / "test-seti" / "goruntuler" / "pet").glob("*.jpg"))
        fark = egit.onisleme_uyumunu_dogrula(ornek)
        self.assertLessEqual(fark, 1e-6)
        self.assertTrue(np.allclose(egit.degerlendirme_tensoru(ornek), onisleme.yukle(ornek)[0], atol=1e-6))

    def test_ornekleri_ayir_test_sizintisini_engeller(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            kok = Path(tmp).resolve()
            havuz = kok / "trashnet_egitim"
            _kaydet(havuz / "pet" / "pet-tn0001_1.jpg", 1)
            _kaydet(havuz / "pet" / "pet-tn0002_1.jpg", 2)
            _kaydet(havuz / "cam" / "cam-tc0000_1.jpg", 3)

            train_l, val_l = egit.ornekleri_ayir(
                [havuz], list(SINIFLAR), val_idler={"pet-tn0002"}, test_idler={"pet-tc9999"}
            )
            self.assertEqual(len(train_l), 2)
            self.assertEqual([o.nesne_id for o in val_l], ["pet-tn0002"])

            with self.assertRaises(ValueError):
                egit.ornekleri_ayir(
                    [havuz], list(SINIFLAR), val_idler={"pet-tn0002"}, test_idler={"cam-tc0000"}
                )

    def test_ornek_agirliklari_saha_ve_sinifi_dengeler(self) -> None:
        ornekler = [
            egit.Ornek(Path(f"tn_{i}.jpg"), 0, "pet", "trashnet_egitim", f"pet-tn{i}") for i in range(40)
        ] + [
            egit.Ornek(Path(f"tc_{i}.jpg"), 0, "pet", "taco_ek_egitim", f"pet-tc{i}") for i in range(10)
        ]
        agirlik = egit.ornek_agirliklari_hesapla(ornekler, saha_orani=0.35)
        self.assertEqual(len(agirlik), 50)
        # Saha (TACO) örnekleri tekil olarak daha yüksek ağırlık almalı
        self.assertGreater(agirlik[-1], agirlik[0])

    def test_ornek_agirliklari_tek_sinifli_ucuncu_saha_klasorunu_sismaz(self) -> None:
        # TrashNet (2 sinif) + TACO (2 sinif) + yalniz cam iceren ek saha klasoru
        ornekler = [
            egit.Ornek(Path(f"tn_p{i}.jpg"), 0, "pet", "trashnet_egitim", f"pet-tn{i}") for i in range(20)
        ] + [
            egit.Ornek(Path(f"tn_c{i}.jpg"), 1, "cam", "trashnet_egitim", f"cam-tn{i}") for i in range(20)
        ] + [
            egit.Ornek(Path(f"tc_p{i}.jpg"), 0, "pet", "taco_ek_egitim", f"pet-tc{i}") for i in range(10)
        ] + [
            egit.Ornek(Path(f"tc_c{i}.jpg"), 1, "cam", "taco_ek_egitim", f"cam-tc{i}") for i in range(5)
        ] + [
            egit.Ornek(Path(f"sh_c{i}.jpg"), 1, "cam", "saha_cam_egitim", f"cam-sh{i}") for i in range(15)
        ]
        agirlik = egit.ornek_agirliklari_hesapla(ornekler, saha_orani=0.40)
        saha_pet = sum(w for o, w in zip(ornekler, agirlik) if o.kaynak != "trashnet_egitim" and o.etiket == 0)
        saha_cam = sum(w for o, w in zip(ornekler, agirlik) if o.kaynak != "trashnet_egitim" and o.etiket == 1)
        self.assertAlmostEqual(saha_pet, 0.20, places=6)
        self.assertAlmostEqual(saha_cam, 0.20, places=6)

    def test_dik_aci_dondurme_ve_pickle(self) -> None:
        dondur = pickle.loads(pickle.dumps(egit._RastgeleDikAciDondur(1.0)))
        img = Image.new("RGB", (40, 20), color=(10, 20, 30))
        random.seed(0)
        boyutlar = {dondur(img).size for _ in range(12)}
        self.assertIn((20, 40), boyutlar)
        with self.assertRaises(ValueError):
            egit._RastgeleDikAciDondur(1.5)

    def test_ood_ornekleri_topla_test_sizintisini_engeller(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            kok = Path(tmp).resolve()
            ood = kok / "ood_train"
            _kaydet(ood / "ood-001_1.jpg", 7)
            _kaydet(ood / "alt" / "ood-002_1.jpg", 8)
            liste = egit.ood_ornekleri_topla([ood], test_idler={"pet-tc9999"})
            self.assertEqual(len(liste), 2)
            self.assertTrue(all(o.etiket == -1 and o.sinif == "ood" for o in liste))
            with self.assertRaises(ValueError):
                egit.ood_ornekleri_topla([ood], test_idler={"ood-002"})
            with self.assertRaises(ValueError):
                egit.ood_ornekleri_topla([ood], test_idler=set(), val_idler={"ood-001"})

    def test_egitim_ayari_ve_ood_parametre_dogrulamasi(self) -> None:
        with self.assertRaises(ValueError):
            egit.EgitimAyari(dik_dondurme_olasiligi=-0.1)
        with self.assertRaises(ValueError):
            egit.EgitimAyari(ood_agirlik=-0.05)
        with self.assertRaises(ValueError):
            egit.EgitimAyari(saha_orani=1.2)
        with self.assertRaises(ValueError):
            egit._AtikVeriSeti([], egitim_mi=False, dik_dondurme_olasiligi=-0.2)
        with self.assertRaises(ValueError):
            egit._ood_yukleyici_hazirla([], egit.EgitimAyari(ood_agirlik=0.05), pin=False)

        sahte = [egit.Ornek(Path("ood.jpg"), -1, "ood", "ood_train", "ood-1")]
        hata_akisi = io.StringIO()
        with contextlib.redirect_stderr(hata_akisi):
            durum = egit._ood_yukleyici_hazirla(sahte, egit.EgitimAyari(ood_agirlik=0.0), pin=False)
        self.assertIsNone(durum)
        self.assertIn("UYARI", hata_akisi.getvalue())

    def test_makro_f1_ve_dogruluk(self) -> None:
        gercek = np.array([0, 0, 1, 1, 2, 2, 3, 3])
        tahmin = np.array([0, 0, 1, 1, 2, 2, 3, 3])
        acc, f1, sinif_dog = egit.makro_f1_ve_dogruluk(gercek, tahmin, 4)
        self.assertAlmostEqual(acc, 1.0)
        self.assertAlmostEqual(f1, 1.0)
        self.assertEqual(sinif_dog, {0: 1.0, 1: 1.0, 2: 1.0, 3: 1.0})


@unittest.skipUnless(ML_VAR, "torch, torchvision, onnx ve onnxruntime kurulu değil")
class EgitOnnxIhracTesti(unittest.TestCase):
    def test_mobilenetv2_onnx_ihrac_sozlesmeden_gecer(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            kok = Path(tmp).resolve()
            model = egit.mobilenetv2_olustur(sinif_sayisi=4, dropout=0.2, on_egitimli=False)
            ornek = _kaydet(kok / "ornek.jpg", 42)
            onnx_yolu = kok / "model.onnx"

            bilgi = egit.onnx_ihrac_ve_dogrula(model, onnx_yolu, [ornek])
            self.assertEqual(bilgi["opset"], 13)
            self.assertLess(bilgi["pytorch_onnx_max_fark"], 1e-3)
            self.assertNotIn("Softmax", bilgi["dugum_turleri"])
            self.assertNotIn("LogSoftmax", bilgi["dugum_turleri"])

            # src/model_kontrol.py grafik ve giriş/çıkış sözleşmesi
            grafik = mk.grafik_denetle(onnx_yolu)
            self.assertEqual([b.seviye for b in grafik], [mk.TAMAM, mk.TAMAM])

            # Gerçek kilitli test setiyle k2 kimlik okuma
            rapor_yolu = kok / "rapor.json"
            rapor_yolu.write_text(
                json.dumps({"val_nesne_kimlikleri": ["pet-1"], "kilitli_test_nesne_kimlikleri": ["cam-1"]}),
                encoding="utf-8",
            )
            val_id, test_id = egit.k2_kimlikleri_oku(rapor_yolu)
            self.assertEqual(val_id, {"pet-1"})
            self.assertEqual(test_id, {"cam-1"})

    def test_repodaki_model_onnx_sozlesmeden_gecer(self) -> None:
        model_yolu = TAKIM_DIZINI / "model" / "model.onnx"
        self.assertTrue(model_yolu.is_file(), "model/model.onnx eksik (G-26 çıktısı)")
        self.assertLess(model_yolu.stat().st_size, 50 * 1024 * 1024)
        bulgular = mk.denetle(
            model_yolu=model_yolu,
            siniflar_yolu=TAKIM_DIZINI / "test-seti" / "siniflar.txt",
            esik_yolu=TAKIM_DIZINI / "model" / "esik.json",
            test_seti=TAKIM_DIZINI / "test-seti",
            artifacts=TAKIM_DIZINI / "model" / "artifacts",
            ornek=5,
        )
        hatalar = [b for b in bulgular if b.seviye == mk.HATA]
        self.assertEqual(hatalar, [], f"model_kontrol hataları: {hatalar}")

    def test_enerji_marj_kaybi_ayrimi_odullendirir(self) -> None:
        import torch

        # İyi ayrılmış: ID yüksek güven (düşük enerji <= -4), OOD belirsiz (yüksek enerji >= -1.5)
        id_iyi = torch.tensor([[6.0, -2.0, -2.0, -2.0]])
        ood_iyi = torch.tensor([[0.0, 0.0, 0.0, 0.0]])  # E = -ln(4) ≈ -1.386 >= -1.5
        self.assertAlmostEqual(float(egit.enerji_marj_kaybi(id_iyi, ood_iyi, -4.0, -1.5)), 0.0, places=5)

        # Kötü ayrılmış: OOD yüksek güvenle (düşük enerji) tahmin ediliyor -> pozitif ceza
        ood_kotu = torch.tensor([[0.0, 0.0, 0.0, 6.0]])
        self.assertGreater(float(egit.enerji_marj_kaybi(id_iyi, ood_kotu, -4.0, -1.5)), 10.0)

    def test_ood_yukleyici_drop_last_ve_tek_ileri_gecis(self) -> None:
        import torch

        with tempfile.TemporaryDirectory() as tmp:
            kok = Path(tmp).resolve()
            ornekler = []
            for i in range(5):
                p = _kaydet(kok / f"ood-{i}_1.jpg", i + 10)
                ornekler.append(egit.Ornek(p, -1, "ood", "ood_train", f"ood-{i}"))

            # len(ood)=5 > yigin=4 -> drop_last=True; len(ood)=5 <= yigin=8 -> drop_last=False
            d_buyuk = egit._ood_yukleyici_hazirla(ornekler, egit.EgitimAyari(yigin=4, ood_agirlik=0.05, isci=0), pin=False)
            d_kucuk = egit._ood_yukleyici_hazirla(ornekler, egit.EgitimAyari(yigin=8, ood_agirlik=0.05, isci=0), pin=False)
            self.assertIsNotNone(d_buyuk)
            self.assertIsNotNone(d_kucuk)
            self.assertTrue(d_buyuk.yukleyici.drop_last)
            self.assertFalse(d_kucuk.yukleyici.drop_last)

            # _bir_epoch_egit OOD varken ID + OOD için tek ileri geçiş (torch.cat) yapmalı
            cagri_boyutlari: list[int] = []

            class _SayacModel(torch.nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.lin = torch.nn.Linear(3, 4)

                def forward(self, x):
                    cagri_boyutlari.append(int(x.shape[0]))
                    return self.lin(x.mean(dim=(2, 3)))

            model = _SayacModel()
            opt = torch.optim.SGD(model.parameters(), lr=0.01)
            sahte_yukleyici = [(torch.zeros((2, 3, 224, 224)), torch.tensor([0, 1]))]
            egit._bir_epoch_egit(model, sahte_yukleyici, torch.nn.CrossEntropyLoss(), opt, torch.device("cpu"), None, d_buyuk)
            self.assertEqual(cagri_boyutlari, [6])  # 2 ID + 4 OOD tek geçişte


if __name__ == "__main__":
    unittest.main()
