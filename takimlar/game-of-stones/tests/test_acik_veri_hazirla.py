"""training/acik_veri_hazirla.py birim testleri (çevrimdışı, ağ çağrısı yapmaz).

Çalıştırma:
    cd takimlar/game-of-stones && python3 -m unittest discover -s tests
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

TAKIM_DIZINI = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TAKIM_DIZINI / "training"))

import acik_veri_hazirla as avh  # noqa: E402
import saha_foto_hazirla as sfh  # noqa: E402

_BILINEAR = getattr(Image, "Resampling", Image).BILINEAR


def _sentetik_gorsel(tohum: int, boyut: tuple[int, int] = (640, 480)) -> Image.Image:
    rng = np.random.default_rng(tohum)
    kaba = rng.integers(30, 225, size=(12, 16, 3), dtype=np.uint8)
    return Image.fromarray(kaba, mode="RGB").resize(boyut, _BILINEAR)


class AcikVeriHazirlaTest(unittest.TestCase):
    def test_url_dogrulama_yalnizca_izinli_https_kabul_eder(self) -> None:
        self.assertEqual(avh.url_dogrula(avh.TRASHNET_ZIP_URL), avh.TRASHNET_ZIP_URL)
        self.assertEqual(
            avh.url_dogrula("https://img.tacodataset.org/thumb/123_640.jpg"),
            "https://img.tacodataset.org/thumb/123_640.jpg",
        )
        with self.assertRaises(ValueError):
            avh.url_dogrula("http://img.tacodataset.org/thumb/123_640.jpg")
        with self.assertRaises(ValueError):
            avh.url_dogrula("https://example.com/malicious.jpg")

    def test_kare_kirp_olcekleme_ve_minimum_cozunurluk(self) -> None:
        img = _sentetik_gorsel(11, boyut=(640, 480))
        kirp = avh.kare_kirp(img, [200.0, 150.0, 300.0, 240.0], orig_w=1280, orig_h=960)
        self.assertIsNotNone(kirp)
        self.assertGreaterEqual(min(kirp.size), 224)
        self.assertTrue(avh.kalite_uygun_mu(kirp))

    def test_kare_kirp_ters_yon_goruntuyu_reddeder(self) -> None:
        dikey = _sentetik_gorsel(12, boyut=(480, 640))
        self.assertIsNone(avh.kare_kirp(dikey, [100.0, 100.0, 200.0, 200.0], orig_w=1280, orig_h=960))

    def test_temiz_pil_kaydet_exif_birakmaz(self) -> None:
        with tempfile.TemporaryDirectory() as gecici:
            kok = Path(gecici).resolve()
            hedef = avh.temiz_pil_kaydet(_sentetik_gorsel(13, boyut=(320, 320)), Path("pet/pet-tc0001_1.jpg"), kok=kok)
            self.assertTrue(hedef.is_file())
            self.assertEqual(sfh.jpeg_ustveri_var_mi(hedef), [])

    def test_taco_lisans_etiketi_gercek_kaynagi_korur(self) -> None:
        self.assertEqual(
            avh.taco_lisans_etiketi("ODBL (c) OpenLitterMap & Contributors"),
            "ODBL (c) OpenLitterMap & Contributors",
        )
        self.assertEqual(avh.taco_lisans_etiketi("CC"), avh.LISANS_TACO_CC)
        self.assertEqual(avh.taco_lisans_etiketi(None), avh.LISANS_CC_BY)

    def test_odbl_ve_karisik_ood_goruntuleri_dislanir(self) -> None:
        veri = {
            "categories": [
                {"id": 1, "name": "Clear plastic bottle"},
                {"id": 2, "name": "Styrofoam piece"},
            ],
            "images": [
                {
                    "id": 10, "width": 640, "height": 480, "license": None,
                    "flickr_url": "https://img.tacodataset.org/img/10.jpg",
                    "flickr_640_url": "https://img.tacodataset.org/thumb/10_640.jpg",
                },
                {
                    "id": 11, "width": 640, "height": 480,
                    "license": "ODBL (c) OpenLitterMap & Contributors",
                    "flickr_url": "https://olm-s3.s3.eu-west-1.amazonaws.com/11.jpg",
                    "flickr_640_url": "https://img.tacodataset.org/thumb/11_640.jpg",
                },
                {
                    "id": 12, "width": 640, "height": 480, "license": "CC",
                    "flickr_url": "https://img.tacodataset.org/img/12.jpg",
                    "flickr_640_url": "https://img.tacodataset.org/thumb/12_640.jpg",
                },
                {
                    "id": 13, "width": 640, "height": 480, "license": None,
                    "flickr_url": "https://img.tacodataset.org/img/13.jpg",
                    "flickr_640_url": "https://img.tacodataset.org/thumb/13_640.jpg",
                },
            ],
            "annotations": [
                # 10: geçerli PET
                {"image_id": 10, "category_id": 1, "bbox": [50.0, 50.0, 220.0, 220.0]},
                # 11: ODbL PET -> dışlanmalı
                {"image_id": 11, "category_id": 1, "bbox": [50.0, 50.0, 220.0, 220.0]},
                # 12: aynı fotoğrafta hem PET hem OOD -> OOD olarak dışlanmalı
                {"image_id": 12, "category_id": 1, "bbox": [10.0, 10.0, 180.0, 180.0]},
                {"image_id": 12, "category_id": 2, "bbox": [250.0, 100.0, 220.0, 220.0]},
                # 13: yalnızca OOD -> kabul edilmeli
                {"image_id": 13, "category_id": 2, "bbox": [80.0, 80.0, 220.0, 220.0]},
            ],
        }
        secili = avh._taco_adaylarini_topla(veri, test_sinif_basi=5, ek_egitim_sinif_basi=5, ood_hedef=5)
        pet_idler = {a["image_id"] for a in secili.get(sfh.SINIF_PET, [])}
        ood_idler = {a["image_id"] for a in secili.get(sfh.SINIF_OOD, [])}
        self.assertEqual(pet_idler, {10, 12})
        self.assertEqual(ood_idler, {13})
        self.assertFalse(avh.taco_lisans_uygun_mu({
            "id": 820, "license": None, "flickr_url": "https://img.tacodataset.org/img/820.jpg",
        }))

    def test_ood_kategori_siniri_dengeli_secim_yapar(self) -> None:
        with tempfile.TemporaryDirectory() as gecici:
            kok = Path(gecici).resolve()
            img_dir = kok / "imgs"
            img_dir.mkdir()
            adaylar = []
            indirilen = {}
            for i in range(1, 7):
                yol = img_dir / f"taco_{i:04d}.jpg"
                _sentetik_gorsel(100 + i, boyut=(640, 480)).save(yol, format="JPEG", quality=92)
                indirilen[i] = yol
                adaylar.append({
                    "image_id": i,
                    "ham_kat": "Styrofoam piece" if i <= 4 else "Battery",
                    "bbox": [100.0, 100.0, 300.0, 250.0],
                    "orig_w": 640,
                    "orig_h": 480,
                    "flickr_url": f"https://img.tacodataset.org/thumb/{i}_640.jpg",
                })

            kayitlar, _ = avh._taco_bolme_doldur(
                adaylar, indirilen, set(), hedef_adet=4, bolme_adi=avh.BOLME_OOD,
                sinif=sfh.SINIF_OOD, veri_koku=kok, mevcut_hashler=[], kat_siniri=2,
            )
            self.assertEqual(len(kayitlar), 4)
            strafor = sum(1 for k in kayitlar if k["taco_kategori"] == "Styrofoam piece")
            pil = sum(1 for k in kayitlar if k["taco_kategori"] == "Battery")
            self.assertEqual(strafor, 2)
            self.assertEqual(pil, 2)

    def test_atif_belgesi_metni_tum_alanlari_icerir(self) -> None:
        ornek = [
            {
                "bolme": avh.BOLME_KILITLI_TEST,
                "sinif": sfh.SINIF_PET,
                "taco_kategori": "Clear plastic bottle",
                "dosya": "kilitli_test_seti/goruntuler/pet/pet-tc0014_1.jpg",
                "lisans": avh.LISANS_CC_BY,
                "kaynak_url": "https://img.tacodataset.org/thumb/14_640.jpg",
            }
        ]
        metin = avh.atif_belgesi_metni(ornek)
        self.assertIn("pet-tc0014_1.jpg", metin)
        self.assertIn("CC BY 4.0", metin)
        self.assertIn("TrashNet", metin)


if __name__ == "__main__":
    unittest.main()
