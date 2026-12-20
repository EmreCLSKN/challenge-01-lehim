"""training/zor_ornek_hazirla.py birim testleri (çevrimdışı, ağ çağrısı yapmaz).

Çalıştırma:
    cd takimlar/game-of-stones && python3 -m unittest tests/test_zor_ornek_hazirla.py
"""
from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

TAKIM_DIZINI = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TAKIM_DIZINI / "training"))

import saha_foto_hazirla as sfh  # noqa: E402
import zor_ornek_hazirla as zoh  # noqa: E402


def _sentetik_jpeg(yol: Path, tohum: int) -> None:
    rng = np.random.default_rng(tohum)
    dizi = rng.integers(25, 230, size=(12, 16, 3), dtype=np.uint8)
    img = Image.fromarray(dizi, mode="RGB").resize((640, 480))
    yol.parent.mkdir(parents=True, exist_ok=True)
    img.save(yol, format="JPEG", quality=92)


class ZorOrnekHazirlaTesti(unittest.TestCase):
    def test_aday_secimi_yasak_ve_odbl_dislar_kirik_cami_oncelikler(self) -> None:
        veri = {
            "categories": [
                {"id": 1, "name": "Glass bottle"},
                {"id": 2, "name": "Broken glass"},
                {"id": 3, "name": "Styrofoam piece"},
            ],
            "images": [
                {"id": 1, "width": 640, "height": 480, "license": None,
                 "flickr_url": "https://img.tacodataset.org/img/1.jpg"},
                {"id": 2, "width": 640, "height": 480, "license": "ODBL (c) OpenLitterMap & Contributors",
                 "flickr_url": "https://olm-s3.s3.eu-west-1.amazonaws.com/2.jpg"},
                {"id": 3, "width": 640, "height": 480, "license": "CC",
                 "flickr_url": "https://img.tacodataset.org/img/3.jpg"},
                {"id": 4, "width": 640, "height": 480, "license": None,
                 "flickr_url": "https://img.tacodataset.org/img/4.jpg"},
                {"id": 5, "width": 640, "height": 480, "license": None,
                 "flickr_url": "https://img.tacodataset.org/img/5.jpg"},
            ],
            "annotations": [
                # 1: manifest'te zaten kullanılmış -> dışlanmalı
                {"image_id": 1, "category_id": 1, "bbox": [50, 50, 200, 150]},
                # 2: ODbL -> dışlanmalı
                {"image_id": 2, "category_id": 1, "bbox": [50, 50, 200, 150]},
                # 3: normal Glass bottle (büyük)
                {"image_id": 3, "category_id": 1, "bbox": [50, 50, 220, 180]},
                # 4: Broken glass (daha küçük ama öncelikli)
                {"image_id": 4, "category_id": 2, "bbox": [50, 50, 120, 90]},
                # 5: OOD sınıfı -> zor örnek listesine girmemeli
                {"image_id": 5, "category_id": 3, "bbox": [50, 50, 200, 150]},
            ],
        }
        secili = zoh.zor_adaylarini_topla(veri, yasak_idler={1}, sinif_basi=5)
        cam_idler = [a["image_id"] for a in secili["cam"]]
        self.assertEqual(cam_idler, [4, 3])
        self.assertEqual(secili["pet"], [])

    def test_zor_ornekleri_hazirla_csv_ve_exif_temiz(self) -> None:
        with tempfile.TemporaryDirectory() as gecici:
            kok = Path(gecici).resolve()
            (kok / "manifest.json").write_text(json.dumps([{"image_id": 99, "dhash": "0000000000000000"}]), encoding="utf-8")
            ann = {
                "categories": [{"id": 1, "name": "Drink can"}],
                "images": [
                    {"id": 10, "width": 640, "height": 480, "license": None,
                     "flickr_url": "https://img.tacodataset.org/img/10.jpg"},
                ],
                "annotations": [{"image_id": 10, "category_id": 1, "bbox": [100, 100, 240, 200]}],
            }
            onbellek = kok / "_indirme_onbellek"
            onbellek.mkdir()
            (onbellek / "taco_annotations.json").write_text(json.dumps(ann), encoding="utf-8")
            sahte_yol = onbellek / "taco_full_imgs" / "taco_full_0010.jpg"
            _sentetik_jpeg(sahte_yol, tohum=7)

            with mock.patch.object(zoh, "_aday_gorsellerini_indir", return_value={10: sahte_yol}):
                ozet, kayitlar = zoh.zor_ornekleri_hazirla(kok, sinif_basi=2)

            self.assertEqual(ozet["toplam"], 1)
            self.assertEqual(ozet["sinif_dagilimi"]["metal"], 1)
            hedef = kok / kayitlar[0]["dosya"]
            self.assertTrue(hedef.is_file())
            self.assertEqual(sfh.jpeg_ustveri_var_mi(hedef), [])
            with (kok / "zor_ornekler" / "zor_etiketler.csv").open(encoding="utf-8") as f:
                satirlar = list(csv.DictReader(f))
            self.assertEqual(len(satirlar), 1)
            self.assertEqual(satirlar[0]["gercek_sinif"], "metal")


if __name__ == "__main__":
    unittest.main()
