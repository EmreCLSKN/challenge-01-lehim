"""training/ek_veri_v4_dogrula.py için birim testleri (G-34)."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

_TAKIM = Path(__file__).resolve().parents[1]
_TRAINING = _TAKIM / "training"
if str(_TRAINING) not in sys.path:
    sys.path.insert(0, str(_TRAINING))

import ek_veri_v4_dogrula as evd  # noqa: E402


def _desenli_jpeg_yaz(yol: Path, tohum: int, exif_ekle: bool = False) -> None:
    yol.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(tohum)
    dizi = rng.integers(0, 256, size=(96, 96, 3), dtype=np.uint8)
    im = Image.fromarray(dizi, mode="RGB")
    if exif_ekle:
        exif = Image.Exif()
        exif[0x010F] = "TestCamera"
        im.save(yol, format="JPEG", quality=92, exif=exif.tobytes())
    else:
        im.save(yol, format="JPEG", quality=92)


def _sentetik_paket_kur(kok: Path) -> Path:
    paket = kok / "ek_veri_v4"
    kayitlar = [
        {
            "hedef_grup": "cam",
            "hedef_yol": "saha_ek_v4/cam/cam-sh001_1.jpg",
            "kaynak": "kendi_cekim",
            "lisans": "MIT (Game of Stones)",
            "url": "yerel:ham_cam/16_cam_kavanoz_koyu",
        },
        {
            "hedef_grup": "pet",
            "hedef_yol": "saha_ek_v4/pet/pet-wmp001_1.jpg",
            "kaynak": "wikimedia_commons",
            "lisans": "CC BY 4.0",
            "url": "https://commons.wikimedia.org/wiki/File:TestPet.jpg",
        },
        {
            "hedef_grup": "ood",
            "hedef_yol": "saha_ek_v4_ood/ood/ood-wmaa001_1.jpg",
            "kaynak": "wikimedia_commons",
            "lisans": "CC0",
            "url": "https://commons.wikimedia.org/wiki/File:TestBat.jpg",
        },
        {
            "hedef_grup": "kirik_cam",
            "hedef_yol": "kirik_cam_ayri/kirik_cam/kirik-wmbk001_1.jpg",
            "kaynak": "wikimedia_commons",
            "lisans": "Public domain",
            "url": "https://commons.wikimedia.org/wiki/File:TestBroken.jpg",
        },
    ]
    for i, rec in enumerate(kayitlar, start=101):
        _desenli_jpeg_yaz(paket / rec["hedef_yol"], tohum=i * 17)
    (paket / evd.MANIFEST_ADI).write_text(
        json.dumps(kayitlar, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return paket


class TestEkVeriV4Dogrula(unittest.TestCase):
    def test_lisans_izin_listesi(self) -> None:
        izinliler = (
            "MIT",
            "MIT (Game of Stones)",
            "CC0",
            "Public domain",
            "CC BY 2.0",
            "CC BY 2.5",
            "CC BY 3.0",
            "CC BY 4.0",
            "CC BY 4.0 (Mendeley DOI: 10.17632/mr67c82zw7.2)",
            "TACO (CC BY 4.0 / arXiv:2003.06975)",
            "CC (TACO)",
        )
        for lic in izinliler:
            with self.subTest(izinli=lic):
                self.assertTrue(evd.lisans_izinli_mi(lic))

        yasaklar = (
            "",
            "ODbL",
            "OpenLitterMap (ODbL)",
            "CC BY-SA 4.0",
            "CC BY-NC 4.0",
            "CC BY-NC-ND 4.0",
            "CC BY-ND 4.0",
            "GFDL",
            "GPL",
            "All Rights Reserved",
            "Unknown",
        )
        for lic in yasaklar:
            with self.subTest(yasak=lic):
                self.assertFalse(evd.lisans_izinli_mi(lic))

    def test_url_ve_dosya_adi_denetimi(self) -> None:
        self.assertTrue(evd.url_izinli_mi("https://commons.wikimedia.org/wiki/File:A.jpg"))
        self.assertTrue(evd.url_izinli_mi("https://doi.org/10.17632/mr67c82zw7.2"))
        self.assertTrue(evd.url_izinli_mi("https://img.tacodataset.org/img/123.jpg"))
        self.assertTrue(evd.url_izinli_mi("yerel:ham_cam/16_cam_kavanoz_koyu"))
        self.assertFalse(evd.url_izinli_mi("http://commons.wikimedia.org/wiki/File:A.jpg"))
        self.assertFalse(evd.url_izinli_mi("https://example.com/a.jpg"))
        self.assertFalse(evd.url_izinli_mi("yerel:ham_cam/../gizli"))

        self.assertTrue(evd.dosya_adi_gecerli_mi("cam-sh001_1.jpg"))
        self.assertTrue(evd.dosya_adi_gecerli_mi("kirik-tnpp003_1.jpg"))
        self.assertFalse(evd.dosya_adi_gecerli_mi("Cam-Sh001_1.jpg"))
        self.assertFalse(evd.dosya_adi_gecerli_mi("cam_001.jpg"))

    def test_temiz_paket_gecer(self) -> None:
        with tempfile.TemporaryDirectory() as gecici:
            kok = Path(gecici)
            paket = _sentetik_paket_kur(kok)
            mevcut = kok / "mevcut"
            _desenli_jpeg_yaz(mevcut / "cam-mevcut01_1.jpg", tohum=9999)
            bolme_raporu = kok / "bolme_raporu.json"
            bolme_raporu.write_text(
                json.dumps({
                    "val_nesne_kimlikleri": ["cam-val001"],
                    "kilitli_test_nesne_kimlikleri": ["pet-test001"],
                }),
                encoding="utf-8",
            )
            rapor = evd.paketi_dogrula(paket, bolme_raporu=bolme_raporu, mevcut_dizinler=[mevcut])
            self.assertEqual(rapor["durum"], evd.DURUM_GECTI)
            self.assertEqual(rapor["toplam_gorsel"], 4)
            self.assertEqual(rapor["karsilastirilan_mevcut_gorsel"], 1)
            self.assertTrue(all(v == 0 for v in rapor["dogrulama"].values()))

    def test_yasak_lisans_exif_kimlik_ve_kopya_yakalanir(self) -> None:
        with tempfile.TemporaryDirectory() as gecici:
            kok = Path(gecici)
            paket = _sentetik_paket_kur(kok)
            # EXIF ekle
            _desenli_jpeg_yaz(paket / "saha_ek_v4/cam/cam-sh001_1.jpg", tohum=101 * 17, exif_ekle=True)
            # Mevcut dizine birebir ayni gorseli koy (dHash == 0)
            mevcut = kok / "mevcut"
            _desenli_jpeg_yaz(mevcut / "pet-kopya_1.jpg", tohum=102 * 17)
            # Manifestte yasak lisans + disk fazlaligi
            m_yolu = paket / evd.MANIFEST_ADI
            kayitlar = json.loads(m_yolu.read_text(encoding="utf-8"))
            kayitlar[2]["lisans"] = "CC BY-NC-ND 4.0"
            m_yolu.write_text(json.dumps(kayitlar), encoding="utf-8")
            _desenli_jpeg_yaz(paket / "saha_ek_v4/cam/cam-fazla01_1.jpg", tohum=7777)
            # Kimlik cakismasi
            bolme_raporu = kok / "bolme_raporu.json"
            bolme_raporu.write_text(
                json.dumps({
                    "val_nesne_kimlikleri": ["cam-sh001"],
                    "kilitli_test_nesne_kimlikleri": [],
                }),
                encoding="utf-8",
            )

            rapor = evd.paketi_dogrula(paket, bolme_raporu=bolme_raporu, mevcut_dizinler=[mevcut])
            self.assertEqual(rapor["durum"], evd.DURUM_HATALI)
            d = rapor["dogrulama"]
            self.assertEqual(d["exif_hatasi"], 1)
            self.assertEqual(d["yasak_lisans_hatasi"], 1)
            self.assertEqual(d["kimlik_cakismasi"], 1)
            self.assertEqual(d["dis_dhash_yakin_kopya"], 1)
            self.assertEqual(d["manifest_disk_uyumsuzlugu"], 1)

    def test_cli_ve_path_traversal_engeli(self) -> None:
        with tempfile.TemporaryDirectory() as gecici:
            kok = Path(gecici)
            _sentetik_paket_kur(kok)
            rapor_dosyasi = kok / "cikti" / "rapor.json"
            eski_cwd = Path.cwd()
            try:
                os.chdir(kok)
                kod = evd.main(["ek_veri_v4", "--rapor", "cikti/rapor.json"])
                self.assertEqual(kod, 0)
                self.assertTrue(rapor_dosyasi.is_file())
                # Path traversal reddi
                hata_kodu = evd.main(["../disari"])
                self.assertEqual(hata_kodu, 2)
            finally:
                os.chdir(eski_cwd)


if __name__ == "__main__":
    unittest.main()
