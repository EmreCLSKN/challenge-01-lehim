"""training/veri_hazirla.py birim ve uçtan uca CLI testleri (çevrimdışı, ağ çağrısı yapmaz).

Çalıştırma:
    cd takimlar/game-of-stones && python3 -m unittest discover -s tests
"""
from __future__ import annotations

import io
import json
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

TAKIM_DIZINI = Path(__file__).resolve().parent.parent
TRAINING_DIZINI = TAKIM_DIZINI / "training"
VERI_HAZIRLA_PY = TRAINING_DIZINI / "veri_hazirla.py"

sys.path.insert(0, str(TRAINING_DIZINI))

import saha_foto_hazirla as sfh  # noqa: E402
import veri_hazirla as vh  # noqa: E402

_BILINEAR = getattr(Image, "Resampling", Image).BILINEAR


def _sentetik_exifli_jpeg_baytlari(tohum: int) -> bytes:
    rng = np.random.default_rng(tohum)
    kaba = rng.integers(30, 225, size=(12, 16, 3), dtype=np.uint8)
    img = Image.fromarray(kaba, mode="RGB").resize((256, 256), _BILINEAR)
    exif = Image.Exif()
    exif[271] = "TestCamera"
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90, exif=exif.tobytes())
    return buf.getvalue()


def _sahte_trashnet_zip_olustur(hedef_zip: Path) -> Path:
    ornek_sayilari = {
        "plastic": 2,
        "glass": 2,
        "metal": 2,
        "paper": 2,
        "cardboard": 1,
        "trash": 2,
    }
    tohum = 10
    with zipfile.ZipFile(hedef_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for kat, adet in ornek_sayilari.items():
            for idx in range(1, adet + 1):
                tohum += 1
                zf.writestr(
                    f"dataset-resized/{kat}/{kat}{idx}.jpg",
                    _sentetik_exifli_jpeg_baytlari(tohum),
                )
        # __MACOSX artıkları temizce atlanmalı
        zf.writestr("__MACOSX/dataset-resized/plastic/._plastic1.jpg", b"not-a-jpeg")
    return hedef_zip


class VeriHazirlaTesti(unittest.TestCase):
    def test_trashnet_esleme_4_sinif_ve_ood_ile_uyumlu(self) -> None:
        esleme = vh.trashnet_esleme_tablosu()
        self.assertEqual(esleme["plastic"], "pet")
        self.assertEqual(esleme["glass"], "cam")
        self.assertEqual(esleme["metal"], "metal")
        self.assertEqual(esleme["paper"], "kagit-karton")
        self.assertEqual(esleme["cardboard"], "kagit-karton")
        self.assertEqual(esleme["trash"], "ood")

        siniflar = [
            s.strip()
            for s in (TAKIM_DIZINI / "test-seti" / "siniflar.txt").read_text(encoding="utf-8").splitlines()
            if s.strip()
        ]
        self.assertEqual(list(sfh.GECERLI_SINIFLAR), siniflar)

    def test_yerel_zip_ile_4_sinif_esleme_ve_exif_temizligi(self) -> None:
        with tempfile.TemporaryDirectory() as gecici:
            kok = Path(gecici).resolve()
            zip_yolu = _sahte_trashnet_zip_olustur(kok / "trashnet.zip")
            cikti = kok / "cikti"

            ozet, kayitlar = vh.trashnet_veri_hazirla(cikti, yerel_zip=zip_yolu)
            self.assertEqual(ozet["lisans"], "MIT")
            self.assertEqual(
                ozet["egitim_sinif_dagilimi"],
                {"pet": 2, "cam": 2, "metal": 2, "kagit-karton": 3},
            )
            self.assertEqual(ozet["egitim_toplam"], 9)
            self.assertEqual(ozet["ood_toplam"], 2)
            self.assertEqual(ozet["toplam_goruntu"], 11)
            self.assertEqual(len(kayitlar), 11)

            # Tüm çıktılarda EXIF temizliği ve ad kuralı doğrulanmalı
            for k in kayitlar:
                dosya = cikti / k["dosya"]
                self.assertTrue(dosya.is_file())
                self.assertEqual(sfh.jpeg_ustveri_var_mi(dosya), [])
                self.assertRegex(dosya.stem, r"^[a-z0-9_-]+$")

            self.assertTrue((cikti / "trashnet_manifest.json").is_file())
            self.assertTrue((cikti / "trashnet_ozet.json").is_file())
            self.assertTrue((cikti / "LISANS_VE_ATIFLAR.md").is_file())

    def test_cli_uctan_uca_ve_kok_disi_yol_engeli(self) -> None:
        with tempfile.TemporaryDirectory() as gecici:
            kok = Path(gecici).resolve()
            _sahte_trashnet_zip_olustur(kok / "trashnet.zip")

            sonuc = subprocess.run(
                [
                    sys.executable,
                    str(VERI_HAZIRLA_PY),
                    "--cikti",
                    "hazir",
                    "--yerel-zip",
                    "trashnet.zip",
                ],
                cwd=kok,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(sonuc.returncode, 0, sonuc.stderr)
            ozet = json.loads(sonuc.stdout)
            self.assertEqual(ozet["egitim_toplam"], 9)
            self.assertEqual(ozet["ood_toplam"], 2)

            # Çalışma dizini dışına çıkan yol reddedilmeli (Sonar S8707)
            red = subprocess.run(
                [sys.executable, str(VERI_HAZIRLA_PY), "--cikti", "../disari"],
                cwd=kok,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(red.returncode, 2)


if __name__ == "__main__":
    unittest.main()
