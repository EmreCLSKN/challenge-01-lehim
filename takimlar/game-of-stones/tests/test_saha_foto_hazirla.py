"""training/saha_foto_hazirla.py birim ve entegrasyon testleri.

Standart unittest kullanır (ek test paketi gerektirmez):
    cd takimlar/game-of-stones && python3 -m unittest discover -s tests
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

TAKIM_DIZINI = Path(__file__).resolve().parent.parent
TRAINING_DIZINI = TAKIM_DIZINI / "training"
SCRIPT_PY = TRAINING_DIZINI / "saha_foto_hazirla.py"

sys.path.insert(0, str(TRAINING_DIZINI))
sys.path.insert(0, str(TAKIM_DIZINI / "src"))

import onisleme  # noqa: E402
import saha_foto_hazirla as sfh  # noqa: E402

_BILINEAR = getattr(Image, "Resampling", Image).BILINEAR


def _benzersiz_gorsel(tohum: int, boyut: tuple[int, int] = (320, 240)) -> Image.Image:
    """dHash açısından birbirinden belirgin farklı sentetik RGB görüntü üretir."""
    rng = np.random.default_rng(tohum)
    kaba = rng.integers(30, 225, size=(12, 16, 3), dtype=np.uint8)
    img = Image.fromarray(kaba, mode="RGB").resize(boyut, _BILINEAR)
    arr = np.asarray(img, dtype=np.uint8).copy()
    gurultu = rng.integers(-10, 11, size=arr.shape, dtype=np.int16)
    arr = np.clip(arr.astype(np.int16) + gurultu, 20, 235).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def _exifli_kaydet(
    img: Image.Image,
    yol: Path,
    orientation: int | None = None,
    yorum: bytes | None = None,
) -> Path:
    yol.parent.mkdir(parents=True, exist_ok=True)
    exif = Image.Exif()
    exif[271] = "TestCameraBrand"
    exif[272] = "TestCameraModel"
    exif[306] = "2026:12:14 10:00:00"
    if orientation is not None:
        exif[274] = orientation
    kwargs: dict = {"format": "JPEG", "quality": 92, "exif": exif.tobytes()}
    if yorum is not None:
        kwargs["comment"] = yorum
    img.save(yol, **kwargs)
    return yol


def _duz_kaydet(yol: Path, img: Image.Image) -> Path:
    yol.parent.mkdir(parents=True, exist_ok=True)
    img.save(yol, format="JPEG", quality=92)
    return yol


class SahaFotoHazirlaTest(unittest.TestCase):
    def test_tekil_exif_temizleme_yon_duzeltme_ve_onisleme_uyumu(self) -> None:
        with tempfile.TemporaryDirectory() as gecici:
            kok = Path(gecici)
            ham = kok / "ham_duzenek.jpg"
            temiz = kok / "duzenek.jpg"
            _exifli_kaydet(
                _benzersiz_gorsel(101, boyut=(600, 400)),
                ham,
                orientation=6,
                yorum=b"gizli-gps-notu",
            )

            ham_bulgular = sfh.jpeg_ustveri_var_mi(ham)
            self.assertTrue(any("EXIF" in b or "Exif" in b for b in ham_bulgular))
            self.assertTrue(any("COM" in b or "comment" in b for b in ham_bulgular))

            bilgi = sfh.temiz_jpeg_kaydet(ham, temiz, max_kenar=1600, kalite=90)
            self.assertTrue(temiz.is_file())
            # Orientation=6 (90 derece) piksele işlendiği için 600x400 -> 400x600 olmalı
            self.assertEqual(bilgi["yeni_boyut"], [400, 600])
            self.assertEqual(sfh.jpeg_ustveri_var_mi(temiz), [])

            tensor = onisleme.yukle(temiz)
            self.assertEqual(tensor.shape, (1, 3, 224, 224))
            self.assertEqual(tensor.dtype, np.float32)
            self.assertTrue(np.isfinite(tensor).all())

    def test_g12_tam_senaryo_hazirla_ve_gercek_bolme_py_denetimi(self) -> None:
        with tempfile.TemporaryDirectory() as gecici:
            kok = Path(gecici)
            ham_kok = kok / "ham_g12"
            cikti_kok = kok / "temiz_g12"
            klasor_esleme = [
                ("plastik", sfh.SINIF_PET),
                ("cam", sfh.SINIF_CAM),
                ("teneke", sfh.SINIF_METAL),
                ("kağıt_karton", sfh.SINIF_KAGIT_KARTON),
            ]
            tohum = 1000
            for ham_ad, _ in klasor_esleme:
                for nesne_no in range(1, 16):
                    nesne_dir = ham_kok / ham_ad / f"urun_{nesne_no:02d}"
                    for aci in range(1, 5):
                        tohum += 1
                        _exifli_kaydet(
                            _benzersiz_gorsel(tohum, boyut=(400, 300)),
                            nesne_dir / f"IMG_{aci:03d}.JPG",
                            orientation=1,
                        )

            rapor = sfh.toplu_hazirla(ham_kok, cikti_kok, max_kenar=800)
            self.assertEqual(rapor["toplam_foto"], 240)
            for _, kanonik in klasor_esleme:
                self.assertEqual(rapor["siniflar"][kanonik], {"nesne": 15, "foto": 60})
                self.assertTrue((cikti_kok / kanonik / f"{kanonik}-001_1.jpg").is_file())
                self.assertTrue((cikti_kok / kanonik / f"{kanonik}-015_4.jpg").is_file())
            self.assertTrue((cikti_kok / sfh.RAPOR_DOSYASI).is_file())

            denetim = sfh.seti_denetle(cikti_kok, tur="g12", bolme_testi=True)
            self.assertTrue(denetim.basarili, msg=f"Beklenmeyen hatalar: {denetim.hatalar}")
            self.assertEqual(denetim.uyarilar, [])
            self.assertEqual(denetim.ozet["bolme_kuru_kosu"]["nesne_sayisi"], 60)
            self.assertEqual(denetim.ozet["bolme_kuru_kosu"]["yakin_kopya_cift_sayisi"], 0)

    def test_ikinci_tur_baslangic_id_ve_duz_klasor_gruplama(self) -> None:
        with tempfile.TemporaryDirectory() as gecici:
            kok = Path(gecici)
            ham = kok / "ham_tur2"
            cikti = kok / "temiz_tur2"
            for i in range(1, 7):
                _exifli_kaydet(_benzersiz_gorsel(500 + i), ham / sfh.SINIF_PET / f"PXL_20261215_{i:02d}.jpg")

            rapor = sfh.toplu_hazirla(ham, cikti, baslangic_id=16, nesne_basi_foto=3)
            self.assertEqual(rapor["siniflar"][sfh.SINIF_PET], {"nesne": 2, "foto": 6})
            self.assertTrue((cikti / sfh.SINIF_PET / "pet-016_1.jpg").is_file())
            self.assertTrue((cikti / sfh.SINIF_PET / "pet-016_3.jpg").is_file())
            self.assertTrue((cikti / sfh.SINIF_PET / "pet-017_1.jpg").is_file())
            self.assertTrue((cikti / sfh.SINIF_PET / "pet-017_3.jpg").is_file())

    def test_duz_klasorde_gruplama_verilmezse_hata_verir(self) -> None:
        with tempfile.TemporaryDirectory() as gecici:
            kok = Path(gecici)
            ham = kok / "ham_hatali"
            cikti = kok / "cikti_hatali"
            _duz_kaydet(ham / sfh.SINIF_PET / "rastgele_foto.jpg", _benzersiz_gorsel(601))
            with self.assertRaises(ValueError):
                sfh.toplu_hazirla(ham, cikti)

    def test_guvenli_yol_traversal_reddeder(self) -> None:
        with tempfile.TemporaryDirectory() as gecici:
            kok = Path(gecici)
            with self.assertRaises(ValueError):
                sfh.guvenli_yol_coz(Path("..") / "disari.jpg", kok=kok)

    def test_mevcut_standart_adli_dosyalari_koruyarak_temizleme(self) -> None:
        with tempfile.TemporaryDirectory() as gecici:
            kok = Path(gecici)
            ham = kok / "ham_adli"
            cikti = kok / "temiz_adli"
            (ham / sfh.SINIF_KAGIT_KARTON).mkdir(parents=True)
            _benzersiz_gorsel(701).save(ham / sfh.SINIF_KAGIT_KARTON / "kagit-karton-007_1.png")
            _benzersiz_gorsel(702).save(ham / sfh.SINIF_KAGIT_KARTON / "kagit-karton-007_2.png")

            rapor = sfh.toplu_hazirla(ham, cikti)
            self.assertEqual(rapor["siniflar"][sfh.SINIF_KAGIT_KARTON], {"nesne": 1, "foto": 2})
            self.assertTrue((cikti / sfh.SINIF_KAGIT_KARTON / "kagit-karton-007_1.jpg").is_file())
            self.assertTrue((cikti / sfh.SINIF_KAGIT_KARTON / "kagit-karton-007_2.jpg").is_file())

    def test_denetle_alt_cizgi_hatasi_exif_ve_ood_klasor_tuzagini_yakalar(self) -> None:
        with tempfile.TemporaryDirectory() as gecici:
            kok = Path(gecici)

            bozuk_ad = kok / "bozuk_ad"
            gecici_src = _duz_kaydet(kok / "tmp1.jpg", _benzersiz_gorsel(801))
            sfh.temiz_jpeg_kaydet(gecici_src, bozuk_ad / sfh.SINIF_KAGIT_KARTON / "kagit_karton-001_1.jpg")
            sonuc1 = sfh.seti_denetle(bozuk_ad, tur="genel", bolme_testi=False)
            self.assertFalse(sonuc1.basarili)
            self.assertTrue(any("kagit-karton" in h for h in sonuc1.hatalar))

            exifli_dir = kok / "exifli_dir"
            _exifli_kaydet(_benzersiz_gorsel(802), exifli_dir / sfh.SINIF_PET / "pet-001_1.jpg")
            sonuc2 = sfh.seti_denetle(exifli_dir, tur="genel", bolme_testi=False)
            self.assertFalse(sonuc2.basarili)
            self.assertTrue(any("EXIF" in h for h in sonuc2.hatalar))

            yanlis_ood = kok / "yanlis_ood"
            gecici_ood = _duz_kaydet(kok / "tmp2.jpg", _benzersiz_gorsel(803))
            sfh.temiz_jpeg_kaydet(gecici_ood, yanlis_ood / "goruntuler" / sfh.SINIF_OOD / "ood-001_1.jpg")
            sonuc3 = sfh.seti_denetle(yanlis_ood, tur="genel", bolme_testi=False)
            self.assertFalse(sonuc3.basarili)
            self.assertTrue(any("goruntuler/ood" in h for h in sonuc3.hatalar))

    def test_denetle_bolme_py_yakin_kopya_sizintisini_yakalar(self) -> None:
        with tempfile.TemporaryDirectory() as gecici:
            kok = Path(gecici)
            kopya_dir = kok / "kopya_set"
            gecici_src = _duz_kaydet(kok / "ayni.jpg", _benzersiz_gorsel(999, boyut=(320, 240)))
            for i in range(1, 7):
                sfh.temiz_jpeg_kaydet(gecici_src, kopya_dir / sfh.SINIF_PET / f"pet-{i:03d}_1.jpg")

            sonuc = sfh.seti_denetle(kopya_dir, tur="genel", bolme_testi=True)
            self.assertFalse(sonuc.basarili)
            self.assertTrue(any("yakın-kopya" in h for h in sonuc.hatalar))

    def test_g19_ood_ve_zor_ornek_denetimi(self) -> None:
        with tempfile.TemporaryDirectory() as gecici:
            kok = Path(gecici)
            ham = kok / "ham_g19"
            cikti = kok / "temiz_g19"
            tohum = 2000
            for i in range(1, 13):
                for a in range(1, 3):
                    tohum += 1
                    _exifli_kaydet(_benzersiz_gorsel(tohum), ham / sfh.SINIF_OOD / f"nesne_{i:02d}" / f"f{a}.jpg")
            for i in range(1, 11):
                for a in range(1, 3):
                    tohum += 1
                    _exifli_kaydet(_benzersiz_gorsel(tohum), ham / sfh.SINIF_ZOR / f"ezik_{i:02d}" / f"f{a}.jpg")

            rapor = sfh.toplu_hazirla(ham, cikti)
            self.assertEqual(rapor["toplam_foto"], 44)
            denetim = sfh.seti_denetle(cikti, tur="g19", bolme_testi=False)
            self.assertTrue(denetim.basarili, msg=f"G-19 hataları: {denetim.hatalar}")
            self.assertEqual(denetim.uyarilar, [])

    def test_cli_uctan_uca_tekil_hazirla_denetle(self) -> None:
        with tempfile.TemporaryDirectory() as gecici:
            kok = Path(gecici)
            _exifli_kaydet(_benzersiz_gorsel(3001), kok / "duz.jpg", orientation=6)

            p1 = subprocess.run(
                [sys.executable, str(SCRIPT_PY), "tekil", "duz.jpg", "--cikti", "temiz_duz.jpg"],
                cwd=kok,
                capture_output=True,
                text=True,
            )
            self.assertEqual(p1.returncode, 0, msg=p1.stderr)
            self.assertEqual(sfh.jpeg_ustveri_var_mi(kok / "temiz_duz.jpg"), [])

            ham_set = kok / "ham_cli"
            for s_idx, sinif in enumerate(sfh.GECERLI_SINIFLAR):
                for n in range(1, 4):
                    _exifli_kaydet(
                        _benzersiz_gorsel(4000 + s_idx * 100 + n),
                        ham_set / sinif / f"obj{n}" / "a.jpg",
                    )

            p2 = subprocess.run(
                [sys.executable, str(SCRIPT_PY), "hazirla", "ham_cli", "--cikti", "cikti_cli"],
                cwd=kok,
                capture_output=True,
                text=True,
            )
            self.assertEqual(p2.returncode, 0, msg=p2.stderr)

            p3 = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT_PY),
                    "denetle",
                    "cikti_cli",
                    "--tur",
                    "genel",
                    "--json-cikti",
                    "denetim.json",
                ],
                cwd=kok,
                capture_output=True,
                text=True,
            )
            self.assertEqual(p3.returncode, 0, msg=p3.stderr)
            veri = json.loads((kok / "denetim.json").read_text(encoding="utf-8"))
            self.assertEqual(veri["hatalar"], [])
            self.assertEqual(veri["ozet"]["toplam_foto"], 12)
            self.assertEqual(veri["ozet"]["bolme_kuru_kosu"]["yakin_kopya_cift_sayisi"], 0)


if __name__ == "__main__":
    unittest.main()
