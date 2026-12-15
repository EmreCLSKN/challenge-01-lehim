"""training/bolme.py ve K2 kapısı (docs/bolme_raporu.json + test-seti/) birim testleri.

Çalıştırma:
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
BOLME_PY = TRAINING_DIZINI / "bolme.py"

sys.path.insert(0, str(TRAINING_DIZINI))
sys.path.insert(0, str(TAKIM_DIZINI / "src"))

import bolme  # noqa: E402
import onisleme  # noqa: E402

_BILINEAR = getattr(Image, "Resampling", Image).BILINEAR
SINIFLAR = ("pet", "cam", "metal", "kagit-karton")


def _sentetik_gorsel(tohum: int, boyut: tuple[int, int] = (256, 256)) -> Image.Image:
    rng = np.random.default_rng(tohum)
    kaba = rng.integers(30, 225, size=(12, 16, 3), dtype=np.uint8)
    return Image.fromarray(kaba, mode="RGB").resize(boyut, _BILINEAR)


def _kaydet(yol: Path, img: Image.Image) -> Path:
    yol.parent.mkdir(parents=True, exist_ok=True)
    img.save(yol, format="JPEG", quality=92)
    return yol


def _mini_set_kur(kok: Path) -> tuple[Path, Path, Path, Path]:
    egitim_a = kok / "kaynak_a"
    egitim_b = kok / "kaynak_b"
    test_dir = kok / "test-seti" / "goruntuler"
    siniflar_yolu = kok / "test-seti" / "siniflar.txt"
    siniflar_yolu.parent.mkdir(parents=True, exist_ok=True)
    siniflar_yolu.write_text("\n".join(SINIFLAR) + "\n", encoding="utf-8")

    tohum = 100
    for sinif in SINIFLAR:
        for i in range(1, 9):
            tohum += 1
            _kaydet(egitim_a / sinif / f"{sinif}-a{i:03d}_1.jpg", _sentetik_gorsel(tohum))
        for i in range(1, 5):
            tohum += 1
            _kaydet(egitim_b / sinif / f"{sinif}-b{i:03d}_1.jpg", _sentetik_gorsel(tohum))
        for i in range(1, 4):
            tohum += 1
            _kaydet(test_dir / sinif / f"{sinif}-t{i:03d}_1.jpg", _sentetik_gorsel(tohum))
    return egitim_a, egitim_b, test_dir, siniflar_yolu


class BolmeGuvenliYolTesti(unittest.TestCase):
    def test_kok_icindeki_yol_cozulur(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            kok = Path(tmp).resolve()
            self.assertEqual(bolme.guvenli_yol_coz("docs/bolme_raporu.json", kok), kok / "docs" / "bolme_raporu.json")

    def test_kok_disina_cikan_yol_reddedilir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            kok = Path(tmp).resolve()
            for yol in ("../disari.json", "docs/../../disari.json"):
                with self.assertRaises(ValueError):
                    bolme.guvenli_yol_coz(yol, kok)


class BolmeK2Testi(unittest.TestCase):
    def test_kilitli_test_bol_tabakali_ve_sifir_sizinti(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            kok = Path(tmp).resolve()
            egitim_a, egitim_b, test_dir, siniflar_yolu = _mini_set_kur(kok)

            rapor, bolmeler, hatalar = bolme.kilitli_test_bol(
                girdiler=[egitim_a, egitim_b],
                kilitli_test=test_dir,
                siniflar_yolu=siniflar_yolu,
                val_orani=0.25,
                tohum=42,
                hamming_esigi=5,
            )
            self.assertEqual(hatalar, [])
            self.assertEqual(rapor["yakin_kopya_cift_sayisi"], 0)
            self.assertEqual(rapor["goruntu_sayisi"]["test"], 12)
            self.assertEqual(rapor["class_to_idx"], {"pet": 0, "cam": 1, "metal": 2, "kagit-karton": 3})
            self.assertTrue(rapor["kilitli_test_dogrulama"]["siniflar_txt_uyumlu"])
            self.assertTrue(rapor["kilitli_test_dogrulama"]["ood_klasoru_yok"])
            for sinif in SINIFLAR:
                self.assertGreaterEqual(rapor["sinif_dagilimi"]["val"][sinif], 1)
                self.assertGreaterEqual(rapor["sinif_dagilimi"]["train"][sinif], 1)
                self.assertEqual(rapor["sinif_dagilimi"]["test"][sinif], 3)

            train_ids = {bolme.nesne_kimligi(p) for p in bolmeler["train"]}
            val_ids = {bolme.nesne_kimligi(p) for p in bolmeler["val"]}
            test_ids = {bolme.nesne_kimligi(p) for p in bolmeler["test"]}
            self.assertFalse(train_ids & val_ids)
            self.assertFalse(train_ids & test_ids)
            self.assertFalse(val_ids & test_ids)

    def test_havuz_ici_yakin_kopyalar_atomik_kumelenir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            kok = Path(tmp).resolve()
            egitim_a, egitim_b, test_dir, siniflar_yolu = _mini_set_kur(kok)
            ayni = _sentetik_gorsel(999)
            for idx in range(1, 5):
                _kaydet(egitim_a / "pet" / f"pet-kopya{idx:02d}_1.jpg", ayni)

            rapor, bolmeler, hatalar = bolme.kilitli_test_bol(
                girdiler=[egitim_a, egitim_b],
                kilitli_test=test_dir,
                siniflar_yolu=siniflar_yolu,
                val_orani=0.25,
                tohum=42,
                hamming_esigi=5,
            )
            self.assertEqual(hatalar, [])
            self.assertEqual(rapor["yakin_kopya_cift_sayisi"], 0)
            self.assertGreaterEqual(rapor["yakin_kopya_kumeleme"]["coklu_kume_sayisi"], 1)

            kopya_bolmeleri = {
                bolme_adi
                for bolme_adi, yollar in bolmeler.items()
                for y in yollar
                if "kopya" in y.stem
            }
            self.assertEqual(len(kopya_bolmeleri), 1)

    def test_test_seti_sizintisi_ve_ood_klasoru_yakalanir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            kok = Path(tmp).resolve()
            egitim_a, egitim_b, test_dir, siniflar_yolu = _mini_set_kur(kok)
            # Kilitli testten birebir kopyayı eğitim havuzuna sızdır
            test_ornek = next((test_dir / "pet").glob("*.jpg"))
            _kaydet(egitim_a / "pet" / "pet-sizinti_1.jpg", Image.open(test_ornek).convert("RGB"))

            rapor, _, _ = bolme.kilitli_test_bol(
                girdiler=[egitim_a, egitim_b],
                kilitli_test=test_dir,
                siniflar_yolu=siniflar_yolu,
                val_orani=0.25,
                tohum=42,
                hamming_esigi=5,
            )
            self.assertGreater(rapor["yakin_kopya_cift_sayisi"], 0)

            # goruntuler/ altına OOD klasörü konursa K-16/K-19 hatası vermeli
            _kaydet(test_dir / "ood" / "ood-001_1.jpg", _sentetik_gorsel(777))
            _, ozet, test_hatalari = bolme.kilitli_testi_dogrula(test_dir, list(SINIFLAR))
            self.assertFalse(ozet["ood_klasoru_yok"])
            self.assertTrue(any("K-16/K-19" in h for h in test_hatalari))

    def test_cli_kilitli_test_ve_kopyala_uctan_uca(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            kok = Path(tmp).resolve()
            _mini_set_kur(kok)
            sonuc = subprocess.run(
                [
                    sys.executable,
                    str(BOLME_PY),
                    "kaynak_a",
                    "kaynak_b",
                    "--kilitli-test",
                    "test-seti/goruntuler",
                    "--siniflar",
                    "test-seti/siniflar.txt",
                    "--val-orani",
                    "0.25",
                    "--tohum",
                    "42",
                    "--rapor",
                    "rapor.json",
                    "--kopyala",
                    "--cikti",
                    "bolunmus",
                ],
                cwd=kok,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(sonuc.returncode, 0, sonuc.stderr)
            veri = json.loads((kok / "rapor.json").read_text(encoding="utf-8"))
            self.assertEqual(veri["yakin_kopya_cift_sayisi"], 0)
            self.assertEqual(len(list((kok / "bolunmus" / "test").rglob("*.jpg"))), 12)
            self.assertEqual(
                len(list((kok / "bolunmus" / "val").rglob("*.jpg"))),
                veri["goruntu_sayisi"]["val"],
            )


class RepoK2KapisiTesti(unittest.TestCase):
    """Repodaki kilitli test-seti/ ve docs/bolme_raporu.json K2 kapısı kurallarını doğrular."""

    def test_kilitli_test_seti_ve_bolme_raporu_tutarli(self) -> None:
        test_dir = TAKIM_DIZINI / "test-seti" / "goruntuler"
        siniflar_yolu = TAKIM_DIZINI / "test-seti" / "siniflar.txt"
        rapor_yolu = TAKIM_DIZINI / "docs" / "bolme_raporu.json"

        self.assertTrue(rapor_yolu.is_file(), "docs/bolme_raporu.json eksik (G-20 çıktısı)")
        siniflar = bolme.siniflari_oku(siniflar_yolu)
        self.assertEqual(siniflar, list(SINIFLAR))

        dosyalar, ozet, hatalar = bolme.kilitli_testi_dogrula(test_dir, siniflar)
        self.assertEqual(hatalar, [])
        self.assertEqual(ozet["toplam_goruntu"], 120)
        self.assertTrue(ozet["siniflar_txt_uyumlu"])
        self.assertTrue(ozet["ood_klasoru_yok"])
        self.assertEqual(ozet["exif_hatasi"], 0)
        self.assertEqual(ozet["ad_kurali_hatasi"], 0)

        # K-26 / onisleme.yukle uyumluluk kontrolü (her sınıftan ilk görüntü)
        for sinif in siniflar:
            ornek = next((test_dir / sinif).glob("*.jpg"))
            tensor = onisleme.yukle(ornek)
            self.assertEqual(tensor.shape, (1, 3, 224, 224))
            self.assertEqual(tensor.dtype, np.float32)

        rapor = json.loads(rapor_yolu.read_text(encoding="utf-8"))
        self.assertEqual(rapor["yakin_kopya_cift_sayisi"], 0)
        self.assertEqual(rapor["sinif_sirasi"], siniflar)
        self.assertEqual(rapor["class_to_idx"], {s: i for i, s in enumerate(siniflar)})
        self.assertEqual(rapor["goruntu_sayisi"]["test"], 120)
        self.assertEqual(rapor["kilitli_test_dogrulama"]["nesne_kimligi_cakismasi"], 0)
        self.assertEqual(rapor["kilitli_test_dogrulama"]["ood_capraz_yakin_kopya"], 0)

        repodaki_idler = sorted({bolme.nesne_kimligi(y) for y in dosyalar})
        self.assertEqual(rapor["kilitli_test_nesne_kimlikleri"], repodaki_idler)
        self.assertFalse(set(rapor["val_nesne_kimlikleri"]) & set(repodaki_idler))


if __name__ == "__main__":
    unittest.main()
