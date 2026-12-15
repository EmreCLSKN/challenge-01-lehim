"""Gerçek model/model.onnx ile canlı demo hattı ve değerlendirme hattı tutarlılığı (G-32).

Işık kutusu karesi benzetilir: açık renkli düz zemin (640x480) üzerine kilitli test setinden
bir görüntü, karenin küçük bir kısmını kaplayacak şekilde yerleştirilir. Canlı hat (kapı +
nesne kutusu + kırpma + oylama) bu kareden, değerlendirme hattının (degerlendir.py ile aynı
önişleme) özgün görüntü için verdiği kararla aynı kararı vermelidir.

Model tüm kareyi görürse (eski davranış, --tam-kare) nesne küçükken doğruluk çok düşer; bu test
kırpmanın bu kaybı geri aldığını da sınar. model/model.onnx ya da onnxruntime yoksa atlanır.
OpenCV gerekmez (küçültme numpy adımlamasıyla yapılır).
"""
from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

import numpy as np

TAKIM = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TAKIM / "src"))
import canli  # noqa: E402
import karar  # noqa: E402
import onisleme  # noqa: E402
from canli_mantik import CanliKarar, KareKapisi, Oylama  # noqa: E402

MODEL = TAKIM / "model" / "model.onnx"
HAZIR = MODEL.is_file() and importlib.util.find_spec("onnxruntime") is not None
ZEMIN = (225, 222, 220)  # BGR: açık gri ışık kutusu zemini
H, W = 480, 640
SINIF_BASI = 10


def kompozit_bgr(rgb: np.ndarray, olcek: float, konum: tuple[float, float]) -> np.ndarray:
    """Görüntüyü, uzun kenarı karenin kısa kenarının `olcek` katı olacak şekilde zemine koyar."""
    from PIL import Image

    kare = np.empty((H, W, 3), dtype=np.uint8)
    kare[:] = ZEMIN
    s = olcek * min(H, W) / max(rgb.shape[:2])
    h, w = int(rgb.shape[0] * s), int(rgb.shape[1] * s)
    y, x = int((H - h) * konum[0]), int((W - w) * konum[1])
    kare[y:y + h, x:x + w] = np.asarray(Image.fromarray(rgb).resize((w, h)))[..., ::-1]
    return kare


def kucult(bgr: np.ndarray) -> np.ndarray:
    return bgr[::4, ::4]  # 480x640 -> 120x160 (canli.py'deki küçük kareyle aynı boyut)


@unittest.skipUnless(HAZIR, "model/model.onnx ya da onnxruntime yok")
class GercekModelTutarlilikTesti(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import onnxruntime as ort
        from PIL import Image

        cls.oturum = ort.InferenceSession(str(MODEL), providers=["CPUExecutionProvider"])
        cls.girdi = cls.oturum.get_inputs()[0].name
        cls.siniflar = (TAKIM / "test-seti" / "siniflar.txt").read_text(encoding="utf-8").split()
        cls.ayar = karar.esik_yukle(TAKIM / "model" / "esik.json")
        cls.ornekler = []  # (rgb, değerlendirme sınıfı, değerlendirme kararı, sıra)
        for sinif in cls.siniflar:
            yollar = sorted((TAKIM / "test-seti" / "goruntuler" / sinif).glob("*.jpg"))[:SINIF_BASI]
            for j, yol in enumerate(yollar):
                logit = cls.oturum.run(None, {cls.girdi: onisleme.yukle(yol)})[0].reshape(-1)
                tahmin = cls.siniflar[int(np.argmax(logit))]
                e = float(karar.enerji(logit, cls.ayar["T"]))
                with Image.open(yol) as img:
                    rgb = np.asarray(img.convert("RGB"))
                cls.ornekler.append((rgb, tahmin, karar.karar_ver(tahmin, e, cls.ayar["esik"]), j))

    def canli_karar(self, bgr: np.ndarray, kirpma: bool) -> dict:
        bos = np.empty((H, W, 3), dtype=np.uint8)
        bos[:] = ZEMIN
        kapi = KareKapisi(sabit_kare=3)
        kapi.referans_al(kucult(bos))
        ck = CanliKarar(self.siniflar, self.ayar, kapi, Oylama(5))
        for _ in range(8):  # nesne konulduktan sonra 8 sabit kare: 3 kare bekleme + 5 oy
            durum = ck.isle(kucult(bgr), lambda kutu: self.oturum.run(
                None, {self.girdi: canli.model_girdisi(bgr, kutu, kirpma)})[0])
        return durum

    def uyum(self, olcek: float, kirpma: bool) -> tuple[float, float]:
        sinif_uyum = karar_uyum = 0
        for rgb, tahmin, beklenen, j in self.ornekler:
            durum = self.canli_karar(kompozit_bgr(rgb, olcek, ((j % 3) / 2, (j % 5) / 4)), kirpma)
            sinif_uyum += durum["anlik_sinif"] == tahmin
            karar_uyum += durum["karar"] == beklenen
        n = len(self.ornekler)
        return sinif_uyum / n, karar_uyum / n

    def test_kucuk_nesnede_canli_karar_degerlendirmeyle_tutarli(self):
        # Nesne karenin ~%35'i: kırpmayla ölçülen uyum ~%88-90 (40 görüntü).
        sinif_uyum, karar_uyum = self.uyum(0.35, kirpma=True)
        self.assertGreaterEqual(sinif_uyum, 0.8)
        self.assertGreaterEqual(karar_uyum, 0.8)

    def test_buyuk_nesnede_canli_karar_degerlendirmeyle_tutarli(self):
        sinif_uyum, karar_uyum = self.uyum(0.6, kirpma=True)
        self.assertGreaterEqual(sinif_uyum, 0.8)
        self.assertGreaterEqual(karar_uyum, 0.8)

    def test_kirpma_tam_kareden_belirgin_iyi(self):
        kirpik, _ = self.uyum(0.35, kirpma=True)
        tam, _ = self.uyum(0.35, kirpma=False)
        self.assertGreaterEqual(kirpik - tam, 0.2)

    def test_nesne_kutusu_yerlestirilen_goruntuyu_kapsar(self):
        rgb = self.ornekler[0][0]
        bgr = kompozit_bgr(rgb, 0.35, (0.5, 0.5))
        durum = self.canli_karar(bgr, kirpma=True)
        x0, y0, x1, y1 = durum["kutu"]
        s = 0.35 * min(H, W) / max(rgb.shape[:2])
        h, w = int(rgb.shape[0] * s), int(rgb.shape[1] * s)
        gy, gx = (H - h) // 2, (W - w) // 2
        # Kutu, yerleştirilen görüntüyü (4 piksellik küçültme payıyla) kapsamalı.
        self.assertLessEqual(x0 * W, gx + 4)
        self.assertLessEqual(y0 * H, gy + 4)
        self.assertGreaterEqual(x1 * W, gx + w - 4)
        self.assertGreaterEqual(y1 * H, gy + h - 4)


if __name__ == "__main__":
    unittest.main()
