"""Kart gerektirmeyen testler: ön işleme, NMS, takipçi, JPEG başlığı, çizim. Çalıştırma: python3 src/test_sam3.py"""
import sys
import tempfile
import time
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import takip
from ekran import SHADE, Screen, strip
from sam3_canli import COLORS, VideoFile, draw, jpeg_size
from sam3_hizli import suppress, to_patches

INFO = {"genislik": 336, "yukseklik": 336, "izgara": [24, 24]}


def scene(shift=0, size=(240, 320)):
    """Rastgele dokulu arka plan üstünde, shift piksel sağa kaymış dokulu kare"""
    random = np.random.default_rng(3)
    back = cv2.GaussianBlur(random.integers(0, 120, (*size, 3), np.uint8), (0, 0), 3)
    patch = random.integers(120, 255, (60, 40, 3), np.uint8)
    back[90:150, 100 + shift:140 + shift] = cv2.GaussianBlur(patch, (0, 0), 1)
    return back


class OnIsleme(unittest.TestCase):
    def test_piksel_yerleri_ve_aralik(self):
        image = np.random.default_rng(1).integers(0, 256, (336, 336, 3), np.uint8)
        patches = to_patches(image, INFO)
        self.assertEqual(patches.shape, (1, 588, 24, 24))
        # Kanal sırası: renk (RGB), parça içi satır, parça içi sütun
        for color, row, column, y, x in ((0, 0, 0, 0, 0), (2, 13, 5, 7, 20), (1, 4, 9, 23, 23)):
            expected = image[y * 14 + row, x * 14 + column, 2 - color] / 127.5 - 1
            self.assertAlmostEqual(float(patches[0, color * 196 + row * 14 + column, y, x]), expected, places=5)
        self.assertTrue(-1 <= patches.min() and patches.max() <= 1)


class Nms(unittest.TestCase):
    def test_ortusen_kutudan_guvenlisi_kalir(self):
        rows = np.array([[0.6, 0, 0, 10, 10], [0.9, 1, 1, 10, 10], [0.7, 50, 50, 60, 60]], np.float32)
        kept = np.array(suppress(rows))
        self.assertEqual(sorted(round(float(value), 1) for value in kept[:, 0]), [0.7, 0.9])


class Takipci(unittest.TestCase):
    def test_kutu_nesneyle_kayar(self):
        tracker = takip.Tracker()
        tracker.update(tracker.shrink(scene()), 0.0, 0.0)
        tracker.merge(*tracker.catch_up([(0, 0.9, 100, 90, 140, 150)], 0.0))
        for step in range(1, 6):
            tracker.update(tracker.shrink(scene(step * 4)), step * 0.1, 0.0)
        (_, label, _, x1, _, x2, _), = tracker.boxes()
        self.assertEqual(label, 0)
        self.assertLess(abs((x1 + x2) / 2 - 140), 4)

    def test_kutu_goruntu_disina_tasmaz(self):
        tracker = takip.Tracker()
        tracker.update(tracker.shrink(scene()), 0.0, 0.0)
        tracker.merge(*tracker.catch_up([(1, 0.8, -20, -10, 340, 260)], 0.0))
        (_, _, _, x1, y1, x2, y2), = tracker.boxes()
        self.assertTrue(x1 >= 0 and y1 >= 0 and x2 <= 320 and y2 <= 240)


class Jpeg(unittest.TestCase):
    def test_basliktan_boy(self):
        data = cv2.imencode(".jpg", scene())[1].ravel()
        self.assertEqual(jpeg_size(data), (320, 240))


class Video(unittest.TestCase):
    def test_kendi_hizinda_oynar_buyuk_kareyi_kucultur_ve_biter(self):
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder) / "deneme.avi")
            writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 30, (1920, 1080))
            for _ in range(30):
                writer.write(np.full((1080, 1920, 3), 90, np.uint8))
            writer.release()
            video = VideoFile(path)
            began, items = time.monotonic(), []
            while (item := video.read()) is not None:
                items.append(item)
            video.close()
        self.assertEqual(len(items), 10)                               # 30 kare/sn'den saniyede 10'u alınır
        self.assertEqual(jpeg_size(items[0][1]), (1280, 720))
        self.assertGreater(time.monotonic() - began, 0.85)             # 1 saniyelik video ~1 saniye sürer
        self.assertTrue(all(second[0] > first[0] for first, second in zip(items, items[1:])))

    def test_olmayan_dosya(self):
        with self.assertRaises(SystemExit):
            VideoFile("yok.mp4")


class Cizim(unittest.TestCase):
    def test_kutu_buyutulmus_goruntude_yerinde(self):
        picture = draw(np.zeros((480, 640, 4), np.uint8), [(1, 0, 0.9, 50, 60, 150, 200)], ["insan", "arac"], "", 2.0)
        self.assertEqual(tuple(picture[120, 200, :3]), COLORS[0])      # üst kenar: y = 60 x 2
        self.assertFalse(picture[:20].any())                           # not boşken üst şerit çizilmez

    def test_bilgi_satiri_sutuna_sigar(self):
        row = strip("cok uzun bir bilgi satiri, sutundan genis", 1.0, 480, 70)
        self.assertEqual(row.shape, (70, 480, 4))
        self.assertTrue((row[:, -10:, :3] == SHADE).all() and (row[:, :, :3] != SHADE).any())

    def test_seridi_goruntunun_ustundeki_bos_yere_yazar(self):
        screen = Screen.__new__(Screen)                                # gerçek monitör açılmadan: 1366x768, görüntü 1280x720
        screen.width, screen.height, screen.drawn, screen.bar, screen.panel = 1366, 768, 0.0, None, {}
        screen.pixels = np.zeros((768, 1366, 4), np.uint8)
        large = screen.fit(np.full((720, 1280, 3), 200, np.uint8))
        self.assertEqual(large.shape, (720, 1280, 4))                  # büyütülmedi
        screen.show(large, [("BEAT", 1.0), ("insan: 1", 1.0)])
        self.assertTrue((screen.pixels[48:, 43:1323, :3] == 200).all())
        self.assertTrue((screen.pixels[:48, :, :3] == 255).any())


if __name__ == "__main__":
    unittest.main()
