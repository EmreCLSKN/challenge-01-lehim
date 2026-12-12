"""kamera.py testleri (kartsız, kamerasız): kamera okuma iş parçacığı ve yayın tamponu.
    python3 src/test_kamera.py
Video dosyası, web akışı ve kayıtla uçtan uca sınama training/README.md'de yazılıdır.
"""

from __future__ import annotations

import sys
import threading
import time
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kamera import KameraOkuyucu, Yayin  # noqa: E402


class SahteKamera:
    """Belirli sayıda kare verip sonra 'kablo çıktı' gibi okuma hatası döndürür."""

    def __init__(self, kare_sayisi: int, aralik_sn: float = 0.005):
        self.kalan, self.aralik_sn, self.no = kare_sayisi, aralik_sn, 0

    def read(self):
        time.sleep(self.aralik_sn)
        if self.kalan <= 0:
            return False, None
        self.kalan -= 1
        self.no += 1
        return True, np.full((4, 4, 3), self.no, dtype=np.uint8)


class KameraOkuyucuTesti(unittest.TestCase):
    def test_hep_en_yeni_kare_ve_kopukta_hata(self):
        okuyucu = KameraOkuyucu(SahteKamera(kare_sayisi=20))
        okuyucu.start()
        kare, sira = okuyucu.sonraki(0)
        self.assertGreaterEqual(sira, 1)
        time.sleep(0.05)  # çıkarım yavaşmış gibi bekle: arada gelen kareler atlanmalı
        sonraki_kare, sonraki_sira = okuyucu.sonraki(sira)
        self.assertGreater(sonraki_sira, sira + 1)
        self.assertEqual(int(sonraki_kare[0, 0, 0]), sonraki_sira)
        with self.assertRaises(RuntimeError):  # 20 kareden sonra okuma hatası
            while True:
                _, sira = okuyucu.sonraki(sira)
        okuyucu.join(timeout=1.0)
        self.assertFalse(okuyucu.is_alive())


class YayinTesti(unittest.TestCase):
    def test_bekleyen_istemci_yeni_karede_uyanir(self):
        yayin = Yayin()
        sonuc = {}

        def istemci():
            sonuc["jpeg"], sonuc["sira"] = yayin.bekle(0, zaman_asimi=2.0)

        is_parcacigi = threading.Thread(target=istemci)
        is_parcacigi.start()
        time.sleep(0.05)
        yayin.guncelle(b"kare-1")
        is_parcacigi.join(timeout=1.0)
        self.assertEqual((sonuc["jpeg"], sonuc["sira"]), (b"kare-1", 1))

    def test_kapanirken_bekleyen_istemci_takilmaz(self):
        yayin = Yayin()
        baslangic = time.perf_counter()
        threading.Timer(0.05, lambda: (setattr(yayin, "kapaniyor", True), yayin.kosul.acquire(),
                                       yayin.kosul.notify_all(), yayin.kosul.release())).start()
        yayin.bekle(0, zaman_asimi=2.0)
        self.assertLess(time.perf_counter() - baslangic, 1.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
