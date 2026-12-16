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

    def test_kare_bir_kez_kodlanir_istemciler_paylasir(self):
        kodlamalar = []
        yayin = Yayin(kodlayici=lambda kare: (kodlamalar.append(kare), f"jpeg-{kare}".encode())[1])
        yayin.guncelle("k1")
        self.assertEqual(yayin.bekle(0, 0.1), (b"jpeg-k1", 1))
        self.assertEqual(yayin.bekle(0, 0.1), (b"jpeg-k1", 1))   # ikinci istemci: yeniden kodlanmaz
        self.assertEqual(kodlamalar, ["k1"])
        self.assertEqual(Yayin().bekle(0, 0.01), (b"", 0))         # henüz kare yok

    def test_kaydedici_kareleri_sirayla_yazar(self):
        import kamera
        yazilan = []

        class SahteYazici:
            def write(self, kare): yazilan.append(int(kare[0, 0, 0]))
            def release(self): yazilan.append("kapandı")

        eski_yazici = kamera.cv2.VideoWriter
        kamera.cv2.VideoWriter = lambda *argumanlar: SahteYazici()
        try:
            kaydedici = kamera.Kaydedici(Path("yok.mp4"), 15.0)
            kaydedici.start()
            for no in range(100):   # kuyruktan uzun: döngü beklemeli, kare atlanmamalı
                kaydedici.ekle(np.full((4, 4, 3), no % 256, dtype=np.uint8))
            kaydedici.bitir()
        finally:
            kamera.cv2.VideoWriter = eski_yazici
        self.assertEqual(yazilan, list(range(100)) + ["kapandı"])

    def test_kamera_kaydi_gercek_hizda(self):
        import kamera
        # kayıt iş parçacığı başlatılmaz: yalnız kuyruğa giren kareler sayılır
        for islenen_fps in (6.0, 15.0, 40.0):   # kayıt hızından yavaş, eşit, hızlı
            kaydedici = kamera.Kaydedici(Path("yok.mp4"), 15.0)
            kaydedici.kuyruk.maxsize = 0
            for no in range(int(islenen_fps * 10) + 1):
                kaydedici.ekle(no, no / islenen_fps)
            self.assertAlmostEqual(kaydedici.kuyruk.qsize() / 15.0, 10.0, delta=0.15)   # 10 sn'lik çekim 10 sn oynar
            sirali = list(kaydedici.kuyruk.queue)
            self.assertEqual(sirali, sorted(sirali))

    def test_kapanirken_bekleyen_istemci_takilmaz(self):
        yayin = Yayin()
        baslangic = time.perf_counter()
        threading.Timer(0.05, lambda: (setattr(yayin, "kapaniyor", True), yayin.kosul.acquire(),
                                       yayin.kosul.notify_all(), yayin.kosul.release())).start()
        yayin.bekle(0, zaman_asimi=2.0)
        self.assertLess(time.perf_counter() - baslangic, 1.0)


class CizimVeKameraAyariTesti(unittest.TestCase):
    def test_kutu_rengi_dubanin_rengi(self):
        import kamera
        adlar = (Path(__file__).resolve().parent.parent / "test-seti" / "siniflar.txt").read_text(encoding="utf-8").split()
        self.assertEqual(set(adlar), set(kamera.SINIF_RENKLERI))   # sınıf adı değişirse kutular mor çizilirdi
        for no, ad in enumerate(adlar):
            kare = kamera.ciz(np.full((200, 200, 3), 90, np.uint8), np.array([[no, 0.9, 0.3, 0.5, 0.7, 0.9]]), adlar, "")
            self.assertEqual(tuple(int(d) for d in kare[140, 60]), kamera.SINIF_RENKLERI[ad])
        mavi, yesil, kirmizi = kamera.SINIF_RENKLERI["red_buoy"]
        self.assertTrue(kirmizi > 200 and yesil < 50 and mavi < 50)

    def test_kamera_boyutu_istenir_ve_gercek_deger_bildirilir(self):
        import kamera

        class SahteYakalayici:
            def __init__(self, izinli): self.izinli, self.degerler = izinli, {}
            def set(self, ozellik, deger):
                if self.izinli: self.degerler[ozellik] = deger
            def get(self, ozellik):
                return self.degerler.get(ozellik, {kamera.cv2.CAP_PROP_FRAME_WIDTH: 640.0, kamera.cv2.CAP_PROP_FRAME_HEIGHT: 480.0,
                                                  kamera.cv2.CAP_PROP_FPS: 30.0}.get(ozellik, 0.0))
        self.assertEqual(kamera.boyut_oku("1280x720"), (1280, 720))
        self.assertEqual(kamera.kamera_ayarla(SahteYakalayici(True), (1280, 720)), "Kamera: 1280x720 MJPG, 30 FPS")
        self.assertIn("UYARI", kamera.kamera_ayarla(SahteYakalayici(False), (1280, 720)))


if __name__ == "__main__":
    unittest.main(verbosity=2)
