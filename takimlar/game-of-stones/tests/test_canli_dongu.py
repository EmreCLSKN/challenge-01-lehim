"""src/canli.py ana döngüsü (main) testleri: video dosyası hızı, dosya sonu, kamera kopması.

Kamera yerine sahte bir cv2.VideoCapture verilir; model olarak repodaki model/model.onnx
CPU'da çalışır. Web sunucusu 127.0.0.1'de boş bir portta açılır.
OpenCV (cv2) ya da onnxruntime yoksa atlanır (degerlendir.sh bunları istemez).
Çalıştırma (takım klasöründen): python3 -m unittest discover -s tests
"""
from __future__ import annotations

import importlib.util
import io
import json
import socket
import sys
import threading
import time
import unittest
import urllib.request
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

import numpy as np

KOK = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(KOK / "src"))

EKSIK = [ad for ad in ("cv2", "onnxruntime") if importlib.util.find_spec(ad) is None]
BOS_KARE = np.full((120, 160, 3), 90, dtype=np.uint8)  # düz, boş ışık kutusu


class SahteKamera:
    """cv2.VideoCapture yerine: verilen kareleri sırayla döndürür, sonra okuma başarısız olur.

    `hatalar`: bu sıradaki okumalar (0'dan) bir kez başarısız olur (anlık kamera aksaması).
    """

    def __init__(self, kare_sayisi: int, fps: float = 30.0, hatalar=(), sonsuz: bool = False,
                 okununca=None, kare_uret=None):
        self.kare_sayisi, self.fps, self.hatalar = kare_sayisi, fps, set(hatalar)
        self.sonsuz, self.okununca = sonsuz, okununca
        self.kare_uret = kare_uret or (lambda sira: BOS_KARE.copy())
        self.okuma = 0  # read() çağrısı sayısı
        self.konum = 0  # sıradaki kare
        self.acik = True

    def isOpened(self):
        return self.acik

    def get(self, ozellik):
        import cv2

        return self.fps if ozellik == cv2.CAP_PROP_FPS else 0.0

    def set(self, ozellik, deger):
        import cv2

        if ozellik == cv2.CAP_PROP_POS_FRAMES:
            self.konum = int(deger)
            return True
        return False

    def grab(self):
        if self.konum >= self.kare_sayisi and not self.sonsuz:
            return False
        self.konum += 1
        return True

    def read(self):
        sira = self.okuma
        self.okuma += 1
        if self.okununca:
            self.okununca(self)
        if sira in self.hatalar:
            return False, None
        if self.konum >= self.kare_sayisi and not self.sonsuz:
            return False, None
        self.konum += 1
        return True, self.kare_uret(self.konum - 1)

    def release(self):
        self.acik = False


def nesneli_kare(sira: int) -> np.ndarray:
    """İlk 2 kare boş kutu, sonra ortada sabit duran renkli bir nesne (çıkarım yapılsın diye)."""
    kare = BOS_KARE.copy()
    if sira >= 2:
        kare[30:90, 40:120] = (30, 160, 220)
    return kare


def bos_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def durum_oku(port: int) -> dict:
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/durum", timeout=2) as yanit:
        return json.loads(yanit.read())


@unittest.skipIf(EKSIK, f"eksik paket: {', '.join(EKSIK)}")
class AnaDonguTesti(unittest.TestCase):
    def calistir(self, kameralar, *argumanlar, durdur=None):
        """canli.main()'i sahte kameralarla çalıştırır; (çıkış kodu, stderr) döndürür."""
        import canli

        sira = iter(kameralar)
        self.acilan = 0

        def ac(*_a, **_k):
            self.acilan += 1
            return next(sira)

        with mock.patch("cv2.VideoCapture", side_effect=ac), \
                redirect_stdout(io.StringIO()) as cikti, redirect_stderr(io.StringIO()) as hata:
            kod = canli.main(["--host", "127.0.0.1", *argumanlar], durdur=durdur)
        self.cikti = cikti.getvalue()
        return kod, hata.getvalue()

    def test_video_dosyasi_kendi_hizinda_oynar(self):
        # 15 kare / 30 FPS = 0,5 sn'lik video. Hız ayarı yokken birkaç milisaniyede biterdi.
        t0 = time.perf_counter()
        kod, _ = self.calistir([SahteKamera(15, fps=30.0)], "--kamera", "video.mp4",
                               "--port", "0", "--bitince-cik")
        gecen = time.perf_counter() - t0
        self.assertEqual(kod, 0)
        self.assertGreaterEqual(gecen, 0.45)

    def test_video_bitince_yayin_acik_kalir(self):
        port, durdur, sonuc = bos_port(), threading.Event(), {}

        def is_parcacigi():
            sonuc["kod"], _ = self.calistir([SahteKamera(3, fps=100.0)], "--kamera", "video.mp4",
                                            "--port", str(port), durdur=durdur)

        t = threading.Thread(target=is_parcacigi, daemon=True)
        t.start()
        try:
            son = None
            bitis = time.monotonic() + 15
            while time.monotonic() < bitis:
                try:
                    son = durum_oku(port)
                    if son.get("durum") == "bitti":
                        break
                except OSError:
                    pass
                time.sleep(0.05)
            self.assertEqual(son and son.get("durum"), "bitti")
            time.sleep(0.3)
            self.assertEqual(durum_oku(port)["durum"], "bitti")  # sunucu hâlâ yanıt veriyor
        finally:
            durdur.set()
            t.join(10)
        self.assertEqual(sonuc.get("kod"), 0)

    def test_kameradan_tek_basarisiz_okuma_demoyu_kapatmaz(self):
        durdur = threading.Event()

        def say(kamera):
            if kamera.okuma >= 20:
                durdur.set()

        kamera = SahteKamera(0, sonsuz=True, hatalar={5, 6}, okununca=say)
        kod, _ = self.calistir([kamera], "--kamera", "0", "--port", "0", durdur=durdur)
        self.assertEqual(kod, 0)
        self.assertGreaterEqual(kamera.okuma, 20)

    def test_yanit_vermeyen_kamera_yeniden_acilir_sonra_hata_koduyla_cikar(self):
        ilk, ikinci = SahteKamera(3), SahteKamera(0)  # 3 kareden sonra hiç kare yok
        kod, hata = self.calistir([ilk, ikinci], "--kamera", "0", "--port", "0")
        self.assertEqual(kod, 2)
        self.assertFalse(ilk.acik)  # yeniden açmadan önce bırakıldı
        self.assertGreater(ikinci.okuma, 0)  # yeniden açılan kamera denendi
        self.assertIn("kamera yanıt vermiyor", hata)

    def test_tidl_zorunluyken_cpu_ile_baslamaz(self):
        import onnxruntime

        if "TIDLExecutionProvider" in onnxruntime.get_available_providers():
            self.skipTest("bu ortamda TIDL var")
        kod, hata = self.calistir([SahteKamera(5)], "--kamera", "0", "--port", "0", "--tidl-zorunlu")
        self.assertEqual(kod, 1)
        self.assertIn("TIDLExecutionProvider", hata)
        self.assertEqual(self.acilan, 0)  # kamera hiç açılmadı

    def test_dolu_port_anlasilir_hatayla_kamerasiz_cikar(self):
        with socket.socket() as dolu:
            dolu.bind(("127.0.0.1", 0))
            dolu.listen(1)
            port = dolu.getsockname()[1]
            kod, hata = self.calistir([SahteKamera(5)], "--kamera", "0", "--port", str(port))
        self.assertEqual(kod, 1)
        self.assertIn("--port", hata)
        self.assertEqual(self.acilan, 0)

    def test_isinma_karelerinden_sonra_referans_alinir(self):
        # Kamera açılışta pozlamayı ayarlarken ilk kareler karanlık gelir; bunlar boş kutu
        # referansı olursa boş kutu "nesne var" sayılır.
        import canli

        def kare(sira):
            return np.full((120, 160, 3), 20 if sira < 10 else 90, dtype=np.uint8)

        # Isınmasız: karanlık kare referans olur, sonra tüm kare değişir. Bu artık modele gitmez,
        # "büyük değişim" olarak gösterilir (kutu alanı sınırı); yine de "boş" denmez.
        for isinma, beklenen in ((10, {"bos"}), (0, {"hareketli", "buyuk_degisim"})):
            with self.subTest(isinma=isinma):
                durdur, durumlar = threading.Event(), []

                def kaydet(_yayin, _jpeg, durum, durumlar=durumlar):
                    durumlar.append(durum["durum"])

                kamera = SahteKamera(0, sonsuz=True, kare_uret=kare,
                                     okununca=lambda k, durdur=durdur: k.okuma >= 30 and durdur.set())
                with mock.patch.object(canli.Yayin, "guncelle", autospec=True, side_effect=kaydet):
                    kod, _ = self.calistir([kamera], "--kamera", "0", "--port", "0",
                                           "--isinma-kare", str(isinma), durdur=durdur)
                self.assertEqual(kod, 0)
                self.assertEqual(durumlar[:isinma], ["hazirlaniyor"] * isinma)
                self.assertLessEqual(set(durumlar[12:]), beklenen, durumlar)

    def kayitla(self, kameralar, *argumanlar, durdur=None):
        """calistir() gibi; ayrıca yayına giden her durumu self.durumlar'a yazar."""
        import canli

        self.durumlar = []
        gercek = canli.Yayin.guncelle

        def kaydet(yayin, jpeg, durum):
            self.durumlar.append(dict(durum))
            return gercek(yayin, jpeg, durum)

        with mock.patch.object(canli.Yayin, "guncelle", autospec=True, side_effect=kaydet):
            return self.calistir(kameralar, *argumanlar, durdur=durdur)

    def ozet(self) -> dict:
        satir = next(s for s in self.cikti.splitlines() if s.startswith("Özet:"))
        return dict(parca.split("=", 1) for parca in satir.split()[1:])

    def test_yeniden_acilan_kamera_once_isinir(self):
        # R1: kamera yeniden açılınca pozlama karanlıktan başlar; ısınma yeniden uygulanmazsa
        # eski referansa göre "nesne var" sayılır ve boş kutuda model çalışır.
        durdur = threading.Event()
        ilk = SahteKamera(40, kare_uret=lambda sira: np.full((120, 160, 3), 200, dtype=np.uint8))

        def rampa(sira):  # 20 karede karanlıktan referans parlaklığına, sonra sabit
            return np.full((120, 160, 3), min(200, 10 + 10 * sira), dtype=np.uint8)

        ikinci = SahteKamera(0, sonsuz=True, kare_uret=rampa,
                             okununca=lambda k: k.okuma >= 80 and durdur.set())
        kod, hata = self.calistir([ilk, ikinci], "--kamera", "0", "--port", "0", durdur=durdur)
        self.assertEqual(kod, 0, hata)
        self.assertEqual(self.acilan, 2)
        self.assertEqual(self.ozet()["cikarim"], "0", self.cikti)  # boş kutuda hiç çıkarım yok

    def test_ozet_fps_video_sonundaki_beklemeyi_saymaz(self):
        # R2: video bitince yayında beklenen süre ort_fps'i düşürmemeli.
        port, durdur, sonuc = bos_port(), threading.Event(), {}

        def is_parcacigi():
            sonuc["kod"], _ = self.calistir([SahteKamera(15, fps=30.0)], "--kamera", "video.mp4",
                                            "--port", str(port), durdur=durdur)

        t = threading.Thread(target=is_parcacigi, daemon=True)
        t.start()
        try:
            bitis = time.monotonic() + 15
            while time.monotonic() < bitis:
                try:
                    if durum_oku(port).get("durum") == "bitti":
                        break
                except OSError:
                    pass
                time.sleep(0.05)
            time.sleep(1.0)  # video bitti, yayında bekleniyor
        finally:
            durdur.set()
            t.join(10)
        self.assertEqual(sonuc.get("kod"), 0)
        self.assertGreater(float(self.ozet()["ort_fps"]), 20.0, self.cikti)

    def test_kare_vermeyen_video_hatayla_biter(self):
        # R3: okunamayan dosya --dongu ile sonsuz döngüye girmemeli, onsuz başarı sayılmamalı.
        for ek in ((), ("--dongu",)):
            with self.subTest(ek=ek):
                durdur = threading.Event()
                zamanlayici = threading.Timer(3.0, durdur.set)  # düzeltme yoksa testi asılı bırakma
                zamanlayici.start()
                try:
                    kod, hata = self.calistir([SahteKamera(0, fps=30.0)], "--kamera", "bozuk.mp4",
                                              "--port", "0", *ek, durdur=durdur)
                finally:
                    zamanlayici.cancel()
                self.assertEqual(kod, 1)
                self.assertIn("kare okunamadı", hata)

    def test_kamera_yeniden_baglanirken_ortalama_cikarim_yayinda_kalir(self):
        # R7: "yeniden_baglaniyor" durumunda ortalama/p95 kaybolmamalı (değeriyle).
        kod, _ = self.kayitla([SahteKamera(15, kare_uret=nesneli_kare), SahteKamera(0)],
                              "--kamera", "0", "--port", "0", "--isinma-kare", "0")
        self.assertEqual(kod, 2)
        ara = [d for d in self.durumlar if d["durum"] == "yeniden_baglaniyor"]
        self.assertTrue(ara)
        self.assertGreater(ara[-1]["cikarim_sayisi"], 0)
        self.assertIsNotNone(ara[-1]["ort_cikarim_ms"])
        self.assertIsNotNone(ara[-1]["p95_cikarim_ms"])

    def test_video_bitti_durumunda_ortalama_alanlari(self):
        port, durdur, sonuc = bos_port(), threading.Event(), {}

        def is_parcacigi():
            sonuc["kod"], _ = self.calistir([SahteKamera(15, fps=100.0, kare_uret=nesneli_kare)],
                                            "--kamera", "video.mp4", "--port", str(port), durdur=durdur)

        t = threading.Thread(target=is_parcacigi, daemon=True)
        t.start()
        try:
            son, bitis = None, time.monotonic() + 15
            while time.monotonic() < bitis:
                try:
                    son = durum_oku(port)
                    if son.get("durum") == "bitti":
                        break
                except OSError:
                    pass
                time.sleep(0.05)
        finally:
            durdur.set()
            t.join(10)
        self.assertEqual(son and son.get("durum"), "bitti")
        self.assertGreater(son["cikarim_sayisi"], 0)
        self.assertIsNotNone(son["ort_cikarim_ms"])
        self.assertIsNotNone(son["p95_cikarim_ms"])

    def test_ozet_fps_kapanis_beklemesini_saymaz(self):
        # R2 (kamera/Ctrl+C yolu): sunucu kapanışı (~0,5 sn) özet ort_fps'e girmemeli.
        import canli

        def yavas(kamera):
            time.sleep(1 / 30)
            if kamera.okuma >= 30:
                raise KeyboardInterrupt  # kamera kipinde olağan çıkış Ctrl+C

        gercek = canli.ThreadingHTTPServer.shutdown

        def yavas_kapanis(sunucu):
            time.sleep(1.0)
            gercek(sunucu)

        with mock.patch.object(canli.ThreadingHTTPServer, "shutdown", yavas_kapanis):
            kod, _ = self.calistir([SahteKamera(0, sonsuz=True, okununca=yavas)], "--kamera", "0",
                                   "--port", "0")
        self.assertEqual(kod, 0)
        self.assertGreater(float(self.ozet()["ort_fps"]), 20.0, self.cikti)

    def test_gurultulu_bos_kutu_bos_kalir(self):
        # Karanlıkta yüksek kazanç: 640x480 karede piksel başına σ=16 gürültü. Kapı için küçültme
        # blok ortalaması almazsa (INTER_LINEAR) gürültü eşiği aşıp boş kutuyu "nesne var" yapıyordu.
        def gurultulu(sira):
            rng = np.random.default_rng(sira)
            return np.clip(90 + rng.normal(0, 16, (480, 640, 3)), 0, 255).astype(np.uint8)

        kod, _ = self.kayitla([SahteKamera(12, kare_uret=gurultulu)], "--kamera", "video.mp4",
                              "--port", "0", "--bitince-cik")
        self.assertEqual(kod, 0)
        self.assertEqual({d["durum"] for d in self.durumlar}, {"bos"})

    def test_kutu_alan_siniri_komut_satirindan_gecer(self):
        # İlk kare referans; sonra tüm kare aydınlanır (ışık değişimi): varsayılanda modele gitmez.
        def kare(sira):
            return np.full((120, 160, 3), 90 if sira == 0 else 200, dtype=np.uint8)

        for ek, beklenen in (((), "buyuk_degisim"), (("--kutu-alan-siniri", "1"), "sabit")):
            with self.subTest(ek=ek):
                kod, _ = self.kayitla([SahteKamera(12, kare_uret=kare)], "--kamera", "video.mp4",
                                      "--port", "0", "--bitince-cik", *ek)
                self.assertEqual(kod, 0)
                self.assertIn(beklenen, {d["durum"] for d in self.durumlar})

    def test_windows_konsolunda_turkce_cikti_demoyu_durdurmaz(self):
        # Windows'ta çıktı dosyaya yönlendirilince akış cp1252 olur; "çık" yazarken çöküyordu.
        import canli

        akis = io.TextIOWrapper(io.BytesIO(), encoding="cp1252")
        with mock.patch("cv2.VideoCapture", return_value=SahteKamera(3)), \
                redirect_stdout(akis), redirect_stderr(io.StringIO()):
            kod = canli.main(["--host", "127.0.0.1", "--kamera", "video.mp4", "--port", "0", "--bitince-cik"])
        self.assertEqual(kod, 0)

    def test_video_kare_hizi_dosya_fps_ini_asmaz(self):
        # R11: ilk aralık döngüden önceki ana göre ölçülünce FPS ilk saniyelerde yüzlerce çıkıyordu.
        kod, _ = self.kayitla([SahteKamera(30, fps=30.0)], "--kamera", "video.mp4", "--port", "0",
                              "--bitince-cik")
        self.assertEqual(kod, 0)
        fpsler = [d["fps"] for d in self.durumlar if d.get("fps") is not None]
        self.assertTrue(fpsler)
        self.assertLess(max(fpsler), 40.0, fpsler[:5])

    def test_cikista_ozet_satiri_yazilir(self):
        kod, _ = self.calistir([SahteKamera(10, fps=200.0)], "--kamera", "video.mp4", "--port", "0",
                               "--bitince-cik")
        self.assertEqual(kod, 0)
        ozet = [s for s in self.cikti.splitlines() if s.startswith("Özet:")]
        self.assertEqual(len(ozet), 1, self.cikti)
        for alan in ("kare=", "cikarim=", "ort_ms=", "p95_ms=", "ort_fps=", "saglayici="):
            self.assertIn(alan, ozet[0])
        # 200 FPS'lik videoda işleme yavaş kalırsa (O1'de TIDL ilk kareleri) gecikmiş kareler bilerek atlanır.
        kare = int(ozet[0].split("kare=")[1].split()[0])
        self.assertTrue(1 <= kare <= 10, ozet[0])


if __name__ == "__main__":
    unittest.main()
