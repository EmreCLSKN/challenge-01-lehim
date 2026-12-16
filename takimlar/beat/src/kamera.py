#!/usr/bin/env python3
"""Canlı duba tespiti: kameradan (ya da video dosyasından) kare alır, cikarim.py ile T3 Gemstone O1'in
hızlandırıcısında tespit yapar, kutuları çizip tarayıcıya MJPEG akışı olarak yayınlar.

Minimal imajda ekran olmadığı için görüntü tarayıcıdan izlenir. Varsayılan olarak yalnızca kartın kendisine
(127.0.0.1) yayın yapılır; bilgisayardan izlemek için SSH tüneli açılır:
    bilgisayarda:  ssh -L 8080:localhost:8080 gemstone@<kart-ip>   ->  tarayıcıda http://localhost:8080

Kartta (Edge AI ortamı yüklüyken):
    sudo su
    source /opt/t3-edgeai-env
    python3 src/kamera.py --kaynak 0                       # USB kamera (/dev/video0)
    python3 src/kamera.py --kaynak 0 --kayit demo.mp4      # aynı anda çizimli videoyu kaydet
    python3 src/kamera.py --kaynak deneme.mp4 --dongu      # kamera yerine video dosyası
Uygulama internet gerektirmez. Ctrl+C ile durur.
"""

from __future__ import annotations

import argparse
import queue
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cikarim import cv2, tespitci_olustur  # noqa: E402

# ==== AYARLAR ====
TAKIM_DIZINI = Path(__file__).resolve().parent.parent
VARSAYILAN_PORT = 8080
VARSAYILAN_ADRES = "127.0.0.1"   # yalnız kartın kendisi; ağa açmak için --adres 0.0.0.0
GOSTERIM_ESIGI = 0.3             # ekrana çizilecek en düşük güven (mAP ölçümünde eşik yoktur)
GOSTERIM_NMS_IOU = 0.45          # ekranda aynı dubaya üst üste kutu çizilmesin; ölçüm 0.7 kullanır (doğrulama setinde
                                 # mAP@0.5 0.7 ile 0.910, 0.45 ile 0.908)
JPEG_KALITESI = 80
YAYIN_GENISLIGI = 960            # tarayıcı akışı bu genişliğe küçültülür (tespiti ve kaydı etkilemez; 0 = küçültme)
KAYIT_KUYRUGU = 64               # kayıt iş parçacığı geride kalırsa en çok bu kadar kare bekler (sonra döngü bekler)
RAPOR_ARALIGI_SN = 5.0           # konsola FPS/gecikme yazma aralığı
ASCII_HARFLER = str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosuCGIOSU")
KAMERA_BOYUTU = "1280x720"       # istenmezse çoğu USB kamera 640x480 (4:3) açılır; model 16:9 kareyle eğitildi
KAMERA_KAYIT_FPS = 15.0          # kameradan kaydedilen videonun sabit hızı (kareler gerçek zamana göre yazılır)
# Kutu rengi dubanın rengidir (BGR). Siyah dubanın kutusu koyu suda kaybolmasın diye beyaz çizilir.
SINIF_RENKLERI = {"orange_buoy": (0, 140, 255), "yellow_buoy": (0, 230, 255), "red_buoy": (0, 0, 255),
                  "green_buoy": (0, 200, 0), "black_buoy": (255, 255, 255)}
BILINMEYEN_RENK = (255, 0, 255)

SAYFA = """<!doctype html><html lang="tr"><head><meta charset="utf-8"><title>BEAT - canlı duba tespiti</title>
<style>body{margin:0;background:#111;color:#ddd;font-family:sans-serif;text-align:center}
img{max-width:100vw;max-height:92vh}</style></head>
<body><p>BEAT - T3 Gemstone O1 canlı duba tespiti</p><img src="/akis" alt="canlı akış"></body></html>"""


def jpeg_kodlayici(genislik: int = YAYIN_GENISLIGI):
    """Kareyi (gerekirse küçültüp) JPEG'e çeviren işlev. Kodlama tespit döngüsünde DEĞİL, akışı isteyen HTTP
    iş parçacığında yapılır: 1920x1080 JPEG kartın CPU'sunda kare başına onlarca ms tutar ve izleyen yoksa hiç yapılmaz."""
    def kodla(kare):
        if genislik and kare.shape[1] > genislik:
            kare = cv2.resize(kare, (genislik, int(round(kare.shape[0] * genislik / kare.shape[1]))),
                              interpolation=cv2.INTER_AREA)
        basarili, jpeg = cv2.imencode(".jpg", kare, [cv2.IMWRITE_JPEG_QUALITY, JPEG_KALITESI])
        return jpeg.tobytes() if basarili else b""
    return kodla


class Yayin:
    """Son çizilmiş kareyi tutar; HTTP istemcileri yeni kare gelince uyandırılır. Kare ilk isteyen istemci için bir
    kez kodlanır, aynı kareyi isteyen diğer istemciler bu kodlamayı paylaşır."""

    def __init__(self, kodlayici=None):
        self.kosul = threading.Condition()
        self.kodlama_kilidi = threading.Lock()
        self.kodlayici = kodlayici or (lambda kare: kare)
        self.kare, self.sira = None, 0
        self.kodlu, self.kodlu_sira = b"", -1
        self.kapaniyor = False

    def guncelle(self, kare) -> None:
        with self.kosul:
            self.kare, self.sira = kare, self.sira + 1
            self.kosul.notify_all()

    def bekle(self, son_sira: int, zaman_asimi: float = 2.0) -> tuple[bytes, int]:
        with self.kosul:
            self.kosul.wait_for(lambda: self.sira != son_sira or self.kapaniyor, timeout=zaman_asimi)
            kare, sira = self.kare, self.sira
        if kare is None:
            return b"", sira
        with self.kodlama_kilidi:  # tespit döngüsünü bekletmeden, kosul kilidinin DIŞINDA kodlanır
            if self.kodlu_sira != sira:
                self.kodlu, self.kodlu_sira = self.kodlayici(kare), sira
            return self.kodlu, sira


class Kaydedici(threading.Thread):
    """Çizilmiş kareleri ayrı iş parçacığında .mp4'e yazar: video kodlama tespit döngüsünü yavaşlatmasın.
    Kuyruğa giren kare atlanmaz; kuyruk dolarsa döngü bekler (demo videosu eksiksiz olmalı)."""

    def __init__(self, yol: Path, fps: float):
        super().__init__(daemon=True)
        self.yol, self.fps = yol, fps
        self.kuyruk: queue.Queue = queue.Queue(maxsize=KAYIT_KUYRUGU)
        self.yazici, self.yazilacak = None, 0

    def ekle(self, kare, gecen_sn: float | None = None) -> None:
        """gecen_sn (kameranın ilk karesinden bu yana geçen süre) verilirse video gerçek hızda oynar: işlenen kare
        hızı kaydın hızından düşükse kare tekrarlanır, yüksekse arada kare atlanır. Verilmezse (video dosyası)
        her kare bir kez yazılır."""
        tekrar = 1 if gecen_sn is None else max(0, int(gecen_sn * self.fps) + 1 - self.yazilacak)
        self.yazilacak += tekrar
        for _ in range(tekrar):
            self.kuyruk.put(kare)

    def run(self):
        while True:
            kare = self.kuyruk.get()
            if kare is None:
                break
            if self.yazici is None:
                self.yol.parent.mkdir(parents=True, exist_ok=True)
                self.yazici = cv2.VideoWriter(str(self.yol), cv2.VideoWriter_fourcc(*"mp4v"), self.fps,
                                              (kare.shape[1], kare.shape[0]))
            self.yazici.write(kare)
        if self.yazici is not None:
            self.yazici.release()

    def bitir(self) -> None:
        self.kuyruk.put(None)
        self.join()


def istek_isleyici(yayin: Yayin):
    class Isleyici(BaseHTTPRequestHandler):
        def log_message(self, *argumanlar):  # her isteği konsola yazmasın
            pass

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                govde = SAYFA.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(govde)))
                self.end_headers()
                self.wfile.write(govde)
            elif self.path == "/kare.jpg":
                jpeg, _ = yayin.bekle(-1, 0)
                self.send_response(200 if jpeg else 503)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(jpeg)))
                self.end_headers()
                self.wfile.write(jpeg)
            elif self.path == "/akis":
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=kare")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                sira = -1
                try:
                    while not yayin.kapaniyor:
                        jpeg, yeni_sira = yayin.bekle(sira)
                        if yeni_sira == sira or not jpeg:
                            continue
                        sira = yeni_sira
                        self.wfile.write(b"--kare\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                         + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n")
                except (BrokenPipeError, ConnectionResetError):
                    pass  # tarayıcı sekmesi kapandı
            else:
                self.send_error(404)

    return Isleyici


class KameraOkuyucu(threading.Thread):
    """Kameradan sürekli okuyup yalnızca en son kareyi tutar: çıkarım yavaşsa eski kareler birikmez (gecikme artmaz)."""

    def __init__(self, yakalayici):
        super().__init__(daemon=True)
        self.yakalayici = yakalayici
        self.kosul = threading.Condition()
        self.kare, self.sira, self.calisiyor, self.hata = None, 0, True, None

    def run(self):
        while self.calisiyor:
            basarili, kare = self.yakalayici.read()
            with self.kosul:
                if not basarili:
                    self.hata, self.calisiyor = "kameradan kare okunamadı (kablo çıktı mı?)", False
                else:
                    self.kare, self.sira = kare, self.sira + 1
                self.kosul.notify_all()

    def sonraki(self, son_sira: int):
        with self.kosul:
            self.kosul.wait_for(lambda: self.sira != son_sira or not self.calisiyor, timeout=5.0)
            if self.hata:
                raise RuntimeError(self.hata)
            if self.sira == son_sira:
                raise RuntimeError("5 sn içinde kameradan yeni kare gelmedi")
            return self.kare, self.sira


def boyut_oku(metin: str) -> tuple[int, int]:
    """'1280x720' -> (1280, 720)"""
    try:
        genislik, yukseklik = (int(parca) for parca in metin.lower().split("x"))
    except ValueError:
        raise argparse.ArgumentTypeError(f"'1280x720' biçiminde olmalı: {metin}") from None
    if genislik <= 0 or yukseklik <= 0:
        raise argparse.ArgumentTypeError(f"boyut pozitif olmalı: {metin}")
    return genislik, yukseklik


def kamera_ayarla(yakalayici, boyut: tuple[int, int]) -> str:
    """USB kameradan istenen boyutu ve MJPG biçimini ister (ham YUYV 1280x720 USB 2.0'da ~10 FPS'e düşer). Kamera
    desteklemezse sürücü en yakınını seçer; bu yüzden istenen değil, sürücünün bildirdiği değer döndürülür."""
    yakalayici.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    yakalayici.set(cv2.CAP_PROP_FRAME_WIDTH, boyut[0])
    yakalayici.set(cv2.CAP_PROP_FRAME_HEIGHT, boyut[1])
    genislik, yukseklik = (int(yakalayici.get(o)) for o in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT))
    bicim = int(yakalayici.get(cv2.CAP_PROP_FOURCC)).to_bytes(4, "little", signed=True).decode("ascii", "replace")
    bilgi = f"Kamera: {genislik}x{yukseklik} {bicim.strip(chr(0))}, {yakalayici.get(cv2.CAP_PROP_FPS):.0f} FPS"
    return bilgi if (genislik, yukseklik) == boyut else f"{bilgi}  UYARI: {boyut[0]}x{boyut[1]} istendi, kamera vermedi"


def kaynak_ac(kaynak: str, boyut: tuple[int, int] | None = None):
    """'0' gibi sayı -> /dev/videoN; '!' içeren metin -> GStreamer hattı; diğerleri dosya ya da aygıt yolu.
    boyut yalnız doğrudan açılan kameraya uygulanır (GStreamer hattında boyut hattın içinde verilir)."""
    if cv2 is None:
        raise RuntimeError("OpenCV (cv2) yok: kamera ve video okumak için gerekli. src/ortam_raporu.py çıktısına bakın.")
    v4l2 = kaynak.isdigit() or (kaynak.startswith("/dev/") and "!" not in kaynak)
    if v4l2:
        yakalayici, kamera_mi = cv2.VideoCapture(int(kaynak) if kaynak.isdigit() else kaynak, cv2.CAP_V4L2), True
    elif "!" in kaynak:
        yakalayici, kamera_mi = cv2.VideoCapture(kaynak, cv2.CAP_GSTREAMER), True
    else:
        yakalayici, kamera_mi = cv2.VideoCapture(kaynak), False
    if not yakalayici.isOpened():
        ipucu = ("Kamera takılı mı? 'ls /dev/video*' ile aygıtı görün, başka bir program kamerayı kullanıyor olabilir."
                 if kamera_mi else "Dosya yolu doğru mu, dosya bozuk mu?")
        raise RuntimeError(f"kaynak açılamadı: {kaynak}. {ipucu}")
    if v4l2 and boyut:
        print(kamera_ayarla(yakalayici, boyut), flush=True)
    return yakalayici, kamera_mi


def ciz(kare: np.ndarray, tespitler: np.ndarray, sinif_adlari: list[str], bilgi: str) -> np.ndarray:
    yukseklik, genislik = kare.shape[:2]
    for sinif, guven, x1, y1, x2, y2 in tespitler:
        if guven < GOSTERIM_ESIGI:
            continue
        sol_ust = (int(x1 * genislik), int(y1 * yukseklik))
        ad = sinif_adlari[int(sinif)] if int(sinif) < len(sinif_adlari) else str(int(sinif))
        renk = SINIF_RENKLERI.get(ad, BILINMEYEN_RENK)
        cv2.rectangle(kare, sol_ust, (int(x2 * genislik), int(y2 * yukseklik)), renk, 2)
        ad = ad.translate(ASCII_HARFLER)  # cv2.putText Türkçe harf çizemez ('Taşıt' -> 'Tasit'; yalnız ekrandaki etiket)
        # Üstteki bilgi çubuğu ~26 px; kutu üste yakınsa etiket çubuğun altında kalmasın diye kutunun içine yazılır.
        etiket_y = sol_ust[1] - 6 if sol_ust[1] > 46 else sol_ust[1] + 20
        cv2.putText(kare, f"{ad} {guven:.2f}", (sol_ust[0] + 3, etiket_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, renk, 2, cv2.LINE_AA)
    cv2.rectangle(kare, (0, 0), (min(genislik, 12 + 9 * len(bilgi)), 26), (0, 0, 0), -1)
    cv2.putText(kare, bilgi, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return kare


def main() -> int:
    ayristirici = argparse.ArgumentParser(description="BEAT canlı duba tespiti (kamera -> hızlandırıcı -> tarayıcı)")
    ayristirici.add_argument("--kaynak", default="0", help="kamera numarası (0 = /dev/video0), aygıt yolu, video dosyası ya da GStreamer hattı")
    ayristirici.add_argument("--boyut", type=boyut_oku, default=KAMERA_BOYUTU,
                             help="USB kameradan istenen boyut (varsayılan 1280x720; dosya ve GStreamer'ı etkilemez)")
    ayristirici.add_argument("--model-dizini", type=Path, default=TAKIM_DIZINI / "model")
    ayristirici.add_argument("--siniflar", type=Path, default=TAKIM_DIZINI / "test-seti" / "siniflar.txt")
    ayristirici.add_argument("--saglayici", choices=("tidl", "cpu"), default="tidl")
    ayristirici.add_argument("--adres", default=VARSAYILAN_ADRES, help="yayın adresi (ağa açmak için 0.0.0.0)")
    ayristirici.add_argument("--port", type=int, default=VARSAYILAN_PORT, help="0 = yayın yok")
    ayristirici.add_argument("--yayin-genisligi", type=int, default=YAYIN_GENISLIGI,
                             help="tarayıcı akışının genişliği (0 = özgün boyut; tespiti etkilemez)")
    ayristirici.add_argument("--kayit", type=Path, help="çizilmiş videonun kaydedileceği .mp4 dosyası")
    ayristirici.add_argument("--dongu", action="store_true", help="video dosyası bitince baştan başla")
    ayristirici.add_argument("--kare-sayisi", type=int, default=0, help="bu kadar kareden sonra dur (0 = sınırsız)")
    ayarlar = ayristirici.parse_args()

    try:
        sinif_adlari = [satir.strip() for satir in ayarlar.siniflar.read_text(encoding="utf-8").splitlines() if satir.strip()]
        tespitci = tespitci_olustur(ayarlar.model_dizini, sinif_adlari, ayarlar.saglayici, guven_esigi=GOSTERIM_ESIGI)
        tespitci.nms_iou = GOSTERIM_NMS_IOU
        yakalayici, kamera_mi = kaynak_ac(ayarlar.kaynak, ayarlar.boyut)
    except (OSError, RuntimeError, ValueError) as hata:
        print(f"HATA: {hata}", file=sys.stderr)
        return 2
    okuyucu = KameraOkuyucu(yakalayici) if kamera_mi else None
    if okuyucu:
        okuyucu.start()

    yayin, sunucu = Yayin(jpeg_kodlayici(ayarlar.yayin_genisligi)), None
    if ayarlar.port:
        try:
            sunucu = ThreadingHTTPServer((ayarlar.adres, ayarlar.port), istek_isleyici(yayin))
        except OSError as hata:
            print(f"HATA: {ayarlar.adres}:{ayarlar.port} açılamadı ({hata}); port kullanımda olabilir, --port ile değiştirin.",
                  file=sys.stderr)
            return 1
        sunucu.daemon_threads = True
        threading.Thread(target=sunucu.serve_forever, daemon=True).start()
        print(f"Yayın: http://{ayarlar.adres}:{ayarlar.port}/  (tek kare: /kare.jpg)", flush=True)
        if ayarlar.adres not in ("127.0.0.1", "localhost"):
            print("UYARI: yayın ağa açık; aynı ağdaki herkes kamera görüntüsünü izleyebilir.", flush=True)

    kaydedici, kayit_basi, sira, islenen = None, 0.0, 0, 0
    sureler_ms: list[float] = []
    son_rapor = baslangic = time.perf_counter()
    try:
        while not ayarlar.kare_sayisi or islenen < ayarlar.kare_sayisi:
            if okuyucu:
                try:
                    kare, sira = okuyucu.sonraki(sira)
                except RuntimeError as hata:
                    print(f"HATA: {hata}", file=sys.stderr)
                    break
                kare = kare.copy()
            else:
                basarili, kare = yakalayici.read()
                if not basarili:
                    if ayarlar.dongu and islenen:
                        yakalayici.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        continue
                    break
            t0 = time.perf_counter()
            tespitler = tespitci.tespit_et(kare)
            sureler_ms.append((time.perf_counter() - t0) * 1000.0)
            islenen += 1
            gecen = time.perf_counter() - baslangic
            gorunen = int((tespitler[:, 1] >= GOSTERIM_ESIGI).sum())
            bilgi = (f"{'TIDL' if ayarlar.saglayici == 'tidl' else 'CPU'} | cikarim {sureler_ms[-1]:.1f} ms | "
                     f"{islenen / gecen:.1f} FPS | {gorunen} tespit")
            cizili = ciz(kare, tespitler, sinif_adlari, bilgi)
            if ayarlar.kayit is not None:
                if kaydedici is None:
                    kaydedici = Kaydedici(ayarlar.kayit, KAMERA_KAYIT_FPS if okuyucu
                                          else yakalayici.get(cv2.CAP_PROP_FPS) or KAMERA_KAYIT_FPS)
                    kaydedici.start()
                    kayit_basi = t0
                kaydedici.ekle(cizili, t0 - kayit_basi if okuyucu else None)
            if sunucu:
                yayin.guncelle(cizili)
            if time.perf_counter() - son_rapor >= RAPOR_ARALIGI_SN:
                son = sureler_ms[-100:]
                print(f"{islenen} kare | {islenen / gecen:.1f} FPS | çıkarım ort {np.mean(son):.1f} ms, "
                      f"p95 {np.percentile(son, 95):.1f} ms | son karede {gorunen} tespit", flush=True)
                son_rapor = time.perf_counter()
    except KeyboardInterrupt:
        print("\nDurduruldu.")
    finally:
        if okuyucu:
            okuyucu.calisiyor = False
            okuyucu.join(timeout=2.0)  # okuma sürerken kamerayı kapatmak sürücüyü çökertebilir
        yayin.kapaniyor = True
        with yayin.kosul:
            yayin.kosul.notify_all()
        if sunucu:
            sunucu.shutdown()
        if kaydedici is not None:
            kaydedici.bitir()  # kuyruktaki kareler yazılıp dosya kapanır
        yakalayici.release()
    if sureler_ms:
        print(f"Toplam {islenen} kare, çıkarım ort {np.mean(sureler_ms):.1f} ms, p95 {np.percentile(sureler_ms, 95):.1f} ms"
              + (f"; kayıt: {ayarlar.kayit}" if ayarlar.kayit else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
