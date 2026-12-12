#!/usr/bin/env python3
"""Canlı taşıt tespiti: kameradan (ya da video dosyasından) kare alır, cikarim.py ile T3 Gemstone O1'in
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
JPEG_KALITESI = 80
RAPOR_ARALIGI_SN = 5.0           # konsola FPS/gecikme yazma aralığı
ASCII_HARFLER = str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosuCGIOSU")
RENKLER = [(0, 140, 255), (0, 220, 255), (80, 200, 80), (255, 120, 0), (200, 80, 200)]  # BGR, sınıf sırasıyla

SAYFA = """<!doctype html><html lang="tr"><head><meta charset="utf-8"><title>BEAT - canlı taşıt tespiti</title>
<style>body{margin:0;background:#111;color:#ddd;font-family:sans-serif;text-align:center}
img{max-width:100vw;max-height:92vh}</style></head>
<body><p>BEAT - T3 Gemstone O1 canlı taşıt tespiti</p><img src="/akis" alt="canlı akış"></body></html>"""


class Yayin:
    """Son çizilmiş karenin JPEG'ini tutar; HTTP istemcileri yeni kare gelince uyandırılır."""

    def __init__(self):
        self.kosul = threading.Condition()
        self.jpeg = b""
        self.sira = 0
        self.kapaniyor = False

    def guncelle(self, jpeg: bytes) -> None:
        with self.kosul:
            self.jpeg, self.sira = jpeg, self.sira + 1
            self.kosul.notify_all()

    def bekle(self, son_sira: int, zaman_asimi: float = 2.0) -> tuple[bytes, int]:
        with self.kosul:
            self.kosul.wait_for(lambda: self.sira != son_sira or self.kapaniyor, timeout=zaman_asimi)
            return self.jpeg, self.sira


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


def kaynak_ac(kaynak: str):
    """'0' gibi sayı -> /dev/videoN; '!' içeren metin -> GStreamer hattı; diğerleri dosya ya da aygıt yolu."""
    if cv2 is None:
        raise RuntimeError("OpenCV (cv2) yok: kamera ve video okumak için gerekli. src/ortam_raporu.py çıktısına bakın.")
    if kaynak.isdigit():
        yakalayici, kamera_mi = cv2.VideoCapture(int(kaynak), cv2.CAP_V4L2), True
    elif "!" in kaynak:
        yakalayici, kamera_mi = cv2.VideoCapture(kaynak, cv2.CAP_GSTREAMER), True
    else:
        yakalayici, kamera_mi = cv2.VideoCapture(kaynak), kaynak.startswith("/dev/")
    if not yakalayici.isOpened():
        ipucu = ("Kamera takılı mı? 'ls /dev/video*' ile aygıtı görün, başka bir program kamerayı kullanıyor olabilir."
                 if kamera_mi else "Dosya yolu doğru mu, dosya bozuk mu?")
        raise RuntimeError(f"kaynak açılamadı: {kaynak}. {ipucu}")
    return yakalayici, kamera_mi


def ciz(kare: np.ndarray, tespitler: np.ndarray, sinif_adlari: list[str], bilgi: str) -> np.ndarray:
    yukseklik, genislik = kare.shape[:2]
    for sinif, guven, x1, y1, x2, y2 in tespitler:
        if guven < GOSTERIM_ESIGI:
            continue
        renk = RENKLER[int(sinif) % len(RENKLER)]
        sol_ust = (int(x1 * genislik), int(y1 * yukseklik))
        cv2.rectangle(kare, sol_ust, (int(x2 * genislik), int(y2 * yukseklik)), renk, 2)
        ad = sinif_adlari[int(sinif)] if int(sinif) < len(sinif_adlari) else str(int(sinif))
        ad = ad.translate(ASCII_HARFLER)  # cv2.putText Türkçe harf çizemez ('Taşıt' -> 'Tasit'; yalnız ekrandaki etiket)
        # Üstteki bilgi çubuğu ~26 px; kutu üste yakınsa etiket çubuğun altında kalmasın diye kutunun içine yazılır.
        etiket_y = sol_ust[1] - 6 if sol_ust[1] > 46 else sol_ust[1] + 20
        cv2.putText(kare, f"{ad} {guven:.2f}", (sol_ust[0] + 3, etiket_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, renk, 2, cv2.LINE_AA)
    cv2.rectangle(kare, (0, 0), (min(genislik, 12 + 9 * len(bilgi)), 26), (0, 0, 0), -1)
    cv2.putText(kare, bilgi, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return kare


def main() -> int:
    ayristirici = argparse.ArgumentParser(description="BEAT canlı taşıt tespiti (kamera -> hızlandırıcı -> tarayıcı)")
    ayristirici.add_argument("--kaynak", default="0", help="kamera numarası (0 = /dev/video0), aygıt yolu, video dosyası ya da GStreamer hattı")
    ayristirici.add_argument("--model-dizini", type=Path, default=TAKIM_DIZINI / "model")
    ayristirici.add_argument("--siniflar", type=Path, default=TAKIM_DIZINI / "test-seti" / "siniflar.txt")
    ayristirici.add_argument("--saglayici", choices=("tidl", "cpu"), default="tidl")
    ayristirici.add_argument("--adres", default=VARSAYILAN_ADRES, help="yayın adresi (ağa açmak için 0.0.0.0)")
    ayristirici.add_argument("--port", type=int, default=VARSAYILAN_PORT, help="0 = yayın yok")
    ayristirici.add_argument("--kayit", type=Path, help="çizilmiş videonun kaydedileceği .mp4 dosyası")
    ayristirici.add_argument("--dongu", action="store_true", help="video dosyası bitince baştan başla")
    ayristirici.add_argument("--kare-sayisi", type=int, default=0, help="bu kadar kareden sonra dur (0 = sınırsız)")
    ayarlar = ayristirici.parse_args()

    try:
        sinif_adlari = [satir.strip() for satir in ayarlar.siniflar.read_text(encoding="utf-8").splitlines() if satir.strip()]
        tespitci = tespitci_olustur(ayarlar.model_dizini, sinif_adlari, ayarlar.saglayici, guven_esigi=GOSTERIM_ESIGI)
        yakalayici, kamera_mi = kaynak_ac(ayarlar.kaynak)
    except (OSError, RuntimeError, ValueError) as hata:
        print(f"HATA: {hata}", file=sys.stderr)
        return 2
    okuyucu = KameraOkuyucu(yakalayici) if kamera_mi else None
    if okuyucu:
        okuyucu.start()

    yayin, sunucu = Yayin(), None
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

    yazici, sira, islenen = None, 0, 0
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
                if yazici is None:
                    ayarlar.kayit.parent.mkdir(parents=True, exist_ok=True)
                    fps = yakalayici.get(cv2.CAP_PROP_FPS) or 15.0
                    yazici = cv2.VideoWriter(str(ayarlar.kayit), cv2.VideoWriter_fourcc(*"mp4v"), fps,
                                             (cizili.shape[1], cizili.shape[0]))
                yazici.write(cizili)
            if sunucu:
                basarili, jpeg = cv2.imencode(".jpg", cizili, [cv2.IMWRITE_JPEG_QUALITY, JPEG_KALITESI])
                if basarili:
                    yayin.guncelle(jpeg.tobytes())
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
        if yazici is not None:
            yazici.release()
        yakalayici.release()
    if sureler_ms:
        print(f"Toplam {islenen} kare, çıkarım ort {np.mean(sureler_ms):.1f} ms, p95 {np.percentile(sureler_ms, 95):.1f} ms"
              + (f"; kayıt: {ayarlar.kayit}" if ayarlar.kayit else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
