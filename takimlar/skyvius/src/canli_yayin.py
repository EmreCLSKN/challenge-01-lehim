"""Kamerayı yerel ağda tarayıcıya canlı yayınlar (MJPEG). Kamerayı hedefe çevirmek, odak ve pozlamayı
ayarlamak için. Model çalıştırmaz, root gerekmez (kullanıcı video grubunda olmalı).

  python3 canli_yayin.py                 # http://<kart-ip>:8080
  python3 canli_yayin.py --pozlama 312   # ana.py'nin varsayılan manuel pozlamasıyla bak

Tarayıcı adresleri:
  /            canlı görüntü (üçte bir ızgarası, keskinlik ve parlaklık)
  /?temiz=1    üst bilgi çizilmeden
  /kare.jpg    o anki tam çözünürlüklü kare (referans fotoğrafı için)

Durdurmak: Ctrl+C. Kamera aynı anda tek programa açılır: ana.py'yi çalıştırmadan önce yayını durdurun.
Uyarı: yayın şifresizdir; aynı ağdaki herkes görebilir. Yalnızca güvendiğiniz ağda çalıştırın.
"""
import argparse
import glob
import os
import socket
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

SAYFA = """<!doctype html><html lang="tr"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Kamera</title>
<style>html,body{{margin:0;height:100%;background:#000;overflow:hidden}}
img{{display:block;width:100vw;height:100vh;object-fit:contain}}</style></head>
<body><img src="/akis{sorgu}"></body></html>"""


def kamera_bul():
    for yol in sorted(glob.glob("/dev/video*")):
        try:
            with open(f"/sys/class/video4linux/{os.path.basename(yol)}/name") as f:
                ad = f.read().strip()
        except OSError:
            continue
        if "VPU" in ad or "decoder" in ad.lower() or "encoder" in ad.lower():
            continue
        cik = subprocess.run(["v4l2-ctl", "-d", yol, "--list-formats"], capture_output=True, text=True).stdout
        if "Video Capture" in cik and "[0]" in cik:
            return yol, ad
    raise SystemExit("USB kamera bulunamadı")


class Yayin:
    """Kamerayı ayrı iş parçacığında okur; her yeni kareyi bir kez JPEG'e çevirip bütün izleyicilere verir.
    İzleyici yavaşsa ara kareleri atlar: her zaman en yeni kareyi görür (gecikme birikmez)."""

    def __init__(self, a):
        self.a = a
        yol, ad = kamera_bul()
        pozlama = ["auto_exposure=0"] if a.pozlama is None else ["auto_exposure=1",
                                                                 f"exposure_time_absolute={a.pozlama}"]
        for k in pozlama + ([f"gain={a.kazanc}"] if a.kazanc is not None else []):
            subprocess.run(["v4l2-ctl", "-d", yol, "-c", k], capture_output=True)
        gen, yuk = (int(v) for v in a.cozunurluk.split("x"))
        self.cap = cv2.VideoCapture(yol, cv2.CAP_V4L2)
        if a.bicim == "MJPG":
            self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, gen)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, yuk)
        self.cap.set(cv2.CAP_PROP_FPS, a.fps)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        ok, kare = self.cap.read()
        if not ok:
            raise SystemExit(f"{yol} açılamadı (başka bir program kamerayı kullanıyor olabilir: ana.py?)")
        self.kaynak = f"{ad} {kare.shape[1]}x{kare.shape[0]} {a.bicim}, " + \
            ("otomatik pozlama" if a.pozlama is None else f"pozlama {a.pozlama}")
        self.kosul = threading.Condition()
        self.ham = kare
        self.jpeg = {True: b"", False: b""}  # temiz mi -> jpeg
        self.sira = 0
        self.fps = 0.0
        threading.Thread(target=self._dongu, daemon=True).start()

    def _ust_bilgi(self, kare):
        h, w = kare.shape[:2]
        g = kare.copy()
        for i in (1, 2):  # üçte bir ızgarası
            cv2.line(g, (w * i // 3, 0), (w * i // 3, h), (90, 90, 90), 1)
            cv2.line(g, (0, h * i // 3), (w, h * i // 3), (90, 90, 90), 1)
        # Keskinlik: merkez bölgede Laplace varyansı (odak ayarında büyüdükçe iyi). Parlaklık: ortalama gri.
        gri = cv2.cvtColor(kare[h // 3:2 * h // 3, w // 3:2 * w // 3], cv2.COLOR_BGR2GRAY)
        keskin = cv2.Laplacian(gri, cv2.CV_64F).var()
        parlak = float(cv2.cvtColor(kare, cv2.COLOR_BGR2GRAY).mean())
        doygun = 100.0 * float((kare.max(axis=2) >= 250).mean())
        yazi = (f"{time.strftime('%H:%M:%S')} | {self.fps:4.1f} fps | keskinlik {keskin:6.0f} | "
                f"parlaklik {parlak:3.0f} | patlak %{doygun:4.1f}")
        cv2.rectangle(g, (0, 0), (w, 34), (0, 0, 0), -1)
        cv2.putText(g, yazi, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        return g

    def _kodla(self, kare):
        if self.a.cikis_gen and kare.shape[1] > self.a.cikis_gen:
            kare = cv2.resize(kare, (self.a.cikis_gen, round(kare.shape[0] * self.a.cikis_gen / kare.shape[1])),
                              interpolation=cv2.INTER_AREA)
        return cv2.imencode(".jpg", kare, [cv2.IMWRITE_JPEG_QUALITY, self.a.kalite])[1].tobytes()

    def _dongu(self):
        onceki = time.monotonic()
        while True:
            ok, kare = self.cap.read()
            if not ok:
                time.sleep(0.05)
                continue
            simdi = time.monotonic()
            self.fps = 0.9 * self.fps + 0.1 / max(simdi - onceki, 1e-3)
            onceki = simdi
            temiz, bilgili = self._kodla(kare), self._kodla(self._ust_bilgi(kare))
            with self.kosul:
                self.ham, self.jpeg[True], self.jpeg[False] = kare, temiz, bilgili
                self.sira += 1
                self.kosul.notify_all()

    def bekle(self, son_sira, temiz):
        with self.kosul:
            self.kosul.wait_for(lambda: self.sira != son_sira, timeout=2.0)
            return self.sira, self.jpeg[temiz]


class KareYayini:
    """Başka bir programın (ana.py) çizdiği kareleri yayınlar: gonder(kare) en son kareyi bırakır, ayrı bir
    iş parçacığı onu JPEG'e çevirir. Çağıran hiç beklemez; izleyici yavaşsa ara kareler atlanır."""

    def __init__(self, port, cikis_gen=960, kalite=70):
        self.cikis_gen, self.kalite = cikis_gen, kalite
        self.kosul = threading.Condition()
        self.ham, self.yeni, self.jpeg, self.sira = None, False, b"", 0
        self.kaynak = "ana.py"
        threading.Thread(target=self._kodlayici, daemon=True).start()
        sunucu = ThreadingHTTPServer(("0.0.0.0", port), isleyici_yap(self))
        sunucu.daemon_threads = True
        threading.Thread(target=sunucu.serve_forever, daemon=True).start()
        print(f"Yayın: http://{yerel_ip()}:{port}", flush=True)

    def gonder(self, kare):
        with self.kosul:
            self.ham, self.yeni = kare, True
            self.kosul.notify_all()

    def _kodlayici(self):
        while True:
            with self.kosul:
                self.kosul.wait_for(lambda: self.yeni)
                kare, self.yeni = self.ham, False
            if self.cikis_gen and kare.shape[1] > self.cikis_gen:
                kare = cv2.resize(kare, (self.cikis_gen, round(kare.shape[0] * self.cikis_gen / kare.shape[1])),
                                  interpolation=cv2.INTER_AREA)
            jpeg = cv2.imencode(".jpg", kare, [cv2.IMWRITE_JPEG_QUALITY, self.kalite])[1].tobytes()
            with self.kosul:
                self.jpeg, self.sira = jpeg, self.sira + 1
                self.kosul.notify_all()

    def bekle(self, son_sira, _temiz):
        with self.kosul:
            self.kosul.wait_for(lambda: self.sira != son_sira and self.jpeg, timeout=2.0)
            return self.sira, self.jpeg


def isleyici_yap(yayin):
    class Isleyici(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_GET(self):
            u = urlparse(self.path)
            temiz = parse_qs(u.query).get("temiz", ["0"])[0] == "1"
            if u.path == "/":
                govde = SAYFA.format(sorgu="?temiz=1" if temiz else "").encode()
                self._gonder(200, "text/html; charset=utf-8", govde)
            elif u.path == "/kare.jpg":
                with yayin.kosul:
                    kare = None if yayin.ham is None else yayin.ham.copy()
                if kare is None:
                    self._gonder(503, "text/plain", b"henuz kare yok")
                    return
                self._gonder(200, "image/jpeg", cv2.imencode(".jpg", kare, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes())
            elif u.path == "/akis":
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=kare")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                sira = -1
                try:
                    while True:
                        sira, jpeg = yayin.bekle(sira, temiz)
                        self.wfile.write(b"--kare\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                         + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n")
                except (BrokenPipeError, ConnectionResetError):
                    pass
            else:
                self._gonder(404, "text/plain", b"yok")

        def _gonder(self, kod, tur, govde):
            self.send_response(kod)
            self.send_header("Content-Type", tur)
            self.send_header("Content-Length", str(len(govde)))
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(govde)

    return Isleyici


def yerel_ip():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))  # paket gönderilmez; yalnızca çıkış arayüzünü seçer
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--cozunurluk", default="1280x720")
    p.add_argument("--bicim", default="UYVY", choices=["UYVY", "MJPG", "YUYV"])
    p.add_argument("--fps", type=float, default=30)
    p.add_argument("--pozlama", type=int, default=None,
                   help="manuel pozlama (ana.py varsayılanı 312); verilmezse otomatik pozlama")
    p.add_argument("--kazanc", type=int, default=None, help="kazanç 1..40")
    p.add_argument("--cikis-gen", type=int, default=960, help="yayın genişliği (Wi-Fi için küçük; 0 = tam)")
    p.add_argument("--kalite", type=int, default=70, help="JPEG kalitesi")
    a = p.parse_args()

    yayin = Yayin(a)
    sunucu = ThreadingHTTPServer(("0.0.0.0", a.port), isleyici_yap(yayin))
    sunucu.daemon_threads = True
    print(f"Kamera: {yayin.kaynak}")
    print(f"Yayın: http://{yerel_ip()}:{a.port}   (durdurmak için Ctrl+C)", flush=True)
    try:
        sunucu.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        yayin.cap.release()


if __name__ == "__main__":
    main()
