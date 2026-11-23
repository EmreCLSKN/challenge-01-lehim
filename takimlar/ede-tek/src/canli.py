"""Canlı demo: kameradan gelen her karede anomali haritası, skor ve SAĞLAM/HATALI kararı.

Görüntü tarayıcıdan izlenir (MJPEG): http://<kart-ip>:8080  (aynı ağdaki bilgisayar ya da telefon).

Kaynaklar:
  --kaynak imx219          kartta CSI kamera (IMX219, TI ISP ile)
  --kaynak /dev/video2     kartta USB (UVC) kamera, GStreamer ile
  --kaynak 0               PC'de ya da kartta OpenCV kamera numarası
  --kaynak demo.mp4        video dosyası (döngüde)
  --kaynak klasor/         görüntü klasörü (döngüde; ör. test-seti/goruntuler)

Kartta:   sudo su; source /opt/t3-edgeai-env; python3 src/canli.py --kaynak /dev/video2
PC'de:    python3 src/canli.py --kaynak 0 --cpu      (TIDL olmadan, aynı model)

İnceleme bölgesi (--bolge x,y,g,y) fikstürdeki kartın kare olarak kırpıldığı alandır; verilmezse karenin
ortasındaki en büyük kare kullanılır. Eşik model/esik.json'dan okunur (training/esik_hesapla.py).
Kamera ardışık düzenleri t3gemstone/examples (Apache-2.0) örneğindekilerle aynıdır.
"""
import argparse
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cikarim import AnomaliModeli, haritayi_buyut, on_isle  # noqa: E402

IMX219 = ("v4l2src device=/dev/video-imx219-cam0 ! video/x-bayer,width=1920,height=1080,format=rggb ! "
          "tiovxisp sink_0::device=/dev/v4l-subdev2 sensor-name=SENSOR_SONY_IMX219_RPI "
          "dcc-isp-file=/opt/imaging/imx219/linear/dcc_viss_1920x1080.bin "
          "sink_0::dcc-2a-file=/opt/imaging/imx219/linear/dcc_2a_1920x1080.bin format-msb=7 ! "
          "tiovxmultiscaler ! video/x-raw,format=NV12,width=1280,height=720 ! "
          "videoconvert ! video/x-raw,format=BGR ! appsink drop=true sync=false")
# USB 2.0 web kameralarının çoğu (ör. Logitech C270) 1280x720'de ham YUY2'yi yalnızca düşük kare hızında
# verir; tam hız için MJPEG. Önce MJPEG, olmazsa kare hızı zorlanmadan YUY2 denenir.
USB = ["v4l2src device={} ! image/jpeg,width=1280,height=720 ! jpegdec ! "
       "videoconvert ! video/x-raw,format=BGR ! appsink drop=true sync=false",
       "v4l2src device={} ! video/x-raw,format=YUY2,width=1280,height=720 ! "
       "videoconvert ! video/x-raw,format=BGR ! appsink drop=true sync=false"]
GORUNTU_UZANTI = {'.png', '.jpg', '.jpeg', '.bmp'}


class Kaynak:
    """Kameradan ya da dosyadan en son kareyi ayrı bir iş parçacığında okur (BGR)."""

    def __init__(self, tanim, fps=15):
        self.kare, self.kilit, self.calisiyor = None, threading.Lock(), True
        self.dosyalar, self.aralik = None, 1.0 / fps
        yol = Path(tanim)
        if tanim == 'imx219':
            self.cap = cv2.VideoCapture(IMX219, cv2.CAP_GSTREAMER)
        elif tanim.startswith('/dev/video'):
            for boru in USB:
                self.cap = cv2.VideoCapture(boru.format(tanim), cv2.CAP_GSTREAMER)
                if self.cap.isOpened():
                    break
            else:                         # GStreamer'sız OpenCV (ör. PC)
                self.cap = self._v4l2(cv2.VideoCapture(tanim, cv2.CAP_V4L2))
        elif tanim.isdigit():
            self.cap = self._v4l2(cv2.VideoCapture(int(tanim)))
        elif yol.is_dir():
            self.dosyalar = sorted(p for p in yol.iterdir() if p.suffix.lower() in GORUNTU_UZANTI)
            self.cap = None
        else:
            self.cap = cv2.VideoCapture(str(yol))
        if self.dosyalar is None and not self.cap.isOpened():
            raise RuntimeError(f'kaynak açılamadı: {tanim}')
        if self.dosyalar is not None and not self.dosyalar:
            raise RuntimeError(f'klasörde görüntü yok: {tanim}')
        self.dosya_mi = self.dosyalar is not None or (not tanim.isdigit() and yol.is_file())
        self.is_parcacigi = threading.Thread(target=self._oku, daemon=True)
        self.is_parcacigi.start()

    def durdur(self):
        """Okuma iş parçacığını bekleyip kamerayı bırakır (OpenCV çağrısı sürerken çıkılırsa süreç çöker)."""
        self.calisiyor = False
        self.is_parcacigi.join(timeout=2)
        if self.cap is not None:
            self.cap.release()

    @staticmethod
    def _v4l2(cap):
        """Doğrudan V4L2 ile açılan kamerada MJPEG 1280x720 iste (desteklenmezse kamera varsayılanı kalır)."""
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        return cap

    def _oku(self):
        i = 0
        while self.calisiyor:
            if self.dosyalar is not None:
                kare = cv2.imread(str(self.dosyalar[i % len(self.dosyalar)]))
                i += 1
                ok = kare is not None
            else:
                ok, kare = self.cap.read()
                if not ok and self.dosya_mi:            # video bitti: başa sar
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
            if ok:
                with self.kilit:
                    self.kare = kare
            if self.dosya_mi:
                time.sleep(self.aralik)                  # dosyada gerçek zamanlı akış hızı

    def oku(self):
        with self.kilit:
            return None if self.kare is None else self.kare.copy()


def bolgeyi_kirp(kare, bolge):
    if bolge:
        x, y, g, y_ = bolge
        return kare[y:y + y_, x:x + g]
    h, w = kare.shape[:2]
    k = min(h, w)
    return kare[(h - k) // 2:(h - k) // 2 + k, (w - k) // 2:(w - k) // 2 + k]


def ciz(bolge_bgr, harita, skor, esik, sure_ms, hizlandirici, fps, boyut=512):
    """Bölge görüntüsünün üstüne ısı haritası, hata konturu ve bilgi şeridi."""
    goruntu = cv2.resize(bolge_bgr, (boyut, boyut))
    h = cv2.resize(harita, (boyut, boyut))
    # yalnızca eşiğin yarısını aşan bölgeler renklenir; sağlam alan temiz kalır
    agirlik = np.clip((h - 0.5 * esik) / esik, 0, 1)[..., None] * 0.6
    renk = cv2.applyColorMap(np.clip(h / (2 * esik) * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_JET)
    goruntu = (goruntu * (1 - agirlik) + renk * agirlik).astype(np.uint8)
    hatali = skor > esik
    if hatali:
        maske = (h > esik).astype(np.uint8)
        konturlar, _ = cv2.findContours(maske, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(goruntu, konturlar, -1, (0, 0, 255), 2)
    serit = np.zeros((90, boyut, 3), np.uint8)
    renk_k = (0, 0, 255) if hatali else (0, 200, 0)
    cv2.putText(serit, 'HATALI' if hatali else 'SAGLAM', (12, 52), cv2.FONT_HERSHEY_SIMPLEX, 1.4, renk_k, 3)
    cv2.putText(serit, f'skor {skor:.2f} / esik {esik:.2f}', (250, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (255, 255, 255), 1)
    cv2.putText(serit, f'{"C7x TIDL 8 bit" if hizlandirici else "CPU"}  {sure_ms:.0f} ms  {fps:.1f} FPS',
                (250, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    # skorun eşiğe göre çubuğu
    oran = min(skor / (2 * esik), 1.0)
    cv2.rectangle(serit, (12, 72), (boyut - 12, 82), (60, 60, 60), -1)
    cv2.rectangle(serit, (12, 72), (12 + int((boyut - 24) * oran), 82), renk_k, -1)
    orta = 12 + (boyut - 24) // 2
    cv2.line(serit, (orta, 68), (orta, 86), (255, 255, 255), 1)
    return np.vstack([goruntu, serit])


class Yayin:
    """Son çıktı karesini MJPEG olarak HTTP'den yayınlar."""

    def __init__(self, port):
        self.jpeg, self.kosul = None, threading.Condition()
        yayin = self

        class Isleyici(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                if self.path != '/':
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=kare')
                self.end_headers()
                try:
                    while True:
                        with yayin.kosul:
                            yayin.kosul.wait(timeout=2)
                            jpeg = yayin.jpeg
                        if jpeg is None:
                            continue
                        self.wfile.write(b'--kare\r\nContent-Type: image/jpeg\r\nContent-Length: '
                                         + str(len(jpeg)).encode() + b'\r\n\r\n' + jpeg + b'\r\n')
                except (BrokenPipeError, ConnectionResetError):
                    pass

        self.sunucu = ThreadingHTTPServer(('0.0.0.0', port), Isleyici)
        threading.Thread(target=self.sunucu.serve_forever, daemon=True).start()

    def gonder(self, kare):
        ok, jpeg = cv2.imencode('.jpg', kare, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if ok:
            with self.kosul:
                self.jpeg = jpeg.tobytes()
                self.kosul.notify_all()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--kaynak', default='imx219')
    p.add_argument('--model', type=Path, default=Path(__file__).resolve().parent.parent / 'model')
    p.add_argument('--bit', type=int, default=8)
    p.add_argument('--cpu', action='store_true', help='hızlandırıcıyı kullanma')
    p.add_argument('--esik', type=float, default=None, help='verilmezse model/esik.json')
    p.add_argument('--bolge', default='', help='x,y,genislik,yukseklik (piksel)')
    p.add_argument('--port', type=int, default=8080)
    p.add_argument('--kayit', type=Path, default=None, help='işlenmiş kareleri bu videoya da yaz (.mp4)')
    p.add_argument('--sure', type=float, default=0, help='bu kadar saniye sonra dur (0 = sürekli)')
    a = p.parse_args()

    esik = a.esik if a.esik is not None else json.loads((a.model / 'esik.json').read_text())['esik']
    bolge = tuple(int(v) for v in a.bolge.split(',')) if a.bolge else None
    model = AnomaliModeli(a.model, bit=a.bit, hizlandirici=not a.cpu)
    kaynak = Kaynak(a.kaynak)
    yayin = Yayin(a.port)
    print(f'yayın: http://<bu-cihazın-ip>:{a.port}   eşik {esik:.3f}   hızlandırıcı {model.hizlandirici}',
          flush=True)

    yazici, son, fps, bas = None, time.perf_counter(), 0.0, time.perf_counter()
    try:
        while not a.sure or time.perf_counter() - bas < a.sure:
            kare = kaynak.oku()
            if kare is None:
                time.sleep(0.01)
                continue
            bolge_bgr = bolgeyi_kirp(kare, bolge)
            t0 = time.perf_counter()
            x = on_isle(Image.fromarray(cv2.cvtColor(bolge_bgr, cv2.COLOR_BGR2RGB)))
            harita = haritayi_buyut(model.ham_harita(x))
            sure_ms = (time.perf_counter() - t0) * 1000
            simdi = time.perf_counter()
            fps = 0.9 * fps + 0.1 / max(simdi - son, 1e-6) if fps else 1 / max(simdi - son, 1e-6)
            son = simdi
            cikti = ciz(bolge_bgr, harita, float(harita.max()), esik, sure_ms, model.hizlandirici, fps)
            yayin.gonder(cikti)
            if a.kayit:
                if yazici is None:
                    yazici = cv2.VideoWriter(str(a.kayit), cv2.VideoWriter_fourcc(*'mp4v'), 10,
                                             (cikti.shape[1], cikti.shape[0]))
                yazici.write(cikti)
    except KeyboardInterrupt:
        pass
    finally:
        kaynak.durdur()
        yayin.sunucu.shutdown()
        if yazici is not None:
            yazici.release()


if __name__ == '__main__':
    main()
