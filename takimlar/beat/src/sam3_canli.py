#!/usr/bin/env python3
# dosya: sam3_canli.py — v7 (--kaynak her tür video dosyasını açar): T3 Gemstone O1'de canlı kameradan insan + araç tespiti (SAM3 + takipçi)
#
#   sudo su; source /opt/t3-edgeai-env
#   python3 sam3_canli.py --adres 192.168.7.2                     USB kamera; bilgisayardan http://192.168.7.2:8080
#   python3 sam3_canli.py --ekran                                görüntü karta bağlı HDMI monitörde (masaüstü gerekmez)
#   python3 sam3_canli.py --kaynak video.mp4                      kamera yerine video dosyası
#
# NASIL ÇALIŞIR: SAM3 bu kartta saniyede 5 kare işleyemez. Arka planda sürekli en yeni kareyi işler (nesneyi BULAN odur); aradaki her
# karede kutuları optik akışlı takipçi taşır. Ekranda iki hız ayrı yazar: "goruntu" kutuların güncellenme hızı, "SAM3" yeni nesne
# aramanın sıklığı ve sonucun yaşı. Görüntüye yeni giren nesne, sonraki SAM3 sonucuna kadar işaretlenmez.
import argparse
import ctypes
import glob
import json
import os
import queue
import signal
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np

import ekran
import takip
from model_yukle import MODEL, load_model

# ==== AYARLAR (buradan değiştir) ====
TARGET_FPS = 10              # kutuların en çok bu hızda güncellenmesi istenir (kart yetişemezse düşer)
CAMERA_SIZE = (640, 480)     # kameradan istenen boy. 1280x720 de olur, ama yük altında eksik gelen kare daha çoktur
VIDEO_SIDE, VIDEO_SECONDS = 1280, 120      # video dosyası: uzun kenarı bundan büyük kareler küçültülür; en çok bu kadar saniyesi oynatılır (bellek)
SCREEN_SIZE = (1280, 720)    # --ekran ile istenen boy: monitörde 640x480 bulanık kalıyor. Kamera vermiyorsa CAMERA_SIZE kullanılır
JPEG_QUALITY = 75
PATIENCE = 0.25              # saniye: eksik gelen kare atlanır; son sağlam kare bundan eskiyse görüntü donmasın diye o da kullanılır
SILENCE, RECONNECT = 3.0, 60.0     # saniye: kamera bu kadar susarsa yeniden açılır; bu kadar sürede geri gelmezse program durur
COLORS = [(60, 220, 60), (0, 140, 255)]     # insan yeşil, araç turuncu (BGR)
HERE = os.path.dirname(os.path.abspath(__file__))


class UsbCamera:
    """Çekirdek sürücüsü olmadan USB kamera (usb_kamera.so). Kareler JPEG olarak gelir. Görüntü kesilirse kamera kendiliğinden yeniden açılır."""

    def __init__(self, size):
        self.lib, self.size, self.stopping, self.busy = ctypes.CDLL(os.path.join(HERE, "usb_kamera.so")), size, False, threading.Lock()
        self.lib.kamera_kare.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_long, ctypes.c_double, ctypes.POINTER(ctypes.c_long), ctypes.POINTER(ctypes.c_double)]
        self.buffer, self.number, self.moment = np.empty(4 << 20, np.uint8), ctypes.c_long(0), ctypes.c_double(0)
        status = self.lib.kamera_ac(*size)
        if status == -2 and size != CAMERA_SIZE:              # kamerada bu boy yok
            self.size = size = CAMERA_SIZE
            status = self.lib.kamera_ac(*size)
        for _ in range(3):
            if status not in (-4, -5):
                break
            self.lib.kamera_sifirla()                         # ayarı kabul etmeyen kamera USB sıfırlamasıyla toparlanabilir
            time.sleep(0.5)
            status = self.lib.kamera_ac(*size)
        if status:
            raise SystemExit({-1: "USB kamera bulunamadı: kablosunu kontrol edin (lsusb).", -2: f"Kamera {size[0]}x{size[1]} MJPEG vermiyor: --boy ile başka boy deneyin.",
                              -3: "Kameraya erişilemedi: 'sudo su' ile root olun; başka program kullanıyor olabilir."}.get(status, f"Kamera başlatılamadı (kod {status}): söküp takın."))

    def read(self):
        """-> (an, jpeg) ya da None: kamera RECONNECT saniyede geri gelmedi (ya da program kapanıyor)"""
        heard = opened = time.monotonic()
        attempts = 0
        while not self.stopping:
            with self.busy:
                size = self.lib.kamera_kare(self.buffer.ctypes.data, self.buffer.size, self.number.value, 0.5, ctypes.byref(self.number), ctypes.byref(self.moment))
                if size > 0:
                    if attempts:
                        print(f"kamera geri geldi ({time.monotonic() - heard:.1f} sn)", flush=True)
                    return self.moment.value, self.buffer[:size].copy()
            if size == 0 and time.monotonic() - opened < SILENCE:          # açılan kamera ilk karesini ~1,5 sn'de veriyor
                continue
            if time.monotonic() - heard > RECONNECT:
                return None
            with self.busy:
                if self.stopping:
                    return None
                print(f"kamera sustu (kod {self.lib.kamera_hata()}), yeniden açılıyor", flush=True)
                self.lib.kamera_kapat()
                if attempts:                                  # düz açmak yetmediyse USB'den söküp takmış gibi sıfırlanır
                    self.lib.kamera_sifirla()
                    time.sleep(0.5)
                self.lib.kamera_ac(*self.size)                # kablosu çıkıksa açılmaz: sonraki turda yeniden denenir
            attempts, opened = attempts + 1, time.monotonic()
        return None

    def close(self):
        self.stopping = True
        with self.busy:
            self.lib.kamera_kapat()


class VideoDevice:
    """/dev/videoN (uvcvideo modülü yüklüyse)"""

    def __init__(self, number, size):
        self.capture = cv2.VideoCapture(number, cv2.CAP_V4L2)
        self.capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, size[0]), self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, size[1])
        if not self.capture.isOpened():
            raise SystemExit(f"/dev/video{number} açılamadı.")

    def read(self):
        good, frame = self.capture.read()
        return (time.monotonic(), frame) if good else None

    def close(self):
        self.capture.release()


class VideoFile:
    """Video dosyasını (mp4, mov, avi ...) kamera yerine gerçek hızında oynatır. Kareler açılışta bir kez çözülüp kameradaki gibi JPEG olarak
    hazırlanır: oynarken çözmek takibin işlemcisini alıyordu (9 yerine 4 FPS ve ağır çekim)."""

    def __init__(self, path):
        if not os.path.isfile(path):
            raise SystemExit(f"Video bulunamadı: {path}")
        video = cv2.VideoCapture(path)
        rate, total = video.get(cv2.CAP_PROP_FPS), video.get(cv2.CAP_PROP_FRAME_COUNT)
        rate = rate if 1 <= rate <= 240 else 25.0
        step, limit = max(1, round(rate / TARGET_FPS)), int(VIDEO_SECONDS * rate)
        self.frames, self.fps, self.began, self.count, number, shown = [], rate / step, None, 0, 0, time.monotonic()
        try:
            while number < limit and video.grab():
                if number % step == 0:
                    good, frame = video.retrieve()
                    if good:
                        scale = VIDEO_SIDE / max(frame.shape[:2])
                        frame = frame if scale >= 1 else cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
                        self.frames.append(cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].ravel())
                number += 1
                if time.monotonic() - shown > 1.0:
                    shown = time.monotonic()
                    print(f"\rvideo hazırlanıyor: %{min(99, int(100 * number / max(1, min(total, limit))))} ", end="", flush=True)
        except KeyboardInterrupt:
            raise SystemExit("\nDurduruldu.")
        video.release()
        if not self.frames:
            raise SystemExit(f"Video açılamadı: {path}. mp4 (H.264) olarak kaydedip deneyin.")
        cut = f", videonun yalnız ilk {VIDEO_SECONDS} saniyesi" if number >= limit and total > limit else ""
        print(f"\rvideo hazır: {number / rate:.0f} saniye{cut}      ", flush=True)

    def read(self):
        self.began = self.began or time.monotonic()
        if self.count >= len(self.frames):
            return None
        moment = self.began + self.count / self.fps
        time.sleep(max(0.0, moment - time.monotonic()))
        self.count += 1
        return moment, self.frames[self.count - 1]

    def close(self):
        pass


def open_source(name, size):
    if name != "usb" and not name.isdigit():
        return VideoFile(name)
    if name.isdigit():
        return VideoDevice(int(name), size)
    for path in sorted(glob.glob("/sys/class/video4linux/video*")):           # uvcvideo yüklüyse çekirdek sürücüsü tercih edilir
        if "uvcvideo" in os.path.realpath(os.path.join(path, "device/driver")):
            return VideoDevice(int(path.rsplit("video", 1)[1]), size)
    return UsbCamera(size)


def jpeg_size(data):
    """JPEG başlığından (SOF) (genişlik, yükseklik); hazır kare ise kendi boyu"""
    if data.ndim != 1:
        return data.shape[1], data.shape[0]
    place = 2
    while place + 9 < len(data):
        kind, size = data[place + 1], int(data[place + 2]) << 8 | int(data[place + 3])
        if 0xC0 <= kind <= 0xC3:
            return int(data[place + 7]) << 8 | int(data[place + 8]), int(data[place + 5]) << 8 | int(data[place + 6])
        place += 2 + size
    raise RuntimeError("kameradan gelen kare JPEG değil")


class Decoder:
    """JPEG ya da hazır kare -> (BGR, sağlam mı). C7x yük altındayken USB'den gelen karelerin ~%5'i eksik veriyle geliyor; bunu libjpeg bildirir."""

    def __init__(self):
        self.lib, self.width, self.height = ctypes.CDLL(os.path.join(HERE, "usb_kamera.so")), ctypes.c_int(), ctypes.c_int()
        self.lib.jpeg_coz.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int)]
        self.buffer = np.empty(1920 * 1080 * 3, np.uint8)

    def __call__(self, data, half):
        """half: yarı boyda çözer (büyük karelerde takip ve görüntü için yeter, dört kat hızlıdır)."""
        if data.ndim != 1:
            return (cv2.resize(data, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA) if half else data), True
        status = self.lib.jpeg_coz(data.ctypes.data, len(data), int(half), self.buffer.ctypes.data, self.buffer.size, ctypes.byref(self.width), ctypes.byref(self.height))
        if status < 0:
            return None, False
        height, width = self.height.value, self.width.value
        return self.buffer[:height * width * 3].reshape(height, width, 3).copy(), status == 0


class Live:
    def __init__(self, args):
        self.source = open_source(args.kaynak, args.boy)             # önce kamera: yoksa modelin yüklenmesi boşuna beklenmez
        try:
            self.model = load_model(args.model, args.yedek)
        except BaseException:
            self.source.close()
            raise
        self.latest, self.alive, self.error = None, True, None          # latest: kameranın son karesi (sıra, an, jpeg)
        self.tracked = None                                             # takipçinin işlediği son kare: SAM3 yalnız bunlardan alır
        self.fresh, self.tracker, self.results = queue.Queue(), takip.Tracker(), queue.Queue()
        self.jpeg, self.jpeg_ready, self.threshold, self.viewers = b"", threading.Condition(), args.esik, 0
        self.screen = None                                              # ekran.Screen: karta bağlı monitör
        self.stats, self.log = {"sam3": [], "age": [], "c7x": 0.0, "catch": 0.0}, []

    def guard(self, work):
        """İş parçacığında hata olursa program sessizce yarım kalmasın: hata saklanır, hepsi durur."""
        def run():
            try:
                work()
            except Exception as error:
                self.error = self.error or f"{work.__name__}: {error}"
            self.alive = False
        return threading.Thread(target=run, daemon=True)

    def camera_loop(self):
        number = 0
        while self.alive:
            item = self.source.read()
            if item is None:
                if self.alive and not isinstance(self.source, VideoFile):
                    raise RuntimeError("kamera koptu ve geri gelmedi: kablosunu kontrol edin")
                return
            self.latest, number = (number, *item), number + 1

    def sam3_loop(self):
        """C7x: biter bitmez en yeni kareyi alır. Kare, takipçinin de gördüğü karelerden olmalı: kutular o karenin noktalarından başlatılır,
        başka kare seçilirse hızlı sahnede 0,1 sn'lik kayma kalıyor. Sonucu bugüne taşıma işi ayrı iş parçacığındadır."""
        last = -1
        while self.alive:
            item = self.tracked
            if item is None or item[0] == last:
                time.sleep(0.002)
                continue
            last, moment, _, frame = item
            self.tracker.mark(moment)                         # öncü noktalar bu kareden başlasın
            found = self.model.detect(frame, self.shape, self.threshold)
            self.stats["c7x"] = self.model.seconds
            self.results.put((moment, found))

    def catch_up_loop(self):
        previous = None
        while self.alive:
            try:
                moment, found = self.results.get(timeout=0.5)
            except queue.Empty:
                continue
            began = time.monotonic()
            self.fresh.put((moment, *self.tracker.catch_up(found, moment)))
            now = time.monotonic()
            self.stats["catch"] = now - began
            if previous:
                self.stats["sam3"] = (self.stats["sam3"] + [now - previous])[-10:]
            self.stats["age"], previous = (self.stats["age"] + [now - moment])[-10:], now

    def run(self, seconds, record):
        names, began, last, times, report = self.model.info["siniflar"], time.monotonic(), -1, [], time.monotonic()
        decode, clean_moment, skipped = Decoder(), 0.0, 0
        workers = [self.guard(self.camera_loop)]
        workers[0].start()
        while self.latest is None and self.alive:
            time.sleep(0.01)
        if self.latest is not None:
            width, height = jpeg_size(self.latest[2])
            self.half = width > 900
            self.shape = (height + 1) // 2 if self.half else height, (width + 1) // 2 if self.half else width
            workers += [self.guard(self.sam3_loop), self.guard(self.catch_up_loop)]
            for worker in workers[1:]:
                worker.start()
        while self.alive and not (seconds and time.monotonic() - began > seconds):
            tick, item = time.monotonic(), self.latest
            if item[0] == last:
                time.sleep(0.003)
                continue
            last, moment, data = item
            sharp = self.screen is not None and self.half      # monitöre tam boy, takipçiye ve SAM3'e yarı boy
            whole, clean = decode(data, self.half and not sharp)
            frame = cv2.resize(whole, self.shape[::-1], interpolation=cv2.INTER_AREA) if sharp and whole is not None else whole
            if frame is None or (not clean and moment - clean_moment < PATIENCE):
                skipped += 1
                continue
            clean_moment = moment if clean else clean_moment
            # C7x'in işlediği kareden bugüne kadarki kareler, sonuç gelip bugüne taşınana kadar saklanır
            self.tracker.update(self.tracker.shrink(frame), moment, moment - 12.0)
            self.tracked = (*item, frame)
            while not self.fresh.empty():
                taken, tracks, since = self.fresh.get()
                self.tracker.merge(tracks, since)
                while len(self.tracker.history) > 2 and self.tracker.history[0][0] < taken:
                    self.tracker.history.popleft()
            boxes = self.tracker.boxes()
            times = [value for value in times if tick - value < 3.0] + [tick]
            rate = (len(times) - 1) / (times[-1] - times[0]) if len(times) > 1 else 0.0
            period, age = (np.mean(self.stats[key]) if self.stats[key] else 0.0 for key in ("sam3", "age"))
            note = f"goruntu {rate:.1f} FPS | SAM3 {period:.1f} sn'de bir, sonuc {age:.1f} sn eski"
            if self.viewers:
                self.publish(draw(frame.copy(), boxes, names, note))      # kopyaya çizilir: aynı kareyi SAM3 de okuyor olabilir
            if self.screen:
                large = self.screen.fit(whole)
                totals = [(f"{name}: {sum(1 for box in boxes if box[1] == label)}", 1.0) for label, name in enumerate(names)]
                self.screen.show(draw(large, boxes, names, "", large.shape[1] / self.shape[1]), [
                    ("BEAT Goz", 1.2), ("SAM3 / T3 Gemstone O1", 0.6), ("", 1.0), *totals, ("", 1.0), (f"Kutular {rate:.1f} FPS", 0.65), (f"SAM3 {period:.1f} sn'de bir", 0.65), (f"Sonuc yasi {age:.1f} sn", 0.65)])
            if record:
                self.log.append({"kare": last, "an": moment, "gecikme": time.monotonic() - moment, "kutular": [[int(box[1]), round(box[2], 4), *[round(float(value) / self.shape[1 - side % 2], 5) for side, value in enumerate(box[3:])]] for box in boxes]})
            if tick - report > 2.0:
                report = tick
                counts = ", ".join(f"{sum(1 for box in boxes if box[1] == label)} {name}" for label, name in enumerate(names))
                print(f"{note} (C7x {self.stats['c7x']:.2f}, yetistirme {self.stats['catch']:.2f}, atlanan kare {skipped}) | {counts}", flush=True)
            time.sleep(max(0.0, 1 / TARGET_FPS - (time.monotonic() - tick)))
        self.alive = False
        for worker in workers[1:]:
            worker.join(15)
        if record:
            with open(record, "w", encoding="utf-8") as file:
                json.dump(self.log, file)
        if self.error:
            raise SystemExit(f"HATA: {self.error}")

    def close(self):
        self.alive = False
        if self.screen:
            self.screen.close()
        self.source.close()
        self.model.close()

    def publish(self, image):
        good, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        with self.jpeg_ready:
            self.jpeg = data.tobytes()
            self.jpeg_ready.notify_all()


def draw(image, boxes, names, note, scale=1.0):
    """scale: image, kutuların ait olduğu kareden bu kadar büyük"""
    pixel, thick = lambda value: int(round(float(value) * scale)), max(1, round(scale))
    for number, label, score, *box in boxes:
        x1, y1, x2, y2 = (pixel(value) for value in box)
        cv2.rectangle(image, (x1, y1), (x2, y2), COLORS[label % len(COLORS)], 2 * thick)
        cv2.putText(image, f"{names[label]} {number}", (x1, max(pixel(12), y1 - pixel(4))), cv2.FONT_HERSHEY_SIMPLEX, 0.45 * scale, COLORS[label % len(COLORS)], thick, cv2.LINE_AA)
    if note:
        cv2.rectangle(image, (0, 0), (image.shape[1], pixel(18)), (0, 0, 0), -1)
        cv2.putText(image, note, (pixel(6), pixel(13)), cv2.FONT_HERSHEY_SIMPLEX, 0.42 * scale, (255, 255, 255), thick, cv2.LINE_AA)
    return image


def serve(live, address, port):
    # Sayfa 2 sn'de bir karta sorar: bağlantı kopup geri gelirse ya da program yeniden başlarsa görüntüyü kendisi yeniden açar
    page = b"<meta charset=utf-8><title>SAM3 canli</title><body style='margin:0;background:#111;text-align:center'><img src=/akis style='max-width:100%;height:100vh;object-fit:contain'>" + b"""
<script>const picture = document.querySelector('img'); let lost = false;
picture.onerror = () => { lost = true; };
setInterval(() => fetch('/durum', {signal: AbortSignal.timeout(1800)}).then(() => { if (lost) { lost = false; picture.src = '/akis?' + Date.now(); } }).catch(() => { lost = true; }), 2000);</script>"""

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            if not self.path.startswith("/akis"):
                self.send_header("Content-Type", "text/html"), self.send_header("Content-Length", str(len(page))), self.end_headers()
                self.wfile.write(page)
                return
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=kare"), self.end_headers()
            live.viewers += 1
            try:
                while live.alive:
                    with live.jpeg_ready:
                        live.jpeg_ready.wait(1.0)
                        data = live.jpeg
                    if not data:
                        continue
                    self.wfile.write(b"--kare\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(data)).encode() + b"\r\n\r\n" + data + b"\r\n")
            except (BrokenPipeError, ConnectionResetError):
                pass                                          # izleyen sayfayı kapattı
            finally:
                live.viewers -= 1

        def log_message(self, *_):
            pass

    server = ThreadingHTTPServer((address, port), Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(f"izlemek için: http://{address}:{port}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Canlı SAM3: insan + araç (T3 Gemstone O1)")
    parser.add_argument("--model", default=MODEL, help="model klasörü (varsayılan: model/canli/336x336)")
    parser.add_argument("--yedek", action="store_true", help="hızlı motor yerine yedek (sıralı) motoru kullan")
    parser.add_argument("--kaynak", default="usb", help="usb, /dev/video numarası ya da video dosyası")
    parser.add_argument("--adres", default="127.0.0.1", help="192.168.7.2: yalnız USB kablosuyla bağlı bilgisayardan izlenir")
    parser.add_argument("--port", type=int, default=8080, help="0: web görüntüsü yok")
    parser.add_argument("--ekran", action="store_true", help="görüntüyü karta bağlı HDMI monitöre çiz")
    parser.add_argument("--boy", type=lambda text: tuple(int(value) for value in text.lower().split("x")), help="kameradan istenen boy (varsayılan 640x480, --ekran ile 1280x720)")
    parser.add_argument("--esik", type=float, help="en düşük skor (varsayılan 0.5)"), parser.add_argument("--sure", type=float, default=0, help="saniye sonra dur (0: Ctrl+C'ye kadar)")
    parser.add_argument("--kayit", help="ekrandaki kutuları JSON olarak buraya yaz (ölçüm için)")
    args = parser.parse_args()
    args.boy = args.boy or (SCREEN_SIZE if args.ekran else CAMERA_SIZE)
    if args.ekran:
        ekran.check()                                         # monitör yoksa model boşuna yüklenmesin
    live = Live(args)
    signal.signal(signal.SIGINT, lambda *_: setattr(live, "alive", False)), signal.signal(signal.SIGTERM, lambda *_: setattr(live, "alive", False))
    try:
        if args.ekran:
            live.screen = ekran.Screen()
        if args.port:
            try:
                serve(live, args.adres, args.port)
            except OSError as error:
                raise SystemExit(f"Web görüntüsü açılamadı ({args.adres}:{args.port}): {error.strerror}. Başka --port deneyin ya da --port 0 ile kapatın.")
        live.run(args.sure, args.kayit)
    finally:                                                  # hangi yoldan çıkılırsa çıkılsın C7x düzgün bırakılır
        live.close()


if __name__ == "__main__":
    sys.exit(main())
