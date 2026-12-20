"""IMX219 ile canli cop tespiti. Kurulum: kamera overlay'i + 'sudo /usr/local/bin/gem-camera-setup'.
kamera.py --model M [--kaynak imx219|usb|dosya] [--aygit /dev/video-imx219-cam0] [--subdev /dev/v4l-subdev2] [--kaydet cikti.mp4] [--sure sn]
Her karede tespitleri (sinif, skor, kutu, merkez) bir JSON satiri olarak yazar; robot kol bu ciktiyi okuyabilir."""
import argparse, gc, json, os, sys, time
from tespit import Tespit
import cv2
def _var(*yollar):
    import os
    return next((y for y in yollar if y and os.path.exists(y)), yollar[0])


def _capture_bul():
    """/dev/video* arasinda gercek video yakalama dugumunu (CSI/imx219) bulur."""
    import glob, subprocess
    for d in sorted(glob.glob('/dev/video*')):
        try: c = subprocess.run(['v4l2-ctl', '-d', d, '--all'], capture_output=True, text=True, timeout=5).stdout
        except Exception: continue
        if ('Video Capture' in c) and ('imx219' in c.lower() or 'csi' in c.lower() or 'ticsi2rx' in c.lower()): return d
    return None


def _usb_bul():
    import glob, subprocess
    for d in sorted(glob.glob('/dev/video*')):
        try: c = subprocess.run(['v4l2-ctl', '-d', d, '--all'], capture_output=True, text=True, timeout=5).stdout
        except Exception: continue
        if 'uvcvideo' in c and 'Video Capture' in c and 'Metadata' not in c.split('Device Caps')[1][:200]: return d
    return None


def usb_ac(a):
    """USB kamera: OpenCV V4L2 + MJPG. Aday dugumleri sirayla dener, kare okuyabileni secer."""
    import glob, subprocess
    adaylar = [a.aygit] if a.aygit != 'auto' else sorted(glob.glob('/dev/video*'))
    for d in adaylar:
        try: c = subprocess.run(['v4l2-ctl', '-d', d, '--all'], capture_output=True, text=True, timeout=5).stdout
        except Exception: continue
        if a.aygit == 'auto' and 'uvcvideo' not in c: continue
        k = cv2.VideoCapture(d, cv2.CAP_V4L2)
        k.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG')); k.set(cv2.CAP_PROP_FRAME_WIDTH, 1280); k.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        ok, _ = k.read() if k.isOpened() else (False, None)
        if ok:
            print(f'[bilgi] USB kamera: {d} ({int(k.get(3))}x{int(k.get(4))})', file=sys.stderr); return k
        k.release()
    return cv2.VideoCapture()


class Klasor:
    """Goruntu klasorunu video gibi okur (kayitli demo icin; video cozucu gerektirmez). Kareler 1280x720'ye getirilir."""
    def __init__(self, yol):
        import glob
        self.d = sorted(glob.glob(yol + '/*.jpg') + glob.glob(yol + '/*.png')); self.i = 0
    def isOpened(self): return bool(self.d)
    def read(self):
        if self.i >= len(self.d): return False, None
        g = cv2.resize(cv2.imread(self.d[self.i]), (1280, 720)); self.i += 1; return True, g
    def release(self): pass


def boru(a):      # T3 robot-kol ornegiyle denenmis ISP hatti (tiovxisp -> tiovxmultiscaler)
    if a.kaynak == 'usb':
        if a.aygit == 'auto': a.aygit = _usb_bul() or '/dev/video2'
        print(f'[bilgi] USB kamera: {a.aygit}', file=sys.stderr)
        return f'v4l2src device={a.aygit} ! videoconvert ! video/x-raw,format=BGR ! appsink drop=true max-buffers=1 sync=false'
    aygit = a.aygit if a.aygit != 'auto' else ('/dev/video-imx219-cam0' if os.path.exists('/dev/video-imx219-cam0') else (_capture_bul() or '/dev/video0'))
    subdev = a.subdev if a.subdev != 'auto' else _var('/dev/v4l-imx219-subdev0', '/dev/v4l-subdev2')
    print(f'[bilgi] kamera aygiti: {aygit}, alt aygit: {subdev}', file=sys.stderr)
    return (f'v4l2src device={aygit} io-mode=5 ! queue leaky=2 ! video/x-bayer,width=1920,height=1080,format=rggb ! '
            f'tiovxisp sensor-name=SENSOR_SONY_IMX219_RPI dcc-isp-file=/opt/imaging/imx219/linear/dcc_viss.bin format-msb=7 name=isp '
            f'sink_0::dcc-2a-file=/opt/imaging/imx219/linear/dcc_2a.bin sink_0::device={subdev} ! video/x-raw,format=NV12 ! '
            'tiovxmultiscaler ! video/x-raw,width=1280,height=720 ! videoconvert ! video/x-raw,format=BGR ! appsink drop=true max-buffers=1 sync=false')


def main():
    p = argparse.ArgumentParser(); p.add_argument('--model', required=True); p.add_argument('--kaynak', default='imx219'); p.add_argument('--aygit', default='auto'); p.add_argument('--subdev', default='auto')
    p.add_argument('--esik', type=float, default=.35); p.add_argument('--kaydet'); p.add_argument('--sure', type=float); p.add_argument('--cihaz', default='c7x'); a = p.parse_args()
    t = Tespit(a.model, a.cihaz); k = usb_ac(a) if a.kaynak == 'usb' else (cv2.VideoCapture(boru(a), cv2.CAP_GSTREAMER) if a.kaynak == 'imx219' else (Klasor(a.kaynak) if os.path.isdir(a.kaynak) else cv2.VideoCapture(a.kaynak, cv2.CAP_FFMPEG)))
    if not k.isOpened(): sys.exit('Kamera/video acilamadi: ' + a.kaynak)
    y, b, n, fps = None, time.time(), 0, 0.
    try:
        while not a.sure or time.time() - b < a.sure:
            ok, g = k.read()
            if not ok: break
            t0 = time.perf_counter(); d = t(g, a.esik); ms = 1e3 * (time.perf_counter() - t0); n += 1; fps = n / (time.time() - b)
            print(json.dumps({'kare': n, 'ms': round(ms, 1), 'fps': round(fps, 1), 'tespit': [{'sinif': t.siniflar[int(q[5])], 'skor': round(float(q[4]), 2), 'kutu': [int(v) for v in q[:4]], 'merkez': [int((q[0] + q[2]) / 2), int((q[1] + q[3]) / 2)]} for q in d]}, ensure_ascii=False), flush=True)
            if a.kaydet:
                for q in d:
                    x1, y1, x2, y2 = map(int, q[:4]); cv2.rectangle(g, (x1, y1), (x2, y2), (0, 220, 0), 2); cv2.putText(g, f'{t.siniflar[int(q[5])]} {q[4]:.2f}', (x1, max(16, y1 - 6)), 0, .6, (0, 220, 0), 2)
                cv2.putText(g, f'{fps:.1f} FPS  C7x {ms:.0f} ms', (10, 28), 0, .8, (0, 0, 255), 2)
                if y is None: y = cv2.VideoWriter(a.kaydet, cv2.VideoWriter_fourcc(*'mp4v'), 15, g.shape[1::-1])
                y.write(g)
    except KeyboardInterrupt: pass
    finally:
        k.release(); y and y.release(); t.o = None; gc.collect()
if __name__ == '__main__': main()
