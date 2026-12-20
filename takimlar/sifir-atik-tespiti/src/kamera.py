"""IMX219 ile canli cop tespiti. Kurulum: kamera overlay'i + 'sudo /usr/local/bin/gem-camera-setup'.
kamera.py --model M [--kaynak imx219|usb|dosya] [--aygit /dev/video-imx219-cam0] [--subdev /dev/v4l-subdev2] [--kaydet cikti.mp4] [--sure sn]
Her karede tespitleri (sinif, skor, kutu, merkez) bir JSON satiri olarak yazar; robot kol bu ciktiyi okuyabilir."""
import argparse, gc, json, sys, time
from tespit import Tespit
import cv2
def boru(a):      # T3 examples/ai ile ayni ISP hatti (tiovxisp -> tiovxmultiscaler)
    if a.kaynak == 'usb': return f'v4l2src device={a.aygit} ! videoconvert ! video/x-raw,format=BGR ! appsink drop=true max-buffers=1 sync=false'
    return (f'v4l2src device={a.aygit} ! video/x-bayer,width=1920,height=1080,format=rggb ! tiovxisp sink_0::device={a.subdev} sensor-name=SENSOR_SONY_IMX219_RPI '
            'dcc-isp-file=/opt/imaging/imx219/linear/dcc_viss_1920x1080.bin sink_0::dcc-2a-file=/opt/imaging/imx219/linear/dcc_2a_1920x1080.bin format-msb=7 ! '
            'tiovxmultiscaler ! video/x-raw,format=NV12,width=1280,height=720 ! videoconvert ! video/x-raw,format=BGR ! appsink drop=true max-buffers=1 sync=false')
def main():
    p = argparse.ArgumentParser(); p.add_argument('--model', required=True); p.add_argument('--kaynak', default='imx219'); p.add_argument('--aygit', default='/dev/video-imx219-cam0'); p.add_argument('--subdev', default='/dev/v4l-subdev2')
    p.add_argument('--esik', type=float, default=.35); p.add_argument('--kaydet'); p.add_argument('--sure', type=float); p.add_argument('--cihaz', default='c7x'); a = p.parse_args()
    t = Tespit(a.model, a.cihaz); k = cv2.VideoCapture(boru(a), cv2.CAP_GSTREAMER) if a.kaynak in ('imx219', 'usb') else cv2.VideoCapture(a.kaynak)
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
