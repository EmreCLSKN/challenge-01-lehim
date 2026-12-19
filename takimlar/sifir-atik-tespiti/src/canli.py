"""IMX219 canlı kamera: tespit + FPS, opsiyonel ArUco (CPU).
Örnekler:
  python3 canli.py --model ../model --kamera /dev/video0
  python3 canli.py --model ../model --gst "<GStreamer boru hattı ... ! appsink>" --headless --aruco"""
import argparse
import time
import numpy as np
import cv2

import cikarim

# Varsayım: IMX219 için TI SDK'da tipik boru hattı; kart/sürücüye göre değişebilir (doğrulanmadı).
GST_VARSAYILAN = ("v4l2src device={dev} io-mode=dmabuf ! video/x-raw,width=640,height=480,format=UYVY "
                  "! videoconvert ! video/x-raw,format=BGR ! appsink drop=true max-buffers=1")


def kamera_ac(a):
    if a.gst:
        cap = cv2.VideoCapture(a.gst, cv2.CAP_GSTREAMER)
    elif a.gst_varsayilan:
        cap = cv2.VideoCapture(GST_VARSAYILAN.format(dev=a.kamera), cv2.CAP_GSTREAMER)
    else:
        cap = cv2.VideoCapture(int(a.kamera) if str(a.kamera).isdigit() else a.kamera)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    if not cap.isOpened():
        raise SystemExit("Kamera açılamadı")
    return cap


def aruco_kur():
    if not hasattr(cv2, "aruco"):
        print("[UYARI] cv2.aruco yok (opencv-contrib gerekebilir), ArUco kapalı.")
        return None
    sozluk = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)  # varsayım: 4x4_50
    if hasattr(cv2.aruco, "ArucoDetector"):
        det = cv2.aruco.ArucoDetector(sozluk, cv2.aruco.DetectorParameters())
        return lambda g: det.detectMarkers(g)[:2]
    prm = cv2.aruco.DetectorParameters_create()
    return lambda g: cv2.aruco.detectMarkers(g, sozluk, parameters=prm)[:2]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--artifacts", default=None)
    p.add_argument("--kamera", default="/dev/video0")
    p.add_argument("--gst", default=None, help="tam GStreamer boru hattı dizesi")
    p.add_argument("--gst-varsayilan", action="store_true", help="--kamera aygıtıyla varsayılan boru hattı")
    p.add_argument("--siniflar", default=None, help="virgülle sınıf adları (opsiyonel)")
    p.add_argument("--guven", type=float, default=0.3)
    p.add_argument("--nms", type=float, default=0.45)
    p.add_argument("--aruco", action="store_true")
    p.add_argument("--headless", action="store_true")
    p.add_argument("--max-kare", type=int, default=0, help="0 = sınırsız")
    a = p.parse_args()

    isimler = a.siniflar.split(",") if a.siniflar else None
    sess = cikarim.oturum_ac(a.model, a.artifacts)
    cap = kamera_ac(a)
    aruco = aruco_kur() if a.aruco else None

    n, fps, t_son = 0, 0.0, time.perf_counter()
    try:
        while a.max_kare == 0 or n < a.max_kare:
            ok, kare = cap.read()
            if not ok:
                print("[UYARI] Kare okunamadı"); break
            d, ms = cikarim.tespit(sess, kare, a.guven, a.nms)
            t = time.perf_counter()
            fps = 0.9 * fps + 0.1 / max(t - t_son, 1e-6) if n else 1.0 / max(t - t_son, 1e-6)
            t_son = t
            n += 1
            ar_ids = []
            if aruco:  # CPU'da çalışır
                gri = cv2.cvtColor(kare, cv2.COLOR_BGR2GRAY)
                koseler, ids = aruco(gri)
                if ids is not None:
                    ar_ids = [int(i) for i in ids.flatten()]
                    cv2.aruco.drawDetectedMarkers(kare, koseler, ids)
            for x1, y1, x2, y2, s, c in d:
                c = int(c)
                ad = isimler[c] if isimler and c < len(isimler) else str(c)
                cv2.rectangle(kare, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
                cv2.putText(kare, f"{ad} {s:.2f}", (int(x1), max(12, int(y1) - 4)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            cv2.putText(kare, f"FPS {fps:.1f}  {ms:.1f} ms", (8, 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            if a.headless:
                print(f"kare={n} fps={fps:.1f} gecikme_ms={ms:.1f} tespit={len(d)} "
                      f"siniflar={[int(x[5]) for x in d]} aruco={ar_ids}", flush=True)
            else:
                cv2.imshow("sifir-atik-tespiti", kare)
                if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                    break
    finally:
        cap.release()
        if not a.headless:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
