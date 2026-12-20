#!/usr/bin/env python3
"""AFLA canlı demo: kameradan ya da önceden kaydedilmiş bir videodan gelen her kareyi T3 Gemstone O1 üzerinde
sınıflandırır ve sonucu, olasılığı, FPS'i ve gecikmeyi karenin üzerine çizer.

Uzaktan erişimli kartlara takım çevre birimi takılamadığı için demo videosunda kamera yerine,
AFLA düzeneğinde (USB kamera + 365 nm UV fener, filtresiz) önceden çekilmiş ve eğitimde
KULLANILMAMIŞ 8 incirin videosu okunur. Bu, karenin üstünde "SIMULE KAMERA" yazısıyla belirtilir
(T3 yetkilisinin uzaktan erişim için verdiği yanıta göre).

demo/test_videosu.mp4'te her karenin üst yarısı incirin üst yüzü, alt yarısı aynı incirin alt yüzüdür.
--ust-alt iki yarıyı ayrı ayrı sınıflandırır; yüzlerden biri şüpheliyse incir şüphelidir.

Örnekler (kart üzerinde, root ve `source /opt/t3-edgeai-env` sonrası):
    python3 src/demo.py --kaynak demo/test_videosu.mp4 --ust-alt --pencere            # uzak masaüstünde pencere
    python3 src/demo.py --kaynak demo/test_videosu.mp4 --ust-alt --http 8080          # tarayıcıda http://localhost:8080
    python3 src/demo.py --kaynak demo/test_videosu.mp4 --ust-alt --kayit cikti.mp4    # işlenmiş videoyu dosyaya yaz
    python3 src/demo.py --kaynak 0 --pencere                            # gerçek USB kamera (/dev/video0)
"""
from __future__ import annotations

import argparse
import sys
import threading
import time
from collections import deque
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from afla_t3.siniflandirici import TIDL, Siniflandirici  # noqa: E402

YESIL, KIRMIZI, BEYAZ, SARI, GRI = (60, 200, 60), (40, 40, 230), (255, 255, 255), (0, 215, 255), (90, 90, 90)
YAZI = cv2.FONT_HERSHEY_SIMPLEX
_MODEL = Path("/proc/device-tree/model")  # yalnızca kartta var
CIHAZ = _MODEL.read_text(errors="ignore").strip("\0 \n") if _MODEL.exists() else "PC (kart degil)"


class SonKare:
    """HTTP akışı için son işlenmiş kareyi tutar."""

    def __init__(self) -> None:
        self.kilit, self.jpeg = threading.Lock(), None

    def koy(self, bgr: np.ndarray) -> None:
        ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if ok:
            with self.kilit:
                self.jpeg = buf.tobytes()

    def al(self):
        with self.kilit:
            return self.jpeg


def http_baslat(port: int, son: SonKare) -> None:
    class Isleyici(BaseHTTPRequestHandler):
        def log_message(self, *a):  # sessiz
            pass

        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=kare")
            self.end_headers()
            try:
                while True:
                    jpeg = son.al()
                    if jpeg:
                        self.wfile.write(b"--kare\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n")
                    time.sleep(0.03)
            except (BrokenPipeError, ConnectionResetError):
                pass

    sunucu = ThreadingHTTPServer(("0.0.0.0", port), Isleyici)
    threading.Thread(target=sunucu.serve_forever, daemon=True).start()
    print(f"Akış: http://localhost:{port}")


def siniflandir(model: Siniflandirici, kare: np.ndarray, ust_alt: bool):
    """(karar, [(kutu, p_supheli), ...]). ust_alt: iki yarı ayrı ayrı; şüphesi yüksek yüz karar verir."""
    if not ust_alt:
        t = model.tahmin(kare)
        return t, [(t.kutu, t.p_supheli)] if t.kutu else []
    y = kare.shape[0] // 2
    yuzler = [(model.tahmin(kare[:y]), 0), (model.tahmin(kare[y:]), y)]
    kutular = [((t.kutu[0], t.kutu[1] + dy, t.kutu[2], t.kutu[3] + dy), t.p_supheli) for t, dy in yuzler if t.kutu]
    karar = max((t for t, _ in yuzler), key=lambda t: (t.kutu is not None, t.p_supheli))
    return replace(karar, on_isleme_ms=sum(t.on_isleme_ms for t, _ in yuzler),
                   cikarim_ms=sum(t.cikarim_ms for t, _ in yuzler)), kutular


def ciz(kare: np.ndarray, t, saglayici: str, fps: float, simule: bool, esik: float,
        kutular: list) -> np.ndarray:
    h, w = kare.shape[:2]
    olcek = max(w / 960, 0.6)
    cikti = kare.copy()
    ust = int(48 * olcek)
    cv2.rectangle(cikti, (0, 0), (w, ust), (20, 20, 20), -1)
    hiz = "TIDL hizlandirici (C7x+MMA)" if saglayici == TIDL else "yalniz CPU"
    cv2.putText(cikti, f"AFLA | {CIHAZ} | {hiz}", (int(10 * olcek), int(32 * olcek)),
                YAZI, 0.8 * olcek, BEYAZ, 2, cv2.LINE_AA)
    sag = f"FPS {fps:5.1f}  model {t.cikarim_ms:5.1f} ms"
    (tw, _), _ = cv2.getTextSize(sag, YAZI, 0.7 * olcek, 2)
    cv2.putText(cikti, sag, (w - tw - int(10 * olcek), int(32 * olcek)), YAZI, 0.7 * olcek, BEYAZ, 2, cv2.LINE_AA)

    if t.kutu is None:
        renk, etiket = GRI, "INCIR YOK"
    else:
        supheli = t.sinif == "supheli"
        renk = KIRMIZI if supheli else YESIL
        etiket = ("SUPHELI" if supheli else "TEMIZ") + f"  p(supheli)={t.p_supheli:.2f}  esik={esik:.2f}"
    for kutu, p in kutular:
        cv2.rectangle(cikti, kutu[:2], kutu[2:], KIRMIZI if p >= esik else YESIL, max(2, int(3 * olcek)))
        cv2.putText(cikti, f"{p:.2f}", (kutu[0], kutu[1] - int(8 * olcek)), YAZI, 0.8 * olcek,
                    KIRMIZI if p >= esik else YESIL, 2, cv2.LINE_AA)
    cv2.rectangle(cikti, (0, ust), (w, h), renk, max(4, int(6 * olcek)))
    alt = int(56 * olcek)
    cv2.rectangle(cikti, (0, h - alt), (w, h), renk, -1)
    cv2.putText(cikti, etiket, (int(12 * olcek), h - int(18 * olcek)), YAZI, 1.0 * olcek, BEYAZ, 2, cv2.LINE_AA)
    if simule:
        not_ = "SIMULE KAMERA: onceden kaydedilmis UV video (egitimde kullanilmadi)"
        cv2.putText(cikti, not_, (int(10 * olcek), ust + int(26 * olcek)), YAZI, 0.55 * olcek, SARI, 2, cv2.LINE_AA)
    return cikti


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kaynak", required=True, help="video dosyası ya da kamera numarası (ör. 0)")
    ap.add_argument("--pencere", action="store_true", help="sonucu pencerede göster (masaüstü)")
    ap.add_argument("--http", type=int, default=0, metavar="PORT", help="MJPEG akışı aç")
    ap.add_argument("--kayit", type=Path, help="işlenmiş kareleri bu videoya yaz")
    ap.add_argument("--ust-alt", action="store_true", help="karenin üst yarısı incirin üstü, alt yarısı altı")
    ap.add_argument("--dongu", action="store_true", help="video bitince baştan al")
    ap.add_argument("--hiz", type=float, default=1.0, help="video oynatma hızı (1 = gerçek zaman)")
    ap.add_argument("--cpu", action="store_true", help="hızlandırıcıyı kullanma")
    ap.add_argument("--artifacts", default="artifacts", help="model/ altındaki TIDL klasörü")
    args = ap.parse_args()

    kamera = args.kaynak.isdigit()
    cap = cv2.VideoCapture(int(args.kaynak) if kamera else args.kaynak)
    if not cap.isOpened():
        print(f"açılamadı: {args.kaynak}", file=sys.stderr)
        return 1
    video_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    model = Siniflandirici(hizlandirici=not args.cpu, artifacts=args.artifacts)
    model.isin()
    print(f"Çalışma yolu: {model.saglayici}")

    son = SonKare()
    if args.http:
        http_baslat(args.http, son)
    yazici = None
    sureler: deque[float] = deque(maxlen=30)
    try:
        while True:
            t_kare = time.perf_counter()
            ok, kare = cap.read()
            if not ok:
                if args.dongu and not kamera:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                break
            t, kutular = siniflandir(model, kare, args.ust_alt)
            sureler.append(t.toplam_ms)
            fps = 1000 / (sum(sureler) / len(sureler))
            cikti = ciz(kare, t, model.saglayici, fps, simule=not kamera, esik=model.esik,
                        kutular=kutular)
            if args.kayit is not None:
                if yazici is None:
                    h, w = cikti.shape[:2]
                    yazici = cv2.VideoWriter(str(args.kayit), cv2.VideoWriter_fourcc(*"mp4v"), video_fps, (w, h))
                yazici.write(cikti)
            if args.http:
                son.koy(cikti)
            if args.pencere:
                cv2.imshow("AFLA - T3 Gemstone O1", cikti)
                if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                    break
            if not kamera:  # videoyu gerçek zamanlı oynat (model kareden hızlıysa bekle)
                bekle = (1.0 / (video_fps * args.hiz)) - (time.perf_counter() - t_kare)
                if bekle > 0:
                    time.sleep(bekle)
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        if yazici is not None:
            yazici.release()
        if args.pencere:
            cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
