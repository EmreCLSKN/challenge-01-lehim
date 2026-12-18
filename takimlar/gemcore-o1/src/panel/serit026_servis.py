#!/usr/bin/env python3
"""Pi'nin OpenCV serit hatti (026_lane_picamera2.py ile ayni adimlar) O1'de ayri surec olarak (2026-12-10).

takim: "ordaki kodlari neden tasimadin, 1 fps olsa bile tasi". Pi'de serit betigi ayri surecti ve sonucu UDP ile
mecanum_buildhat.py'ye yolluyordu; burada surus_o1.py (panel) kamerayi tek basina acar (ISP'yi ikinci surec acamaz),
son kareyi bu surece stdin'den verir, sonucu stdout'tan JSON satiri olarak alir. Ayri surec: hesap (~1 sn/kare)
panelin GIL'ini tutmaz.

Protokol: stdin <- 640*360*3 bayt BGR kare; stdout -> {"sapma", "guven", "viraj", "ankor", "hemzemin",
"hemzemin_satir", "durum", "ms"}. sapma isareti Pi'deki gibi: > 0 = serit solda (panelin tersi).
Algoritma dosyasi serit_opencv_pi.py takimin Pi donemi betiginin kopyasi (yalniz dosya adi ve yorumlardaki adlar degisti).
Esik 145, kor ust 150 = 026_lane_picamera2.py baslangic degerleri.
"""
import base64
import json
import os
import sys
import time
from importlib.machinery import SourceFileLoader

import cv2
import numpy as np

W, H = 640, 360
ESIK = int(os.environ.get("ESIK_026", "145"))
KOR_UST = int(os.environ.get("KOR_026", "150"))


def main():
    burasi = os.path.dirname(os.path.abspath(__file__))
    m = SourceFileLoader("lane026", os.path.join(burasi, "serit_opencv_pi.py")).load_module()
    m.Config.width, m.Config.height = W, H
    cv2.setUseOptimized(True)
    cv2.setNumThreads(2)            # panel de ayni 4 cekirdegi kullaniyor
    durum, hayalet = m.LaneState(), m.GhostVehicleState()
    giris, cikis = sys.stdin.buffer, sys.stdout
    boy = W * H * 3
    buf = bytearray(boy)
    print(json.dumps({"hazir": True}), flush=True)
    while True:
        mv, n = memoryview(buf), 0
        while n < boy:
            k = giris.readinto(mv[n:])
            if not k:
                return
            n += k
        kare = np.frombuffer(buf, np.uint8).reshape(H, W, 3)
        t = time.perf_counter()
        try:
            mask, _ = m.threshold_frame(kare, ESIK)
            road = m.road_mask_frame(kare)
            mask = m.apply_top_blind_zone(mask, KOR_UST)
            road = m.apply_top_blind_zone(road, KOR_UST)
            mask = cv2.bitwise_or(mask, m.road_boundary_lane_mask(road, KOR_UST))
            mask = m.apply_top_blind_zone(mask, KOR_UST)
            fit = m.fit_lane(mask, durum, road, KOR_UST)
            g = hayalet.update(fit, kare.shape)
            hz = m.detect_hemzemin_gecit(mask, road, KOR_UST)
            sonuc = {"sapma": round(float(fit["error"]), 1), "guven": round(float(fit["confidence"]), 3),
                     "viraj": fit.get("curve_label", "DUZ"), "ankor": len(fit.get("center_points", [])),
                     "hemzemin": bool(hz["tespit"]), "hemzemin_satir": hz["satir"] if hz["satir"] is not None else -1,
                     "durum": g["status"]}
            # 2026-12-10 takim: "maskede seritler gozukmuyor" -> Pi ekranindaki 026 cizimleri (026_lane_picamera2.py ile
            # ayni cagrilar): bindirme = warp_and_overlay, maske = lane_fit_view. JPEG + base64; panel G ile secer.
            tc = time.perf_counter()
            taban = m.grayscale_threshold_view(kare, ESIK, KOR_UST)
            gor = {"BINDIR": m.warp_and_overlay(kare.copy(), mask, fit, ghost_result=g, blind_top_y=KOR_UST),
                   "MASKE": m.lane_fit_view(mask, fit, g, taban, KOR_UST)}
            sonuc["gor"] = {k: base64.b64encode(cv2.imencode(".jpg", v, [cv2.IMWRITE_JPEG_QUALITY, 70])[1]).decode()
                            for k, v in gor.items()}
            sonuc["ciz_ms"] = round((time.perf_counter() - tc) * 1000)
        except Exception as exc:   # tek karelik hata sureci oldurmesin
            sonuc = {"hata": repr(exc)[:200], "guven": 0.0, "sapma": 0.0, "viraj": "DUZ"}
        sonuc["ms"] = round((time.perf_counter() - t) * 1000)
        cikis.write(json.dumps(sonuc) + "\n")
        cikis.flush()


if __name__ == "__main__":
    main()
