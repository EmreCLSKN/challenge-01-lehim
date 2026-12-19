#!/usr/bin/env python3
"""Tahta köşe kalibrasyonu (kamera sabitlendikten sonra bir kez).

Önce boş tahtada otomatik bulmayı dener (7x7 iç köşe). Olmazsa ya da yanlışsa köşelere
sırayla a8, h8, h1, a1 olacak şekilde tıklayın. Tuşlar:
    r  köşe sırasını 90° döndür (a8 yanlış köşedeyse)
    a  otomatik bulmayı yeniden dene
    s  kaydet ve çık        q  kaydetmeden çık
Sonuç: ayarlar/kalibrasyon.json
"""
from __future__ import annotations

import argparse

import cv2
import numpy as np

import kamera
import tahta


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kamera", default="0")
    a = ap.parse_args()
    cap = kamera.kamera_ac(a.kamera)
    tiklanan: list[tuple[int, int]] = []
    koseler = None
    img = kamera.kare_al(cap)
    koseler = kamera.otomatik_koseler(img)

    def fare(olay, x, y, *_):
        nonlocal koseler
        if olay == cv2.EVENT_LBUTTONDOWN:
            tiklanan.append((x, y))
            if len(tiklanan) == 4:
                koseler = np.float32(tiklanan)
                tiklanan.clear()

    cv2.namedWindow("kalibrasyon", cv2.WINDOW_NORMAL)
    cv2.setMouseCallback("kalibrasyon", fare)
    while True:
        img = kamera.kare_al(cap, atla=0)
        goster = kamera.koseleri_ciz(img, koseler) if koseler is not None else img.copy()
        for p in tiklanan:
            cv2.circle(goster, p, 6, (0, 200, 255), -1)
        sag = tahta.duzlestir(img, koseler, kenar=0) if koseler is not None else np.zeros((512, 512, 3), np.uint8)
        if koseler is not None:
            for i in range(9):
                cv2.line(sag, (i * 64, 0), (i * 64, 512), (0, 255, 0), 1)
                cv2.line(sag, (0, i * 64), (512, i * 64), (0, 255, 0), 1)
            kamera.yazi(sag, ["a8"], 4, 24, 0.6)
        ekran = kamera.yan_yana(goster, sag)
        kamera.yazi(ekran, ["Kose sirasi: a8 h8 h1 a1 | r: dondur  a: otomatik  s: kaydet  q: cik"], y=ekran.shape[0] - 14,
                    olcek=0.6)
        cv2.imshow("kalibrasyon", ekran)
        k = cv2.waitKey(30) & 0xFF
        if k == ord("q"):
            break
        if k == ord("r") and koseler is not None:
            koseler = np.roll(koseler, -1, axis=0)
        if k == ord("a"):
            koseler = kamera.otomatik_koseler(img)
            print("otomatik:", "bulundu" if koseler is not None else "bulunamadı (tahtayı boşaltın ya da tıklayın)")
        if k == ord("s") and koseler is not None:
            kamera.kalibrasyon_yaz(koseler)
            print("kaydedildi:", kamera.KALIBRASYON)
            break
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
