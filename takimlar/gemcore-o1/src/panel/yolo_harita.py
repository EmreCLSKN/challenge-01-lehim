"""YOLO26n-seg ONNX (end2end) cikisi -> MiniUNet ile ayni 90x160 sinif haritasi (0 arka, 1 yol, 2 cizgi, 5 hemzemin).

Giris: 640x360 BGR -> ust/alt 12 px gri (114) dolgu -> 1x3x384x640 RGB 0-1 (normalize yok, ultralytics letterbox).
output0 [1,300,38]: x1 y1 x2 y2 skor sinif + 32 maske katsayisi (384x640 uzayinda).
output1 [1,32,96,160]: prototipler, adim 4 -> 3 satir dolgu kirpilinca 90x160 = v6c izgarasi.
Boyama sirasi yol < cizgi < hemzemin (sonraki ustune yazar).
"""
import numpy as np

YOLO_SINIF = (1, 2, 5)
DOLGU = 12


def yolo_girisi(bgr):
    x = np.full((384, 640, 3), 114, np.uint8)
    x[DOLGU:DOLGU + 360] = bgr
    return np.ascontiguousarray(x[..., ::-1].transpose(2, 0, 1))[None].astype(np.float32) / 255.0


def yolo_haritasi(cikis0, cikis1, esik=0.1):
    d = cikis0[0]
    d = d[d[:, 4] >= esik]
    harita = np.zeros((90, 160), np.uint8)
    if len(d) == 0:
        return harita
    proto = cikis1[0][:, DOLGU // 4:DOLGU // 4 + 90]  # 32x90x160
    maske = 1 / (1 + np.exp(-(d[:, 6:] @ proto.reshape(32, -1)))).reshape(-1, 90, 160) > 0.5
    yy, xx = np.mgrid[0:90, 0:160]
    for k in (0, 1, 2):
        for i in np.nonzero(d[:, 5].astype(int) == k)[0]:
            x1, y1, x2, y2 = d[i, :4] / 4
            y1, y2 = y1 - DOLGU / 4, y2 - DOLGU / 4
            kutu = (xx >= x1 - 0.5) & (xx < x2 + 0.5) & (yy >= y1 - 0.5) & (yy < y2 + 0.5)
            harita[maske[i] & kutu] = YOLO_SINIF[k]
    return harita
