# dosya: arac_kareleri_hazirla.py — v1: test-seti/'ne takımın drone videosundan 50 araç karesi ekler
#
# Videodan eşit aralıklı 50 kare alınır ve hepsinden AYNI sabit alan (CROP) kesilir. Alan, yoldaki arabayı içerir; arkadaki iç içe park etmiş
# kamyonları dışarıda bırakır, çünkü onlar güvenilir biçimde tek tek etiketlenemiyor. Kutuyu SAM3'ten bağımsız YOLO11l önerdi; 50 karenin hepsi
# gözle denetlendi. Plaka, okunamayacak kadar iri karelere bölünür (PLATE: kutuya göre yeri, kare numaraları arasında doğrusal geçişle).
#
# Çalıştırma (bilgisayarda): python arac_kareleri_hazirla.py <video.mp4> <yolo11l.pt> <test-seti klasörü>
import sys
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

COUNT, CROP = 50, (1500, 960, 2780, 1680)                   # x1, y1, x2, y2: 4K karede 1280x720 piksel
FIRST_CENTER = (2010, 1205)                                  # izlenen arabanın ilk karedeki yeri
PLATE = np.array([[1, .02, .62, .18, .84], [9, .05, .68, .24, .88], [13, .09, .72, .33, .92], [17, .12, .74, .41, .93], [23, .18, .77, .52, .96],
                  [25, .23, .79, .60, .96], [37, .25, .79, .66, .96], [39, .28, .79, .74, .96], [41, .30, .79, .80, .96], [45, .37, .79, .76, .96], [50, .35, .79, .75, .96]])


def main():
    video, finder, target = cv2.VideoCapture(sys.argv[1]), YOLO(sys.argv[2]), Path(sys.argv[3])
    total = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    picks = set(np.linspace(0, total - 5, COUNT).round().astype(int).tolist())
    index, number, center = 0, 0, np.array(FIRST_CENTER, float)
    while number < COUNT and video.grab():
        if index in picks:
            number, image = number + 1, video.retrieve()[1]
            boxes = finder.predict(image, imgsz=1920, conf=0.2, classes=[2, 5, 7], verbose=False)[0].boxes.xyxy.cpu().numpy()
            box = min(boxes, key=lambda item: np.abs((item[:2] + item[2:]) / 2 - center).sum())
            center, size = (box[:2] + box[2:]) / 2, box[2:] - box[:2]
            place = [np.interp(number, PLATE[:, 0], PLATE[:, column]) for column in range(1, 5)]
            x1, y1, x2, y2 = (int(value) for value in (*(box[:2] + size * place[:2]), *(box[:2] + size * place[2:])))
            image[y1:y2, x1:x2] = cv2.resize(cv2.resize(image[y1:y2, x1:x2], (3, 2), interpolation=cv2.INTER_AREA), (x2 - x1, y2 - y1), interpolation=cv2.INTER_LINEAR)
            left, top, right, bottom = CROP
            a, b, c, d = (box - (left, top, left, top)) / (right - left, bottom - top, right - left, bottom - top)
            cv2.imwrite(str(target / "goruntuler" / f"arac_{number:03d}.jpg"), image[top:bottom, left:right], [cv2.IMWRITE_JPEG_QUALITY, 92])
            (target / "etiketler" / f"arac_{number:03d}.txt").write_text(f"1 {(a + c) / 2:.6f} {(b + d) / 2:.6f} {c - a:.6f} {d - b:.6f}\n", encoding="utf-8", newline="\n")
        index += 1
    print(f"{number} araç karesi")


if __name__ == "__main__":
    main()
