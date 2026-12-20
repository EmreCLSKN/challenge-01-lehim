"""Kamera yokken yedek: test-seti görüntülerinden kısa bir video üretir (kamera.py --kaynak ile okunur).
Bu video gerçek ortam değildir; yalnızca boru hattını denemek içindir. Kullanım: python3 src/test_videosu_yap.py test-seti test.mp4"""
import glob
import sys

import cv2

kok, cikti = sys.argv[1], sys.argv[2]
v = None
for f in sorted(glob.glob(kok + '/goruntuler/*.jpg'))[:90]:
    g = cv2.imread(f)
    g = cv2.resize(g, (1280, 720))
    if v is None:
        v = cv2.VideoWriter(cikti, cv2.VideoWriter_fourcc(*'mp4v'), 5, (1280, 720))
    for _ in range(3):
        v.write(g)
v.release()
print('yazildi:', cikti)
