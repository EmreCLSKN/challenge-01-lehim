"""Gerçek tepsi fotoğrafları için renk tabanlı ön etiket (sonra elle düzeltilir)."""
import cv2, glob, os, sys, numpy as np
kaynak, hedef = sys.argv[1], sys.argv[2]
os.makedirs(hedef, exist_ok=True)
pal = np.array([[0,0,0],[255,160,0],[0,200,255]], np.uint8)
for f in sorted(glob.glob(kaynak + '/*.jpg')):
    im = cv2.imread(f); h, w = im.shape[:2]
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(im, cv2.COLOR_BGR2LAB).astype(np.float32)
    S, V = hsv[...,1].astype(np.float32), hsv[...,2].astype(np.float32)
    beyaz = ((S < 40) & (V > 150)).astype(np.uint8)
    beyaz = cv2.morphologyEx(beyaz, cv2.MORPH_OPEN, np.ones((5,5),np.uint8))
    n, cc, st, _ = cv2.connectedComponentsWithStats(beyaz)
    i = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    pts = cv2.findNonZero((cc == i).astype(np.uint8))
    hull = cv2.convexHull(pts)
    tepsi = np.zeros((h, w), np.uint8); cv2.fillPoly(tepsi, [hull], 1)
    # tepsi beyazından sapma: a,b kanalları (renk) + parlaklık düşüşü
    ref_l = np.median(lab[...,0][(cc == i)]); a, b = lab[...,1]-128, lab[...,2]-128
    renk = np.sqrt(a*a + b*b)
    yemek = ((renk > 14) | (lab[...,0] < ref_l - 70)) & (tepsi > 0)
    yemek = cv2.morphologyEx(yemek.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3,3),np.uint8))
    yemek = cv2.morphologyEx(yemek, cv2.MORPH_CLOSE, np.ones((7,7),np.uint8))
    m = tepsi.copy(); m[yemek > 0] = 2
    ad = os.path.splitext(os.path.basename(f))[0]
    cv2.imwrite(f'{hedef}/{ad}.png', m)
    ov = np.where(m[...,None] > 0, (im*0.5 + pal[m]*0.5).astype(np.uint8), im)
    cv2.imwrite(f'{hedef}/{ad}_ov.jpg', ov)
