import sys, os, glob, numpy as np, cv2
sys.path.insert(0, "src")
from cikarim import Segmentor
ts, md, out = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(out, exist_ok=True)
s = Segmentor(md, saglayici="cpu")
pal = np.array([[0,0,0],[255,180,60],[60,200,255]], np.uint8)
sat = []
for f in sorted(glob.glob(ts + "/goruntuler/*.jpg")):
    ad = os.path.basename(f)[:-4]
    im = cv2.imread(f); gt = cv2.imread(f"{ts}/maskeler/{ad}.png", 0)
    p = s.maske(im)
    v = gt != 255
    ious = [((p == c) & (gt == c) & v).sum() / max(1, (((p == c) | (gt == c)) & v).sum()) for c in range(3)]
    sat.append((np.mean(ious), ad, ious))
    a = cv2.addWeighted(im, .5, pal[np.clip(gt,0,2)], .5, 0); b = cv2.addWeighted(im, .5, pal[p], .5, 0)
    a[gt == 255] = (255, 0, 255)
    g = np.hstack([a, b]); r = 900 / max(g.shape[:2]); cv2.imwrite(f"{out}/{ad}.jpg", cv2.resize(g, None, fx=r, fy=r))
for m, ad, i in sorted(sat): print(f"{ad} {m:.3f} " + " ".join(f"{x:.2f}" for x in i))
