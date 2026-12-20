import sys, glob, os, numpy as np, cv2
sys.path.insert(0, "src")
from bolmeler import GozAnalizi, GOZ_ADLARI
ts = "test-seti"
t = []
for f in sorted(glob.glob(ts + "/goruntuler/*.jpg")):
    ad = os.path.basename(f)[:-4]
    im = cv2.imread(f); gt = cv2.imread(f"{ts}/maskeler/{ad}.png", 0)
    gt = np.where(gt == 255, 1, gt).astype(np.uint8)
    r = GozAnalizi().analiz(gt)
    if r:
        for c, o in zip(*r):
            cv2.polylines(im, [np.round(c).astype(np.int32)], True, (0, 255, 0), 3)
            p = c.mean(0).astype(int)
            cv2.putText(im, f"{o*100:.0f}", tuple(p), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 4)
    k = 300 / im.shape[0]; t.append(cv2.resize(im, None, fx=k, fy=k))
rows = []
for i in range(0, len(t), 9):
    s = t[i:i+9]; rows.append(np.hstack(s + [np.zeros((300, 2700 - sum(x.shape[1] for x in s), 3), np.uint8)]) if sum(x.shape[1] for x in s) < 2700 else np.hstack(s)[:, :2700])
cv2.imwrite(sys.argv[1], np.vstack(rows))
