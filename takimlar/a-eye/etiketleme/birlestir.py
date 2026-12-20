"""SAM segmentleri + model ön etiketi -> segment bazlı etiket; düzeltmeler duzeltme.json'dan.

duzeltme.json: {"t01": {"12": 1, "5": 2, "tepsi_disi": [...]}, ...}  segment no -> sınıf (0/1/2/255)
Çıktı: etiket/son/<ad>.png ve inceleme için <ad>_seg.jpg (segment numaralı) + <ad>_ov.jpg
"""
import glob, json, os, sys, cv2, numpy as np
kok = os.path.dirname(os.path.abspath(__file__))
foto = os.environ["FOTO"]  # ham (kırpılmamış) tepsi fotoğraflarının klasörü
ont = sys.argv[1] if len(sys.argv) > 1 else "model_v1"
duz = json.load(open(f"{kok}/duzeltme.json", encoding="utf8")) if os.path.exists(f"{kok}/duzeltme.json") else {}
os.makedirs(f"{kok}/son", exist_ok=True)
pal = np.array([[0,0,0],[255,160,0],[0,200,255]], np.uint8)
for npz in sorted(glob.glob(f"{kok}/sam/*.npz")):
    ad = os.path.splitext(os.path.basename(npz))[0]
    im = cv2.imread(f"{foto}/{ad}.jpg"); h, w = im.shape[:2]
    on = cv2.imread(f"{kok}/{ont}/{ad}.png", 0)
    ms = np.load(npz)["masks"]
    alan = ms.reshape(len(ms), -1).sum(1)
    sira = np.argsort(-alan)  # büyükten küçüğe: küçük segmentler üste yazılır
    son = on.copy()
    segno = np.full((h, w), -1, np.int32)
    d = duz.get(ad, {})
    for k, i in enumerate(sira):
        m = ms[i]
        if m.sum() < 30:
            continue
        segno[m] = k
        oy = np.bincount(on[m], minlength=3)[:3]
        son[m] = d.get(str(k), int(np.argmax(oy)))
    for anahtar, deger in d.items():  # çokgen düzeltmeleri: "p1": {"sinif": 2, "nokta": [[x,y],...]}
        if anahtar.startswith("p"):
            cv2.fillPoly(son, [np.array(deger["nokta"], np.int32)], int(deger["sinif"]))
    cv2.imwrite(f"{kok}/son/{ad}.png", son)
    gor = np.where(son[..., None] == 255, np.array([255, 0, 255], np.uint8), pal[np.clip(son, 0, 2)])
    ov = np.where(son[..., None] > 0, (im * 0.55 + gor * 0.45).astype(np.uint8), im)
    for k in np.unique(segno):
        if k < 0:
            continue
        ys, xs = np.nonzero(segno == k)
        if len(xs) < 150:
            continue
        kont, _ = cv2.findContours((segno == k).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(ov, kont, -1, (255, 255, 255), 1)
        cx, cy = int(np.median(xs)), int(np.median(ys))
        cv2.putText(ov, str(k), (cx - 6, cy + 5), 0, 0.45, (0, 0, 0), 3)
        cv2.putText(ov, str(k), (cx - 6, cy + 5), 0, 0.45, (255, 255, 255), 1)
    cv2.imwrite(f"{kok}/son/{ad}_ov.jpg", ov)
