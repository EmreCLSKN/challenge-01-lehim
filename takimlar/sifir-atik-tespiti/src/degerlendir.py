"""Test setinde (TIDL, yoksa CPU) çıkarım yapar, mAP@0.5 hesaplar, sonuc.json yazar.
Test seti: klasörde görüntüler + aynı adlı YOLO formatı .txt (sinif cx cy w h, normalize);
etiketler aynı klasörde ya da ../labels / labels alt klasöründe olabilir."""
import argparse
import glob
import json
import os
import time
import numpy as np
import cv2

import cikarim

UZANTILAR = (".jpg", ".jpeg", ".png", ".bmp")


def etiket_yolu(img_yolu, kok):
    ad = os.path.splitext(os.path.basename(img_yolu))[0] + ".txt"
    for d in (os.path.dirname(img_yolu), os.path.join(kok, "labels"), os.path.join(kok, "etiketler"),
              os.path.join(os.path.dirname(os.path.dirname(img_yolu)), "etiketler"),
              os.path.join(os.path.dirname(os.path.dirname(img_yolu)), "labels")):
        yol = os.path.join(d, ad)
        if os.path.isfile(yol):
            return yol
    return None


def etiket_oku(yol, w, h):
    kutular = []
    if yol:
        for s in open(yol):
            t = s.split()
            if len(t) < 5:
                continue
            c, cx, cy, bw, bh = int(float(t[0])), *map(float, t[1:5])
            kutular.append([(cx - bw / 2) * w, (cy - bh / 2) * h,
                            (cx + bw / 2) * w, (cy + bh / 2) * h, c])
    return np.array(kutular, np.float32).reshape(-1, 5)


def iou_bire_cok(k, kk):
    x1 = np.maximum(k[0], kk[:, 0]); y1 = np.maximum(k[1], kk[:, 1])
    x2 = np.minimum(k[2], kk[:, 2]); y2 = np.minimum(k[3], kk[:, 3])
    kes = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    a = (k[2] - k[0]) * (k[3] - k[1]); b = (kk[:, 2] - kk[:, 0]) * (kk[:, 3] - kk[:, 1])
    return kes / (a + b - kes + 1e-9)


def map50(tahminler, gts):
    """tahminler: {img: (M,6)}, gts: {img: (K,5)}. Sınıf başı AP (tüm-nokta interpolasyon), ortalaması."""
    siniflar = sorted({int(c) for g in gts.values() for c in g[:, 4]})
    apler = []
    for c in siniflar:
        npos = sum(int((g[:, 4] == c).sum()) for g in gts.values())
        liste = [(float(d[4]), im, d[:4]) for im, dd in tahminler.items() for d in dd if int(d[5]) == c]
        liste.sort(key=lambda x: -x[0])
        kullanildi = {im: np.zeros(int((g[:, 4] == c).sum()), bool) for im, g in gts.items()}
        tp = np.zeros(len(liste)); fp = np.zeros(len(liste))
        for i, (_, im, kb) in enumerate(liste):
            g = gts[im][gts[im][:, 4] == c][:, :4]
            if len(g):
                iou = iou_bire_cok(kb, g)
                j = int(iou.argmax())
                if iou[j] >= 0.5 and not kullanildi[im][j]:
                    kullanildi[im][j] = True; tp[i] = 1; continue
            fp[i] = 1
        if npos == 0:
            continue
        tpc, fpc = np.cumsum(tp), np.cumsum(fp)
        rec = tpc / npos
        prec = tpc / np.maximum(tpc + fpc, 1e-9)
        mrec = np.concatenate([[0], rec, [1]]); mpre = np.concatenate([[1], prec, [0]])
        mpre = np.maximum.accumulate(mpre[::-1])[::-1]
        idx = np.where(mrec[1:] != mrec[:-1])[0]
        apler.append(float(((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]).sum()))
    return float(np.mean(apler)) if apler else 0.0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--test-seti", required=True)
    p.add_argument("--model", required=True, help="model/ klasörü veya .onnx dosyası")
    p.add_argument("--cikti", required=True)
    p.add_argument("--artifacts", default=None, help="varsayılan: <model>/artifacts")
    p.add_argument("--guven", type=float, default=0.001, help="mAP için düşük eşik")
    p.add_argument("--nms", type=float, default=0.45)
    p.add_argument("--isitma", type=int, default=5)
    a = p.parse_args()

    sess = cikarim.oturum_ac(a.model, a.artifacts)
    resimler = sorted(f for f in glob.glob(os.path.join(a.test_seti, "**", "*"), recursive=True)
                      if f.lower().endswith(UZANTILAR))
    if not resimler:
        raise SystemExit("Test setinde görüntü bulunamadı")
    print(f"[BİLGİ] {len(resimler)} görüntü")

    # Isınma (TIDL ilk çağrı yavaş olabilir) — süreye dahil değil
    ilk = cv2.imread(resimler[0])
    for _ in range(a.isitma):
        cikarim.tespit(sess, ilk, a.guven, a.nms)

    tahminler, gts, sureler = {}, {}, []
    for yol in resimler:
        img = cv2.imread(yol)
        if img is None:
            continue
        h, w = img.shape[:2]
        d, ms = cikarim.tespit(sess, img, a.guven, a.nms)
        sureler.append(ms)
        tahminler[yol] = d
        gts[yol] = etiket_oku(etiket_yolu(yol, a.test_seti), w, h)

    m = map50(tahminler, gts)
    gec = float(np.mean(sureler))
    sonuc = {"metrik_adi": "mAP@0.5", "metrik_degeri": round(m, 4),
             "fps": round(1000.0 / gec, 2), "gecikme_ort_ms": round(gec, 2),
             "gecikme_p95_ms": round(float(np.percentile(sureler, 95)), 2), "ornek_sayisi": len(sureler)}
    with open(a.cikti, "w") as f:
        json.dump(sonuc, f, indent=2)
    print(json.dumps(sonuc, indent=2), "| provider:", sess.get_providers())


if __name__ == "__main__":
    main()
