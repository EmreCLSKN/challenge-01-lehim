"""Gerçek kare GT'si: tepsi alanı (model ön tahmininin dış zarfı) + renk sapmasıyla yemek + SAM segment düzeltmeleri.

Kural: tepsi içinde rengi temiz plastikten belirgin farklı piksel = yemek (sos filmi, kırıntı dahil);
belirsiz bant (orta sapma) = 255 (yok say). Çatal/kaşık SAM segmentleri elle tepsiye, beyaz yemekler (cacık,
yoğurt, pilav) elle yemeğe çevrilir: duzeltme.json {"ad": {"tepsi": [seg..], "yemek": [seg..], "yok": [seg..],
"disari": [seg..]}}. Segment numaraları birlestir.py ile aynı sıralama (alan büyükten küçüğe).
"""
import glob, json, os, sys, cv2, numpy as np
kok = os.path.dirname(os.path.abspath(__file__))
foto = os.environ["FOTO"]  # ham (kırpılmamış) tepsi fotoğraflarının klasörü
duz = json.load(open(f"{kok}/duzeltme.json", encoding="utf8")) if os.path.exists(f"{kok}/duzeltme.json") else {}
secili = sys.argv[1:]
os.makedirs(f"{kok}/gt", exist_ok=True)
pal = np.array([[0,0,0],[255,160,0],[0,200,255]], np.uint8)
for npz in sorted(glob.glob(f"{kok}/sam/*.npz")):
    ad = os.path.splitext(os.path.basename(npz))[0]
    if secili and ad not in secili:
        continue
    im = cv2.imread(f"{foto}/{ad}.jpg"); h, w = im.shape[:2]
    on = cv2.imread(f"{kok}/model_v1/{ad}.png", 0)
    # 1) tepsi alanı: model tepsi+yemek bölgesinin en büyük parçasının dışbükey zarfı
    t = (on > 0).astype(np.uint8)
    t = cv2.morphologyEx(t, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    n, cc, st, _ = cv2.connectedComponentsWithStats(t)
    tepsi = np.zeros((h, w), np.uint8)
    d = duz.get(ad, {})
    olcek = min(1.0, d.get("taban", 1300) / max((2 * w, h) if h > w else (w, 2 * h)))  # inceleme görüntüsü ölçeği
    if "tepsi_kose" in d:
        cv2.fillPoly(tepsi, [(np.array(d["tepsi_kose"], np.float32) / olcek).astype(np.int32)], 1)
    elif n > 1:
        i = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
        cv2.fillPoly(tepsi, [cv2.convexHull(cv2.findNonZero((cc == i).astype(np.uint8)))], 1)
    # 2) renk sapması: Lab; referans = tepsi içindeki parlak, düşük kromalı piksellerin medyanı
    lab = cv2.cvtColor(cv2.GaussianBlur(im, (3, 3), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    L, A, B = lab[..., 0], lab[..., 1] - 128, lab[..., 2] - 128
    kroma = np.sqrt(A * A + B * B)
    ic = tepsi > 0
    temiz = ic & (kroma < np.percentile(kroma[ic], 40)) & (L > np.percentile(L[ic], 40))
    ra, rb = np.median(A[temiz]), np.median(B[temiz])
    sapma = np.sqrt((A - ra) ** 2 + (B - rb) ** 2)
    # parlaklık: yerel temiz tepsi parlaklığına göre (gölgeli bölmeler için büyük ölçekli referans)
    Lt = np.where(temiz, L, 0).astype(np.float32); wt = temiz.astype(np.float32)
    k = int(max(h, w) * 0.08) | 1
    Lref = cv2.blur(Lt, (k, k)) / np.maximum(cv2.blur(wt, (k, k)), 1e-3)
    karanlik = Lref - L
    puan = np.maximum(sapma / 12.0, karanlik / 80.0)  # >1 kesin yemek, <0.55 kesin tepsi
    gt = np.where(ic, 1, 0).astype(np.uint8)
    gt[ic & (puan >= 1.0)] = 2
    gt[ic & (puan > 0.6) & (puan < 1.0)] = 255
    # gürültü temizliği: çok küçük yemek adacıklarını belirsize
    y = (gt == 2).astype(np.uint8)
    n, cc, st, _ = cv2.connectedComponentsWithStats(y)
    for j in range(1, n):
        if st[j, cv2.CC_STAT_AREA] < 25:
            gt[cc == j] = 255
    # 3) SAM düzeltmeleri
    ms = np.load(npz)["masks"]
    sira = np.argsort(-ms.reshape(len(ms), -1).sum(1))
    for x0, y0, x1, y1 in d.get("yemek_kutu", []):  # kutudaki küçük segmentler yemek
        x0, y0, x1, y1 = (np.array([x0, y0, x1, y1]) / olcek).astype(int)
        for i in range(len(ms)):
            m = ms[i]
            if m.mean() > 0.03:
                continue
            ys, xs = np.nonzero(m)
            if len(xs) and x0 <= xs.mean() <= x1 and y0 <= ys.mean() <= y1:
                gt[m & ic] = 2
    for ad_s, deger in (("disari", 0), ("yemek", 2), ("tepsi", 1), ("yok", 255)):
        for s in d.get(ad_s, []):
            m = ms[sira[s]]
            gt[m & (ic if deger != 0 else True)] = deger
    for p in d.get("cokgen", []):
        cv2.fillPoly(gt, [(np.array(p["nokta"], np.float32) / olcek).astype(np.int32)], int(p["sinif"]))
    cv2.imwrite(f"{kok}/gt/{ad}.png", gt)
    gor = np.where(gt[..., None] == 255, np.array([255, 0, 255], np.uint8), pal[np.clip(gt, 0, 2)])
    ov = np.where(gt[..., None] > 0, (im * 0.5 + gor * 0.5).astype(np.uint8), im)
    # inceleme: sol GT, sağ SAM segment numaraları (alan > %0,15)
    seg = im.copy()
    for k, i in enumerate(sira):
        m = ms[i]
        if m.sum() < 0.0015 * h * w:
            continue
        kont, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(seg, kont, -1, (0, 255, 0), 1)
        ys, xs = np.nonzero(m)
        cx, cy = int(np.median(xs)), int(np.median(ys))
        cv2.putText(seg, str(k), (cx - 8, cy + 6), 0, 0.6, (0, 0, 0), 4)
        cv2.putText(seg, str(k), (cx - 8, cy + 6), 0, 0.6, (0, 255, 255), 2)
    cv2.imwrite(f"{kok}/gt/{ad}_ov.jpg", np.hstack([ov, seg]) if h > w else np.vstack([ov, seg]))
