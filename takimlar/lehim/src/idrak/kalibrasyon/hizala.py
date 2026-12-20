#!/usr/bin/env python3
"""Kalibrasyonsuz stereo hizalama: sag kamera icin afin duzeltme (donme + olcek + kayma) hesaplar.

Girdi: ayni anda cekilmis 960x720 NV12 kare ciftleri (sol_XXX.nv12 / sag_XXX.nv12; kalibrasyon/cek.py uretir).
Cikti: hiza.yaml -> motor (merlin_stereo --align) sag goruntuyu SDE'den once bu matrisle CPU'da duzeltir.

Yontem: SIFT eslesmeleri + RANSAC (temel matris). Dikey hizalama: y_sol = a*x_sag + b*y_sag + c (en kucuk kareler,
aykirilar atilir); yatay icin ayni donme/olcek (benzerlik) + uzak noktalarin paralaksi ~hedef px olacak kaydirma.
"""
import argparse, glob, os, sys
import numpy as np, cv2

W, H = 960, 720

def oku(yol):
    b = np.fromfile(yol, np.uint8)
    return b[:W * H].reshape(H, W)

def eslesme(L, R):
    s = cv2.SIFT_create(4000)
    kl, dl = s.detectAndCompute(L, None); kr, dr = s.detectAndCompute(R, None)
    iyi = [a for a, b in cv2.BFMatcher().knnMatch(dl, dr, k=2) if a.distance < 0.7 * b.distance]
    pl = np.float32([kl[a.queryIdx].pt for a in iyi]); pr = np.float32([kr[a.trainIdx].pt for a in iyi])
    _, m = cv2.findFundamentalMat(pl, pr, cv2.FM_RANSAC, 1.5, 0.999)
    m = m.ravel().astype(bool)
    return pl[m], pr[m]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('klasor'); ap.add_argument('--cikti', default=os.path.join(os.path.dirname(__file__), 'hiza.yaml'))
    ap.add_argument('--uzak-px', type=float, default=1.5, help='en uzak noktalarin (pencere disi) hedef paralaksi')
    a = ap.parse_args()
    sol = sorted(glob.glob(os.path.join(a.klasor, 'sol_*.nv12')))[-12::4]
    PL, PR = [], []
    for ys in sol:
        yr = ys.replace('sol_', 'sag_')
        if not os.path.exists(yr): continue
        pl, pr = eslesme(oku(ys), oku(yr)); PL.append(pl); PR.append(pr)
    pl, pr = np.concatenate(PL), np.concatenate(PR)
    print(f'{len(pl)} tutarli eslesme ({len(PL)} kare)')
    # dikey: y_sol = a*x + b*y + c ; iki tur aykiri ayiklama
    sec = np.ones(len(pl), bool)
    for _ in range(3):
        A = np.c_[pr[sec, 0], pr[sec, 1], np.ones(sec.sum())]
        k, *_ = np.linalg.lstsq(A, pl[sec, 1], rcond=None)
        art = pl[:, 1] - np.c_[pr, np.ones(len(pr))] @ k
        sec = np.abs(art) < max(1.0, 2.5 * np.std(art[sec]))
    a_, b_, c_ = k
    # benzerlik: x' = b*x - a*y + tx
    xr = b_ * pr[:, 0] - a_ * pr[:, 1]
    dx = pl[:, 0] - xr                       # = paralaks + tx (tx sonra eklenecek)
    uzak = np.percentile(dx[sec], 3)
    tx = uzak - a.uzak_px                    # uzak noktalar -> uzak_px paralaks
    M = np.array([[b_, -a_, tx], [a_, b_, c_]])
    yeni = np.c_[pr, np.ones(len(pr))] @ M.T
    dy = pl[:, 1] - yeni[:, 1]; d = pl[:, 0] - yeni[:, 0]
    olcek = float(np.hypot(a_, b_)); aci = float(np.degrees(np.arctan2(a_, b_)))
    print(f'sag kamera: donme {aci:.2f} deg, olcek {olcek:.4f}, dikey kayma {c_:.1f} px')
    print(f'duzeltme sonrasi dikey hata: medyan {np.median(np.abs(dy[sec])):.2f} px, p95 {np.percentile(np.abs(dy[sec]), 95):.2f} px')
    print(f'paralaks: p3 {np.percentile(d[sec], 3):.1f}  medyan {np.median(d[sec]):.1f}  p97 {np.percentile(d[sec], 97):.1f} px')
    with open(a.cikti, 'w') as f:
        f.write('# kalibrasyon/hizala.py ciktisi: sag goruntu (960x720) icin afin matris, sag -> hizali (sol) koordinat\n')
        f.write(f'# donme {aci:.3f} deg, olcek {olcek:.5f}, eslesme {int(sec.sum())}, dikey hata medyan {np.median(np.abs(dy[sec])):.2f} px\n')
        f.write('width: 960\nheight: 720\n')
        f.write('affine: [' + ', '.join(f'{v:.6f}' for v in M.ravel()) + ']\n')
    print('yazildi:', a.cikti)

if __name__ == '__main__':
    main()
