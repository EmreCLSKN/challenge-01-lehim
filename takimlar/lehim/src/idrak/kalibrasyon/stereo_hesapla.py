#!/usr/bin/env python3
"""Eszamanli sol/sag satranc tahtasi ciftlerinden stereo kalibrasyon + VPAC_LDC tablolari uretir.

Kullanim:
  python3 stereo_hesapla.py --dir /home/gemstone/merlin/stereo/kalibrasyon/cekilen --square-mm 25.0
"""
import argparse
import glob
import math
import os
import sys

import cv2
import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from ldc_lut import write_ldc_lut_from_maps


def compute_mono_intrinsics(obj_pts, img_pts, size, names, label):
    rms, K, D, rvecs, tvecs = cv2.calibrateCamera(obj_pts, img_pts, size, None, None)
    errs = []
    for i in range(len(obj_pts)):
        proj, _ = cv2.projectPoints(obj_pts[i], rvecs[i], tvecs[i], K, D)
        err = cv2.norm(img_pts[i], proj, cv2.NORM_L2) / math.sqrt(len(obj_pts[i]))
        errs.append(err)
    med = float(np.median(errs))
    keep = [i for i, e in enumerate(errs) if e < max(1.2, 3.0 * med)]
    print(f"  {label}: ilk RMS={rms:.3f} px, gecerli={len(keep)}/{len(errs)}")
    return K, D, keep


def main():
    ap = argparse.ArgumentParser(description="Stereo kalibrasyon + LDC rectification LUT uretici")
    ap.add_argument("--dir", required=True, help="left_*.png / right_*.png klasoru")
    ap.add_argument("--square-mm", type=float, required=True, help="Satranc tahtasi kare kenari (mm)")
    ap.add_argument("--cols", type=int, default=9)
    ap.add_argument("--rows", type=int, default=6)
    ap.add_argument("--out-dir", default=HERE)
    ap.add_argument("--ds-factor", type=int, default=2)
    ap.add_argument("--pitch-deg", type=float, default=0.0)
    args = ap.parse_args()

    left_files = sorted(glob.glob(os.path.join(args.dir, "left_*.png")))
    if not left_files:
        sys.exit(f"HATA: {args.dir} icinde left_*.png bulunamadi")

    pattern = (args.cols, args.rows)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.001)
    obj = np.zeros((args.cols * args.rows, 3), np.float32)
    obj[:, :2] = np.mgrid[0 : args.cols, 0 : args.rows].T.reshape(-1, 2) * float(args.square_mm)

    obj_pts, pts_l, pts_r, used_pairs = [], [], [], []
    size = None
    cb_flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE

    for lf in left_files:
        rf = lf.replace(os.path.sep + "left_", os.path.sep + "right_")
        if not os.path.exists(rf):
            continue
        gl = cv2.imread(lf, cv2.IMREAD_GRAYSCALE)
        gr = cv2.imread(rf, cv2.IMREAD_GRAYSCALE)
        if gl is None or gr is None or gl.shape != gr.shape:
            continue
        size = (gl.shape[1], gl.shape[0])
        ok_l, cl = cv2.findChessboardCorners(gl, pattern, cb_flags)
        ok_r, cr = cv2.findChessboardCorners(gr, pattern, cb_flags)
        if not (ok_l and ok_r):
            continue
        cl = cv2.cornerSubPix(gl, cl, (11, 11), (-1, -1), criteria)
        cr = cv2.cornerSubPix(gr, cr, (11, 11), (-1, -1), criteria)
        obj_pts.append(obj)
        pts_l.append(cl)
        pts_r.append(cr)
        used_pairs.append((lf, rf))

    if len(obj_pts) < 8:
        sys.exit(f"HATA: Yeterli gecerli cift yok ({len(obj_pts)} < 8)")

    w, h = size
    print(f"Gecerli cift: {len(obj_pts)}, cozunurluk={w}x{h}, kare={args.square_mm} mm")

    K_L, D_L, keep_l = compute_mono_intrinsics(obj_pts, pts_l, size, used_pairs, "Sol")
    K_R, D_R, keep_r = compute_mono_intrinsics(obj_pts, pts_r, size, used_pairs, "Sag")
    keep = sorted(set(keep_l) & set(keep_r))
    if len(keep) >= 8 and len(keep) < len(obj_pts):
        obj_pts = [obj_pts[i] for i in keep]
        pts_l = [pts_l[i] for i in keep]
        pts_r = [pts_r[i] for i in keep]
        used_pairs = [used_pairs[i] for i in keep]
        _, K_L, D_L, _, _ = cv2.calibrateCamera(obj_pts, pts_l, size, K_L, D_L)
        _, K_R, D_R, _, _ = cv2.calibrateCamera(obj_pts, pts_r, size, K_R, D_R)

    rms, K_L, D_L, K_R, D_R, R, T, E, F = cv2.stereoCalibrate(
        obj_pts,
        pts_l,
        pts_r,
        K_L,
        D_L,
        K_R,
        D_R,
        size,
        criteria=criteria,
        flags=cv2.CALIB_FIX_INTRINSIC,
    )
    if rms > 0.7:
        rms, K_L, D_L, K_R, D_R, R, T, E, F = cv2.stereoCalibrate(
            obj_pts, pts_l, pts_r, K_L, D_L, K_R, D_R, size, criteria=criteria, flags=cv2.CALIB_USE_INTRINSIC_GUESS
        )

    R_L, R_R, P_L, P_R, Q, _, _ = cv2.stereoRectify(
        K_L, D_L, K_R, D_R, size, R, T, flags=cv2.CALIB_ZERO_DISPARITY, alpha=0
    )

    # Rectified epipolar yatay hata olcumu
    epi_errs = []
    for cl, cr in zip(pts_l, pts_r):
        ul = cv2.undistortPoints(cl, K_L, D_L, R=R_L, P=P_L).reshape(-1, 2)
        ur = cv2.undistortPoints(cr, K_R, D_R, R=R_R, P=P_R).reshape(-1, 2)
        epi_errs.append(np.abs(ul[:, 1] - ur[:, 1]))
    mean_epi_err = float(np.mean(np.concatenate(epi_errs)))

    map_lx, map_ly = cv2.initUndistortRectifyMap(K_L, D_L, R_L, P_L, size, cv2.CV_32FC1)
    map_rx, map_ry = cv2.initUndistortRectifyMap(K_R, D_R, R_R, P_R, size, cv2.CV_32FC1)

    os.makedirs(args.out_dir, exist_ok=True)
    ldc_left_path = os.path.join(args.out_dir, "ldc_left.bin")
    ldc_right_path = os.path.join(args.out_dir, "ldc_right.bin")
    info_l = write_ldc_lut_from_maps(ldc_left_path, map_lx, map_ly, ds_factor=args.ds_factor)
    info_r = write_ldc_lut_from_maps(ldc_right_path, map_rx, map_ry, ds_factor=args.ds_factor)

    # T milimetre cinsindendir; metreye cevir
    T_m = (T.ravel() / 1000.0).tolist()
    baseline_m = float(np.linalg.norm(T_m))
    fx = float(P_L[0, 0])
    fy = float(P_L[1, 1])
    cx = float(P_L[0, 2])
    cy = float(P_L[1, 2])
    Q_m = Q.copy()
    Q_m[3, 2] *= 1000.0  # 1/Tx(mm) -> 1/Tx(m)

    fovx = 2.0 * math.degrees(math.atan(w / (2.0 * fx)))
    fovy = 2.0 * math.degrees(math.atan(h / (2.0 * fy)))

    data = {
        "calibrated": True,
        "note": f"Gercek satranc kalibrasyonu ({len(obj_pts)} cift, kare={args.square_mm}mm)",
        "width": int(w),
        "height": int(h),
        "ldc_ds_factor": int(args.ds_factor),
        "ldc_mesh_w": int(info_l["mesh_w"]),
        "ldc_mesh_h": int(info_l["mesh_h"]),
        "ldc_left": "ldc_left.bin",
        "ldc_right": "ldc_right.bin",
        "fx": round(fx, 4),
        "fy": round(fy, 4),
        "cx": round(cx, 4),
        "cy": round(cy, 4),
        "baseline_m": round(baseline_m, 6),
        "camera_pitch_deg": round(args.pitch_deg, 2),
        "fov_deg": {"horizontal": round(fovx, 2), "vertical": round(fovy, 2)},
        "rms_error_px": round(float(rms), 4),
        "epipolar_error_px": round(mean_epi_err, 4),
        "K_L": K_L.tolist(),
        "D_L": D_L.ravel().tolist(),
        "K_R": K_R.tolist(),
        "D_R": D_R.ravel().tolist(),
        "R": R.tolist(),
        "T_m": T_m,
        "R_L": R_L.tolist(),
        "R_R": R_R.tolist(),
        "P_L": P_L.tolist(),
        "P_R": P_R.tolist(),
        "Q": Q_m.tolist(),
    }

    yaml_path = os.path.join(args.out_dir, "stereo.yaml")
    with open(yaml_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False, allow_unicode=True)

    # Ornek epipolar gorsel dogrulama
    ex_l = cv2.remap(cv2.imread(used_pairs[0][0]), map_lx, map_ly, cv2.INTER_LINEAR)
    ex_r = cv2.remap(cv2.imread(used_pairs[0][1]), map_rx, map_ry, cv2.INTER_LINEAR)
    vis = np.hstack([ex_l, ex_r])
    for y in range(32, h, 32):
        cv2.line(vis, (0, y), (2 * w, y), (0, 220, 80), 1)
    cv2.imwrite(os.path.join(args.out_dir, "epipolar_kontrol.jpg"), vis, [cv2.IMWRITE_JPEG_QUALITY, 90])

    print(f"Kalibrasyon tamamlandi: {yaml_path}")
    print(f"  RMS={rms:.3f} px | Epipolar dikey hata={mean_epi_err:.3f} px")
    print(f"  Taban mesafesi (baseline) = {baseline_m*100:.2f} cm | fx={fx:.2f} fy={fy:.2f}")
    print(f"  LDC tablolari: L={info_l['bytes']} B, R={info_r['bytes']} B")


if __name__ == "__main__":
    main()
