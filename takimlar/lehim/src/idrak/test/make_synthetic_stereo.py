#!/usr/bin/env python3
"""Gercek nesne/insan iceren test karesiyle sentetik stereo NV12 cifti ve yer gercegi uretir."""
import argparse
import json
import os
import sys

import cv2
import numpy as np
import yaml


def bgr_to_nv12(bgr: np.ndarray) -> bytes:
    h, w = bgr.shape[:2]
    yuv_i420 = cv2.cvtColor(bgr, cv2.COLOR_BGR2YUV_I420).reshape(-1)
    y_size = w * h
    u_size = y_size // 4
    y = yuv_i420[:y_size]
    u = yuv_i420[y_size : y_size + u_size]
    v = yuv_i420[y_size + u_size :]
    uv = np.empty(u_size * 2, dtype=np.uint8)
    uv[0::2] = u
    uv[1::2] = v
    return y.tobytes() + uv.tobytes()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="/dev/shm/stereo_e2e")
    ap.add_argument("--calib", default="/home/gemstone/merlin/stereo/kalibrasyon/stereo.yaml")
    ap.add_argument("--image", default="/opt/edgeai-test-data/images/0007.jpg")
    ap.add_argument("--disp-fg", type=int, default=28)
    args = ap.parse_args()

    with open(args.calib, "r", encoding="utf-8") as f:
        cal = yaml.safe_load(f)
    W, H = int(cal["width"]), int(cal["height"])
    fx, B = float(cal["fx"]), float(cal["baseline_m"])

    src = cv2.imread(args.image)
    if src is None:
        sys.exit(f"HATA: Goruntu okunamadi: {args.image}")

    os.makedirs(args.out_dir, exist_ok=True)

    # Arka plan: egimli dokulu arazi (ust=8 px -> alt=18 px disparity rampasi)
    rng = np.random.default_rng(7)
    fine = rng.integers(50, 195, (H, W, 3), dtype=np.uint8)
    coarse = cv2.resize(
        rng.integers(30, 215, (H // 12, W // 12, 3), dtype=np.uint8),
        (W, H),
        interpolation=cv2.INTER_LINEAR,
    )
    bg_l = np.clip(0.35 * fine + 0.65 * coarse, 0, 255).astype(np.uint8)
    for y in range(40, H, 64):
        cv2.line(bg_l, (0, y), (W, y), (70, 130, 90), 2)
    for x in range(40, W, 64):
        cv2.line(bg_l, (x, 0), (x, H), (60, 110, 80), 2)

    yy, xx = np.mgrid[0:H, 0:W]
    disp_bg = 8.0 + 10.0 * (yy.astype(np.float32) / float(H - 1))
    map_x = np.clip(xx.astype(np.float32) + disp_bg, 0, W - 1)
    bg_r = cv2.remap(bg_l, map_x, yy.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    pw, ph = int(W * 0.62), int(H * 0.78)
    patch = cv2.resize(src, (pw, ph), interpolation=cv2.INTER_AREA)
    x0 = (W - pw) // 2 + 24
    y0 = (H - ph) // 2
    d = int(args.disp_fg)

    bg_l[y0 : y0 + ph, x0 : x0 + pw] = patch
    bg_r[y0 : y0 + ph, x0 - d : x0 - d + pw] = patch

    cv2.imwrite(os.path.join(args.out_dir, "left.png"), bg_l)
    cv2.imwrite(os.path.join(args.out_dir, "right.png"), bg_r)
    with open(os.path.join(args.out_dir, "left.nv12"), "wb") as f:
        f.write(bgr_to_nv12(bg_l))
    with open(os.path.join(args.out_dir, "right.nv12"), "wb") as f:
        f.write(bgr_to_nv12(bg_r))

    gt = {
        "source_image": args.image,
        "width": W,
        "height": H,
        "fx": fx,
        "baseline_m": B,
        "disp_fg_px": d,
        "expected_z_m": round(fx * B / d, 4),
        "patch_xywh": [x0, y0, pw, ph],
    }
    with open(os.path.join(args.out_dir, "ground_truth.json"), "w") as f:
        json.dump(gt, f, indent=2)
    print(f"Sentetik stereo uretildi ({args.image}) -> beklenen Z = {gt['expected_z_m']} m (d={d} px)")


if __name__ == "__main__":
    main()
