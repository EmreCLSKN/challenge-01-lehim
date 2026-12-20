#!/usr/bin/env python3
"""Fiziksel kalibrasyon oncesi nominal (ornek) stereo ayar ve LDC tablolari uretir.

UYARI: Bu dosya gercek kamera montaji ve satranc tahtasi kalibrasyonu yapilana
kadar sistemin uctan uca test edilebilmesi icindir (`calibrated: false`).
"""
import argparse
import math
import os
import sys
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from ldc_lut import write_identity_lut


def main():
    ap = argparse.ArgumentParser(description="Nominal stereo.yaml ve LDC tablolari olustur")
    ap.add_argument("--out-dir", default=HERE)
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--baseline", type=float, default=0.12, help="Kameralar arasi merkez mesafesi (metre)")
    ap.add_argument("--focal-mm", type=float, default=3.04, help="Lens odak uzakligi (mm; RPi Camera v2 = 3.04, GS 6mm lens = 6.0)")
    ap.add_argument("--pixel-um", type=float, default=1.12, help="Tam cozunurlukte piksel boyu (um; IMX219 = 1.12, IMX296 = 3.45)")
    ap.add_argument("--full-w", type=int, default=3280, help="Sensor tam genislik (IMX219 = 3280, IMX296 = 1456)")
    ap.add_argument("--full-h", type=int, default=2464, help="Sensor tam yukseklik (IMX219 = 2464, IMX296 = 1088)")
    ap.add_argument("--pitch-deg", type=float, default=0.0, help="Kamera asagi egim acisi (derece, negatif=asagi)")
    ap.add_argument("--ds-factor", type=int, default=2)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    # Varsayilan: RPi Camera v2 (IMX219, 1.12 um, 3280x2464; 1640x1232 modu tam gorus acisini 2x2 binning ile verir)
    fx_full = args.focal_mm / (args.pixel_um * 1e-3)
    fx = fx_full * (args.width / float(args.full_w))
    fy = fx_full * (args.height / float(args.full_h))
    cx = args.width / 2.0
    cy = args.height / 2.0

    ldc_left_path = os.path.join(args.out_dir, "ldc_left.bin")
    ldc_right_path = os.path.join(args.out_dir, "ldc_right.bin")
    info_l = write_identity_lut(ldc_left_path, args.width, args.height, args.ds_factor)
    info_r = write_identity_lut(ldc_right_path, args.width, args.height, args.ds_factor)

    fovx = 2.0 * math.degrees(math.atan(args.width / (2.0 * fx)))
    fovy = 2.0 * math.degrees(math.atan(args.height / (2.0 * fy)))

    K = [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]]
    P_L = [[fx, 0.0, cx, 0.0], [0.0, fy, cy, 0.0], [0.0, 0.0, 1.0, 0.0]]
    Tx = -fx * args.baseline
    P_R = [[fx, 0.0, cx, Tx], [0.0, fy, cy, 0.0], [0.0, 0.0, 1.0, 0.0]]
    Q = [
        [1.0, 0.0, 0.0, -cx],
        [0.0, 1.0, 0.0, -cy],
        [0.0, 0.0, 0.0, fx],
        [0.0, 0.0, -1.0 / args.baseline, 0.0],
    ]

    data = {
        "calibrated": False,
        "note": "Nominal kalibrasyon, RPi Camera v2 (IMX219) 3.04 mm (gercek metrik dogruluk icin stereo_topla.py ve stereo_hesapla.py calistirin)",
        "width": args.width,
        "height": args.height,
        "ldc_ds_factor": args.ds_factor,
        "ldc_mesh_w": info_l["mesh_w"],
        "ldc_mesh_h": info_l["mesh_h"],
        "ldc_left": "ldc_left.bin",
        "ldc_right": "ldc_right.bin",
        "fx": round(fx, 4),
        "fy": round(fy, 4),
        "cx": round(cx, 4),
        "cy": round(cy, 4),
        "baseline_m": round(args.baseline, 6),
        "camera_pitch_deg": round(args.pitch_deg, 2),
        "fov_deg": {"horizontal": round(fovx, 2), "vertical": round(fovy, 2)},
        "rms_error_px": None,
        "epipolar_error_px": None,
        "K_L": K,
        "D_L": [0.0, 0.0, 0.0, 0.0, 0.0],
        "K_R": K,
        "D_R": [0.0, 0.0, 0.0, 0.0, 0.0],
        "R": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        "T_m": [-args.baseline, 0.0, 0.0],
        "R_L": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        "R_R": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        "P_L": P_L,
        "P_R": P_R,
        "Q": Q,
    }

    yaml_path = os.path.join(args.out_dir, "stereo.yaml")
    with open(yaml_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False, allow_unicode=True)

    print(f"Yazildi: {yaml_path}")
    print(f"  cozunurluk={args.width}x{args.height} fx={fx:.2f} fy={fy:.2f} B={args.baseline:.3f}m calibrated=False")
    print(f"  LDC tablolar: L={info_l['bytes']} B, R={info_r['bytes']} B")


if __name__ == "__main__":
    main()
