#!/usr/bin/env python3
"""TI VPAC LDC1 donanim duzeltme tablosu (LUT) uretici ve dogrulayici.

TI tiovxldc ikili tablo bicimi (IMX390 ornegi ve VPAC LDC TRM):
  - ldc-ds-factor = 2 (varsayilan; adim = 4 piksel)
  - mesh_w = (W >> ds) + 1, mesh_h = (H >> ds) + 1
  - stride = ((mesh_w + 15) // 16) * 16  (her satir 16 cift = 64 bayta hizali)
  - her piksel cifti: little-endian int16 (dx veya dy?) -> donanim testiyle sabitlenir
"""
import argparse
import numpy as np


def compute_grid_shape(width: int, height: int, ds_factor: int = 2):
    step = 1 << ds_factor
    if width % step != 0 or height % step != 0:
        raise ValueError(f"Boyutlar {step} kati olmali: {width}x{height}")
    mesh_w = (width >> ds_factor) + 1
    mesh_h = (height >> ds_factor) + 1
    stride = ((mesh_w + 15) // 16) * 16
    return mesh_w, mesh_h, stride, step


def write_ldc_lut_from_maps(
    out_path: str,
    map_x: np.ndarray,
    map_y: np.ndarray,
    ds_factor: int = 2,
    swap_xy: bool = False,
) -> dict:
    """OpenCV initUndistortRectifyMap (H, W) ciktisini TI LDC mesh ikili dosyasina yazar."""
    h, w = map_x.shape[:2]
    mesh_w, mesh_h, stride, step = compute_grid_shape(w, h, ds_factor)

    # Kenar dugumu (W, H) piksel koordinatini gecmeden clamp ile ornekle
    gx = np.minimum(np.arange(mesh_w, dtype=np.int32) * step, w - 1)
    gy = np.minimum(np.arange(mesh_h, dtype=np.int32) * step, h - 1)
    grid_y, grid_x = np.meshgrid(gy, gx, indexing="ij")

    mx = map_x[grid_y, grid_x]
    my = map_y[grid_y, grid_x]

    # S16Q3 ofset: (kaynak - hedef_izgara) * 8.0
    nom_x = (np.arange(mesh_w, dtype=np.float64) * step)[None, :]
    nom_y = (np.arange(mesh_h, dtype=np.float64) * step)[:, None]
    dx_q3 = np.clip(np.rint((mx.astype(np.float64) - nom_x) * 8.0), -32768, 32767).astype("<i2")
    dy_q3 = np.clip(np.rint((my.astype(np.float64) - nom_y) * 8.0), -32768, 32767).astype("<i2")

    buf = np.zeros((mesh_h, stride, 2), dtype="<i2")
    if swap_xy:
        buf[:, :mesh_w, 0] = dx_q3
        buf[:, :mesh_w, 1] = dy_q3
    else:
        buf[:, :mesh_w, 0] = dy_q3
        buf[:, :mesh_w, 1] = dx_q3

    buf.tofile(out_path)
    return {
        "width": w,
        "height": h,
        "ds_factor": ds_factor,
        "mesh_w": mesh_w,
        "mesh_h": mesh_h,
        "stride": stride,
        "bytes": int(buf.nbytes),
        "dx_min": int(dx_q3.min()),
        "dx_max": int(dx_q3.max()),
        "dy_min": int(dy_q3.min()),
        "dy_max": int(dy_q3.max()),
    }


def write_identity_lut(out_path: str, width: int, height: int, ds_factor: int = 2) -> dict:
    mesh_w, mesh_h, stride, _ = compute_grid_shape(width, height, ds_factor)
    buf = np.zeros((mesh_h, stride, 2), dtype="<i2")
    buf.tofile(out_path)
    return {
        "width": width,
        "height": height,
        "ds_factor": ds_factor,
        "mesh_w": mesh_w,
        "mesh_h": mesh_h,
        "stride": stride,
        "bytes": int(buf.nbytes),
    }


def write_constant_shift_lut(
    out_path: str,
    width: int,
    height: int,
    shift_x_px: float,
    shift_y_px: float,
    ds_factor: int = 2,
    swap_xy: bool = False,
) -> dict:
    y, x = np.mgrid[0:height, 0:width].astype(np.float32)
    return write_ldc_lut_from_maps(
        out_path, x + float(shift_x_px), y + float(shift_y_px), ds_factor=ds_factor, swap_xy=swap_xy
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--ds", type=int, default=2)
    ap.add_argument("--dx", type=float, default=0.0)
    ap.add_argument("--dy", type=float, default=0.0)
    ap.add_argument("--swap", action="store_true")
    args = ap.parse_args()
    if args.dx == 0.0 and args.dy == 0.0:
        info = write_identity_lut(args.out, args.width, args.height, args.ds)
    else:
        info = write_constant_shift_lut(
            args.out, args.width, args.height, args.dx, args.dy, args.ds, args.swap
        )
    print(info)
