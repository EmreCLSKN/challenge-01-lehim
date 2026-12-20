#!/usr/bin/env python3
"""CSI0 (sol) ve CSI1 (sag) IMX296 kameralardan eszamanli satranc tahtasi cifti toplar.

Kullanim (root / sudo ile, servisler kapaliyken):
  sudo python3 stereo_topla.py --out /home/gemstone/merlin/stereo/kalibrasyon/cekilen --count 20
"""
import argparse
import glob
import math
import os
import re
import signal
import subprocess
import sys
import threading
import time

import cv2
import numpy as np

os.environ.setdefault("GST_PLUGIN_PATH", "/home/gemstone/merlin/camera/isp/plugin")
os.environ.setdefault("MERLIN_AWB", "0")
os.environ.setdefault("GST_REGISTRY_1_0", "/var/tmp/merlin-gst-registry.bin")

import gi
gi.require_version("Gst", "1.0")
from gi.repository import Gst


def find_imx296_path(bridge_substr: str):
    """media-ctl uzerinden belirli csi-bridge'e bagli IMX296 dugumlerini bulur."""
    for mdev in sorted(glob.glob("/dev/media*")):
        out = subprocess.run(
            ["media-ctl", "-d", mdev, "-p"], capture_output=True, text=True, check=False
        ).stdout
        if "imx296" not in out.lower() or bridge_substr not in out:
            continue
        m_sensor = re.search(r"^- entity \d+: (imx296 [^ (]+)", out, re.MULTILINE)
        m_bridge = re.search(r"^- entity \d+: ([^ (]*csi-bridge[^ (]*)", out, re.MULTILINE)
        m_ticsi = re.search(r"^- entity \d+: ([^ (]*ticsi2rx)", out, re.MULTILINE)
        if not (m_sensor and m_bridge and m_ticsi):
            continue
        sensor_ent, bridge_ent, ticsi_ent = m_sensor.group(1), m_bridge.group(1), m_ticsi.group(1)

        def devnode(ent):
            p = subprocess.run(
                ["media-ctl", "-d", mdev, "-p", "-e", ent], capture_output=True, text=True, check=False
            ).stdout
            mm = re.search(r"device node name\s+(\S+)", p)
            return mm.group(1) if mm else None

        subdev = devnode(sensor_ent)
        video = devnode(f"{ticsi_ent} context 0")
        if subdev and video:
            return {
                "media": mdev,
                "sensor_ent": sensor_ent,
                "bridge_ent": bridge_ent,
                "ticsi_ent": ticsi_ent,
                "subdev": subdev,
                "video": video,
            }
    return None


def configure_sensor(cam: dict, fps: int):
    fmt = "[fmt:SRGGB10_1X10/1456x1088 field:none]"
    subprocess.run(["media-ctl", "-d", cam["media"], "-V", f'"{cam["sensor_ent"]}":0 {fmt}'], check=True)
    for ent in (cam["bridge_ent"], cam["ticsi_ent"]):
        for pad in (0, 1):
            subprocess.run(["media-ctl", "-d", cam["media"], "-V", f'"{ent}":{pad} {fmt}'], check=False)
    subprocess.run(
        ["v4l2-ctl", "-d", cam["video"], "--set-fmt-video=width=1456,height=1088,pixelformat=RG10"],
        check=True,
    )
    vblank = max(30, int(1e6 / (fps * 14.8148) + 0.5) - 1088)
    subprocess.run(["v4l2-ctl", "-d", cam["subdev"], f"--set-ctrl=vertical_blanking={vblank}"], check=True)


def check_services_stopped():
    for svc in ("merlin-camera", "merlin-stereo"):
        r = subprocess.run(["systemctl", "show", "-p", "ActiveState", "--value", svc], capture_output=True, text=True)
        if r.stdout.strip() == "active":
            sys.exit(f"HATA: {svc} aktif! Once servisi durdurun.")


def nv12_to_bgr(sample, width: int, height: int):
    buf = sample.get_buffer()
    pts_ns = int(buf.pts)
    ok, mapinfo = buf.map(Gst.MapFlags.READ)
    if not ok:
        return None, pts_ns
    try:
        arr = np.frombuffer(mapinfo.data, dtype=np.uint8)
        nv12 = arr[: width * height * 3 // 2].reshape((height * 3 // 2, width))
        bgr = cv2.cvtColor(nv12, cv2.COLOR_YUV2BGR_NV12)
        return bgr, pts_ns
    finally:
        buf.unmap(mapinfo)


def main():
    ap = argparse.ArgumentParser(description="Eszamanli sol/sag satranc tahtasi goruntusu topla")
    ap.add_argument("--out", default="/home/gemstone/merlin/stereo/kalibrasyon/cekilen")
    ap.add_argument("--cols", type=int, default=9, help="Ic kose sayisi (sutun)")
    ap.add_argument("--rows", type=int, default=6, help="Ic kose sayisi (satir)")
    ap.add_argument("--count", type=int, default=22, help="Hedeflenen gecerli cift sayisi")
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--fps", type=int, default=15)
    ap.add_argument("--interval", type=float, default=1.2, help="Kayitlar arasi en az sure (sn)")
    ap.add_argument("--max-pts-diff-ms", type=float, default=35.0, help="Sol/sag en fazla zaman farki (ms)")
    args = ap.parse_args()

    check_services_stopped()
    left_cam = find_imx296_path("30101000")
    right_cam = find_imx296_path("30121000")
    if not left_cam or not right_cam:
        sys.exit(
            f"HATA: Cift IMX296 bulunamadi! CSI0={bool(left_cam)}, CSI1={bool(right_cam)}. "
            "Iki kameranin da takili ve overlay yuklenmis oldugundan emin olun."
        )

    os.makedirs(args.out, exist_ok=True)
    configure_sensor(left_cam, args.fps)
    configure_sensor(right_cam, args.fps)

    dcc_dir = "/home/gemstone/merlin/camera/isp/dcc"
    os.environ.setdefault("CAMERA_ISP_SDK_SENSOR_PATH", "/home/gemstone/merlin/camera/isp/profiles/kalite")

    Gst.init(None)
    pipe_str = (
        f"v4l2src device={left_cam['video']} io-mode=dmabuf-import ! queue leaky=2 max-size-buffers=2 ! "
        f"video/x-bayer,width=1456,height=1088,format=rggb10,framerate={args.fps}/1 ! "
        f"tiovxisp name=isp_l sensor-name=imx296 dcc-isp-file={dcc_dir}/dcc_viss.bin format-msb=9 "
        f"  sink_0::dcc-2a-file={dcc_dir}/dcc_2a.bin sink_0::device={left_cam['subdev']} ! "
        f"video/x-raw,format=NV12,width=1456,height=1088,framerate={args.fps}/1 ! "
        f"tiovxmultiscaler target=VPAC_MSC1 ! video/x-raw,format=NV12,width={args.width},height={args.height} ! "
        f"appsink name=sink_l drop=true max-buffers=1 sync=false "
        f"v4l2src device={right_cam['video']} io-mode=dmabuf-import ! queue leaky=2 max-size-buffers=2 ! "
        f"video/x-bayer,width=1456,height=1088,format=rggb10,framerate={args.fps}/1 ! "
        f"tiovxisp name=isp_r sensor-name=imx296 dcc-isp-file={dcc_dir}/dcc_viss.bin format-msb=9 "
        f"  sink_0::dcc-2a-file={dcc_dir}/dcc_2a.bin sink_0::device={right_cam['subdev']} "
        f"  sink_0::ae-mode=manual sink_0::awb-mode=manual ! "
        f"video/x-raw,format=NV12,width=1456,height=1088,framerate={args.fps}/1 ! "
        f"tiovxmultiscaler target=VPAC_MSC2 ! video/x-raw,format=NV12,width={args.width},height={args.height} ! "
        f"appsink name=sink_r drop=true max-buffers=1 sync=false"
    )
    pipe = Gst.parse_launch(pipe_str)
    sink_l = pipe.get_by_name("sink_l")
    sink_r = pipe.get_by_name("sink_r")

    stop_ev = threading.Event()
    sig_seen = False

    def on_sig(_signum, _frame):
        nonlocal sig_seen
        if not sig_seen:
            sig_seen = True
            stop_ev.set()

    signal.signal(signal.SIGINT, on_sig)

    # Sag kameranin pozlama/kazancini sol kameraya esitle
    def sync_exp():
        last = (None, None)
        while not stop_ev.is_set():
            out = subprocess.run(
                ["v4l2-ctl", "-d", left_cam["subdev"], "-C", "exposure,analogue_gain"],
                capture_output=True, text=True, check=False,
            ).stdout
            m_e = re.search(r"exposure:\s*(\d+)", out)
            m_g = re.search(r"analogue_gain:\s*(\d+)", out)
            if m_e and m_g:
                cur = (m_e.group(1), m_g.group(1))
                if cur != last:
                    subprocess.run(
                        ["v4l2-ctl", "-d", right_cam["subdev"], "--set-ctrl", f"exposure={cur[0]},analogue_gain={cur[1]}"],
                        check=False,
                    )
                    last = cur
            stop_ev.wait(0.15)

    exp_thread = threading.Thread(target=sync_exp, daemon=True)
    exp_thread.start()

    pipe.set_state(Gst.State.PLAYING)
    print(f"Kalibrasyon toplama basladi ({args.cols}x{args.rows} satranc tahtasi). Hedef: {args.count} cift.")
    print("Tahtayi farkli mesafe ve acilarda tutun (kose + merkez kapsansin). Durdurmak icin Ctrl+C.")

    pattern = (args.cols, args.rows)
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_FAST_CHECK
    saved = 0
    last_saved_t = 0.0
    last_center = None

    try:
        while not stop_ev.is_set() and saved < args.count:
            sl = sink_l.try_pull_sample(200_000_000)
            sr = sink_r.try_pull_sample(200_000_000)
            if not sl or not sr:
                continue
            img_l, pts_l = nv12_to_bgr(sl, args.width, args.height)
            img_r, pts_r = nv12_to_bgr(sr, args.width, args.height)
            if img_l is None or img_r is None:
                continue
            pts_diff_ms = abs(pts_l - pts_r) / 1e6
            if pts_diff_ms > args.max_pts_diff_ms:
                continue

            now = time.monotonic()
            if now - last_saved_t < args.interval:
                continue

            gray_l = cv2.cvtColor(img_l, cv2.COLOR_BGR2GRAY)
            gray_r = cv2.cvtColor(img_r, cv2.COLOR_BGR2GRAY)
            ok_l, c_l = cv2.findChessboardCorners(gray_l, pattern, flags)
            ok_r, c_r = cv2.findChessboardCorners(gray_r, pattern, flags)
            if not (ok_l and ok_r):
                continue

            center = c_l.reshape(-1, 2).mean(axis=0)
            if last_center is not None and math.hypot(*(center - last_center)) < 35.0:
                continue

            saved += 1
            cv2.imwrite(os.path.join(args.out, f"left_{saved:03d}.png"), img_l)
            cv2.imwrite(os.path.join(args.out, f"right_{saved:03d}.png"), img_r)
            last_saved_t = now
            last_center = center
            print(f"[{saved:02d}/{args.count}] Kaydedildi (zaman farki {pts_diff_ms:.1f} ms)")
    finally:
        stop_ev.set()
        pipe.set_state(Gst.State.NULL)
        print(f"Tamamlandi: {saved} cift kaydedildi -> {args.out}")


if __name__ == "__main__":
    main()
