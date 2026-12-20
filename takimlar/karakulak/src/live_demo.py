"""Real-time split-screen live demo for NOCTIS-O1 on T3 Gemstone O1."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

try:
    import cv2  # type: ignore
except ImportError as exc:  # pragma: no cover
    raise SystemExit("OpenCV (cv2) is required for live_demo.py") from exc

SRC_DIR = Path(__file__).resolve().parent
TEAM_ROOT = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from noctis_pipeline import (  # noqa: E402
    Detection,
    LumaHysteresisGate,
    NoctisAsyncDualC7xPipeline,
    NoctisO1Pipeline,
    compute_bt601_luma,
)


def _iou_xyxy(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    xx1 = max(a[0], b[0])
    yy1 = max(a[1], b[1])
    xx2 = min(a[2], b[2])
    yy2 = min(a[3], b[3])
    inter = max(0.0, xx2 - xx1) * max(0.0, yy2 - yy1)
    if inter <= 0.0:
        return 0.0
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    bb = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(aa + bb - inter, 1e-6)


class SimpleIoUTracker:
    """Zero-dependency class-aware IoU tracker with EMA bbox smoothing."""

    def __init__(
        self,
        iou_thr: float = 0.35,
        alpha: float = 0.55,
        min_hits: int = 2,
        max_age: int = 2,
    ) -> None:
        self.iou_thr = float(iou_thr)
        self.alpha = float(alpha)
        self.min_hits = int(min_hits)
        self.max_age = int(max_age)
        self.tracks: list[dict] = []
        self.next_id: int = 1

    def update(self, dets: list[Detection]) -> list[tuple[int, Detection]]:
        matched_t: set[int] = set()
        matched_d: set[int] = set()
        pairs: list[tuple[float, int, int]] = []
        for ti, tr in enumerate(self.tracks):
            for di, d in enumerate(dets):
                if tr["class_id"] != d.class_id:
                    continue
                ov = _iou_xyxy(tr["box"], (d.x1, d.y1, d.x2, d.y2))
                if ov >= self.iou_thr:
                    pairs.append((ov, ti, di))
        pairs.sort(reverse=True)
        for _ov, ti, di in pairs:
            if ti in matched_t or di in matched_d:
                continue
            matched_t.add(ti)
            matched_d.add(di)
            tr = self.tracks[ti]
            d = dets[di]
            a = self.alpha
            bx = (d.x1, d.y1, d.x2, d.y2)
            tr["box"] = tuple(a * bx[k] + (1.0 - a) * tr["box"][k] for k in range(4))
            tr["conf"] = a * d.confidence + (1.0 - a) * tr["conf"]
            tr["class_name"] = d.class_name
            tr["hits"] += 1
            tr["age"] = 0

        for ti, tr in enumerate(self.tracks):
            if ti not in matched_t:
                tr["age"] += 1

        for di, d in enumerate(dets):
            if di in matched_d:
                continue
            self.tracks.append(
                {
                    "id": self.next_id,
                    "class_id": d.class_id,
                    "class_name": d.class_name,
                    "conf": float(d.confidence),
                    "box": (float(d.x1), float(d.y1), float(d.x2), float(d.y2)),
                    "hits": 1,
                    "age": 0,
                }
            )
            self.next_id += 1

        self.tracks = [t for t in self.tracks if t["age"] <= self.max_age]
        confirmed: list[tuple[int, Detection]] = []
        for t in self.tracks:
            if t["hits"] >= self.min_hits:
                bx = t["box"]
                confirmed.append(
                    (
                        int(t["id"]),
                        Detection(
                            class_id=int(t["class_id"]),
                            class_name=str(t["class_name"]),
                            confidence=float(t["conf"]),
                            x1=float(bx[0]),
                            y1=float(bx[1]),
                            x2=float(bx[2]),
                            y2=float(bx[3]),
                        ),
                    )
                )
        return confirmed


def clean_night_vision_isp(
    bgr: np.ndarray,
    prev_f32: np.ndarray | None = None,
    state: dict[str, float] | None = None,
    base_alpha: float = 0.28,
    motion_scale: float = 18.0,
) -> tuple[np.ndarray, np.ndarray]:
    """V15 aspect-ratio-preserving ISP night-vision enhancer (NumPy/OpenCV only).

    Stages:
      1. Motion-gated temporal EMA (suppresses static dark noise without ghosting)
      2. Pre-gain chroma denoising + shadow-weighted luma deblocking
      3. Temporally smoothed luma-only black-point-anchored lift + gentle S-curve
      4. Conservative CLAHE (weighted away from deep shadows) + edge-masked unsharp
      5. Shadow chroma suppression (eliminates green/purple cast in dark regions)
    """
    if state is None:
        state = {}

    cur_f = bgr.astype(np.float32)
    if prev_f32 is None or prev_f32.shape != cur_f.shape:
        next_prev = cur_f.copy()
    else:
        diff = np.mean(np.abs(cur_f - prev_f32), axis=2, keepdims=True)
        w = np.clip((diff - 1.5) / motion_scale, 0.0, 1.0)
        alpha = base_alpha + (1.0 - base_alpha) * w
        next_prev = prev_f32 * (1.0 - alpha) + cur_f * alpha

    den_u8 = np.clip(next_prev, 0, 255).astype(np.uint8)
    ycrcb = cv2.cvtColor(den_u8, cv2.COLOR_BGR2YCrCb)
    y_u8, cr, cb = cv2.split(ycrcb)

    # Pre-gain chroma cleanup (stronger in dark regions)
    cr_s = cv2.bilateralFilter(cr, 7, 18, 18)
    cb_s = cv2.bilateralFilter(cb, 7, 18, 18)
    cr_b = cv2.GaussianBlur(cr_s, (13, 13), 0)
    cb_b = cv2.GaussianBlur(cb_s, (13, 13), 0)
    dark_w = np.clip((48.0 - y_u8.astype(np.float32)) / 38.0, 0.0, 1.0)
    cr_c = cr_s * (1.0 - dark_w) + cr_b * dark_w
    cb_c = cb_s * (1.0 - dark_w) + cb_b * dark_w

    # Pre-gain macroblock smoothing strictly in deep shadows (Y < 18)
    y_bilat = cv2.bilateralFilter(y_u8, 9, 14, 14).astype(np.float32)
    y_smooth = cv2.GaussianBlur(y_bilat, (9, 9), 0)
    shadow_blk_w = np.clip((18.0 - y_u8.astype(np.float32)) / 14.0, 0.0, 1.0)
    y_clean = y_u8.astype(np.float32) * (1.0 - 0.85 * shadow_blk_w) + y_smooth * (0.85 * shadow_blk_w)
    y = y_clean / 255.0

    # Temporally smoothed exposure estimation (prevents pumping/flicker)
    mean_y = float(np.mean(y))
    p95_y = float(np.percentile(y, 95))
    if "ema_mean" not in state:
        state["ema_mean"] = mean_y
        state["ema_p95"] = p95_y
    else:
        state["ema_mean"] = 0.90 * state["ema_mean"] + 0.10 * mean_y
        state["ema_p95"] = 0.90 * state["ema_p95"] + 0.10 * p95_y

    em = state["ema_mean"]
    ep = max(state["ema_p95"], 0.03)
    extreme_dark_factor = float(np.clip((ep - 0.025) / 0.09, 0.38, 1.0))
    raw_gain = float(np.clip(0.54 / (ep + 0.08), 1.0, 4.6))
    target_gain = 1.0 + (raw_gain - 1.0) * extreme_dark_factor
    gamma = float(np.clip(0.52 + 0.36 * (em / 0.15), 0.52, 0.86))

    # Luma-only black-point-anchored lift + gentle S-curve
    black_floor = float(np.clip(np.percentile(y, 3) * 0.70, 0.0, 0.014))
    y_lin = np.clip((y - black_floor) / max(1.0 - black_floor, 0.5), 0.0, 1.0)
    y_g = np.power(np.clip(y_lin * target_gain, 0.0, 1.0), gamma)
    y_s = y_g * y_g * (3.0 - 2.0 * y_g)
    y_mix = 0.68 * y_g + 0.32 * y_s

    # Conservative CLAHE weighted away from pitch-black regions
    y_u8_m = np.clip(y_mix * 255.0, 0, 255).astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=1.30, tileGridSize=(8, 8))
    y_cl = clahe.apply(y_u8_m).astype(np.float32)
    cl_w = np.clip((y_u8_m.astype(np.float32) - 16.0) / 60.0, 0.0, 0.48)
    y_final = y_u8_m.astype(np.float32) * (1.0 - cl_w) + y_cl * cl_w

    # Edge-masked unsharp mask (sharp edges, clean flats)
    blur = cv2.GaussianBlur(y_final, (0, 0), 1.25)
    detail = y_final - blur
    edge_mask = np.clip((np.abs(detail) - 2.2) / 9.0, 0.0, 1.0)
    y_sharp = np.clip(y_final + 0.58 * detail * edge_mask, 0, 255).astype(np.uint8)

    # Shadow chroma suppression
    sat_keep = np.clip((y_sharp.astype(np.float32) - 16.0) / 52.0, 0.18, 1.08)
    cr_out = np.clip(128.0 + (cr_c - 128.0) * sat_keep, 0, 255).astype(np.uint8)
    cb_out = np.clip(128.0 + (cb_c - 128.0) * sat_keep, 0, 255).astype(np.uint8)

    out_bgr = cv2.cvtColor(cv2.merge([y_sharp, cr_out, cb_out]), cv2.COLOR_YCrCb2BGR)
    return out_bgr, next_prev


def draw_detections(
    bgr: np.ndarray,
    dets: list[Detection],
    color: tuple[int, int, int],
    track_ids: list[int] | None = None,
) -> np.ndarray:
    canvas = bgr.copy()
    for i, d in enumerate(dets):
        x1, y1, x2, y2 = int(d.x1), int(d.y1), int(d.x2), int(d.y2)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        prefix = f"#{track_ids[i]} " if track_ids is not None and i < len(track_ids) else ""
        label = f"{prefix}{d.class_name} {d.confidence:.2f}"
        cv2.putText(canvas, label, (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    return canvas


def main() -> None:
    parser = argparse.ArgumentParser(description="NOCTIS-O1 live split-screen demo")
    parser.add_argument("--source", default="0", help="Camera index (0), video path, or image folder")
    parser.add_argument("--model-dir", type=Path, default=TEAM_ROOT / "model")
    parser.add_argument("--conf", type=float, default=0.30)
    parser.add_argument("--luma-threshold", type=float, default=0.08)
    parser.add_argument("--adaptive", action="store_true", help="Use EMA + hysteresis gate for NOCTIS-O1")
    parser.add_argument("--async-dual", action="store_true", help="Overlap Core 0 + Core 1 safely with thread lock")
    parser.add_argument(
        "--isp-nv",
        action="store_true",
        help="Apply V15 zero-dependency night-vision ISP (temporal EMA + luma lift + shadow chroma clean) to right panel",
    )
    parser.add_argument(
        "--stabilize",
        action="store_true",
        help="Stabilize detections with SimpleIoUTracker (min_hits=2, max_age=2, EMA alpha=0.55)",
    )
    parser.add_argument("--gst", type=str, default=None, help="Optional GStreamer capture pipeline string")
    parser.add_argument("--output", type=Path, default=None, help="Optional output MP4 video path")
    parser.add_argument("--max-frames", type=int, default=0, help="Stop after N frames (0 = unlimited)")
    args = parser.parse_args()

    pipeline = NoctisO1Pipeline(
        model_dir=args.model_dir,
        luma_threshold=args.luma_threshold,
        conf_thresh=args.conf,
        prefer_tidl=True,
    )
    async_runner = NoctisAsyncDualC7xPipeline(pipeline) if args.async_dual else None
    gate = LumaHysteresisGate(luma_on=args.luma_threshold, luma_off=args.luma_threshold + 0.02, ema_alpha=0.30)
    tracker = SimpleIoUTracker(iou_thr=0.35, alpha=0.55, min_hits=2, max_age=2) if args.stabilize else None
    nv_prev_f32: np.ndarray | None = None
    nv_state: dict[str, float] = {}

    src_path = Path(args.source)
    if args.gst:
        frame_paths = []
        cap = cv2.VideoCapture(args.gst, cv2.CAP_GSTREAMER)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open GStreamer pipeline: {args.gst}")
    elif src_path.is_dir():
        frame_paths = sorted(p for p in src_path.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        cap = None
    else:
        frame_paths = []
        cap_src = int(args.source) if args.source.isdigit() else args.source
        cap = cv2.VideoCapture(cap_src)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video source: {args.source}")

    writer = None
    idx = 0
    while True:
        if cap is not None:
            ok, bgr = cap.read()
            if not ok:
                break
        else:
            if idx >= len(frame_paths):
                break
            bgr = cv2.imread(str(frame_paths[idx]), cv2.IMREAD_COLOR)
            idx += 1
            if bgr is None:
                continue

        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        luma = compute_bt601_luma(rgb)
        use_enh, ema_luma = gate.update(luma) if args.adaptive else (True, luma)

        if async_runner is not None:
            # Overlap Core 0 enhancement on C7x-1 with raw Core 1 detection on C7x-2;
            # NoctisO1Pipeline._core1_lock serializes shared Core 1 TIOVX access safely.
            f_enh = async_runner._core0_exec.submit(pipeline.enhance_rgb, rgb) if use_enh else None
            base_dets, base_meta = pipeline.detect_rgb(rgb, force_enhance=False)
            if f_enh is not None:
                enh_rgb = f_enh.result()
                noctis_dets, noctis_meta = pipeline.detect_rgb(enh_rgb, force_enhance=False)
                noctis_meta["enhanced"] = True
                noctis_meta["enhanced_rgb"] = enh_rgb
            else:
                noctis_dets, noctis_meta = base_dets, dict(base_meta)
        else:
            base_dets, base_meta = pipeline.detect_rgb(rgb, force_enhance=False)
            noctis_dets, noctis_meta = pipeline.detect_rgb(rgb, force_enhance=use_enh)

        left = draw_detections(bgr, base_dets, (0, 140, 255))
        right_rgb = noctis_meta["enhanced_rgb"] if noctis_meta["enhanced_rgb"] is not None else rgb
        if right_rgb.shape[:2] != bgr.shape[:2]:
            right_rgb = cv2.resize(right_rgb, (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_LINEAR)
        right_bgr = cv2.cvtColor(right_rgb, cv2.COLOR_RGB2BGR)
        if args.isp_nv:
            # Aspect-ratio-preserving V15 night-vision ISP on the native-resolution display frame
            right_bgr, nv_prev_f32 = clean_night_vision_isp(bgr, prev_f32=nv_prev_f32, state=nv_state)
        if tracker is not None:
            tracked = tracker.update(noctis_dets)
            draw_ids: list[int] | None = [tid for tid, _ in tracked]
            draw_dets: list[Detection] = [d for _, d in tracked]
        else:
            draw_ids = None
            draw_dets = noctis_dets
        right = draw_detections(right_bgr, draw_dets, (0, 255, 140), track_ids=draw_ids)

        for panel in (left, right):
            overlay = panel.copy()
            cv2.rectangle(overlay, (0, 0), (panel.shape[1], 36), (12, 16, 22), -1)
            cv2.addWeighted(overlay, 0.72, panel, 0.28, 0.0, dst=panel)

        cv2.putText(
            left,
            f"RAW YOLOv8s@{pipeline.det_input_h}x{pipeline.det_input_w} | {len(base_dets)} det | {base_meta['latency_ms']:.1f}ms | Luma {base_meta['mean_luma']:.3f}",
            (12, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (0, 180, 255),
            2,
        )
        tm = noctis_meta.get("timings_ms", {})
        gate_str = "ENH" if noctis_meta["enhanced"] else "BYPASS"
        if args.isp_nv:
            gate_str = f"{gate_str}+ISP-NV"
        if tracker is not None:
            gate_str = f"{gate_str}+STAB"
        cpu_ms = tm.get("letterbox_ms", 0.0) + tm.get("decode_nms_ms", 0.0)
        delta_det = len(draw_dets) - len(base_dets)
        delta_tag = f" (+{delta_det} DET)" if delta_det > 0 else ""
        cv2.putText(
            right,
            f"NOCTIS-O1 [{gate_str} ema={ema_luma:.3f}] | {len(draw_dets)} det{delta_tag} | C0:{tm.get('core0_ms',0):.1f} C1:{tm.get('core1_ms',0):.1f} CPU:{cpu_ms:.1f}ms",
            (12, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (0, 255, 140),
            2,
        )
        combined = np.hstack([left, right])

        if args.output is not None:
            if writer is None:
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(str(args.output), fourcc, 15.0, (combined.shape[1], combined.shape[0]))
            writer.write(combined)
        else:
            cv2.imshow("NOCTIS-O1 Split Demo", combined)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        if args.max_frames > 0 and idx >= args.max_frames:
            break
        if cap is not None:
            idx += 1

    if async_runner is not None:
        async_runner.close()
    if cap is not None:
        cap.release()
    if writer is not None:
        writer.release()
    if args.output is None:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
