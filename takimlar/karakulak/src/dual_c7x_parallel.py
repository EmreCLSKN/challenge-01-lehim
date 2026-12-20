#!/usr/bin/env python3
"""Reusable Dual-C7x parallel benchmark runner for NOCTIS-O1 detectors.

Runs both sequential single-core and true Dual-C7x parallel inference (C7x-1 + C7x-2)
on a test set directory and reports mAP@0.5 / mAP@0.5:0.95 (overall + dark subsets)
along with throughput speedup metrics.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

SRC_DIR = Path(__file__).resolve().parent
TEAM_ROOT = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from degerlendir import IMAGE_EXTS, evaluate_detections, load_class_names, load_gt_boxes  # noqa: E402
from noctis_pipeline import compute_bt601_luma, decode_yolov8_heads, letterbox_rgb  # noqa: E402


def _make_tidl_session(
    onnx_path: Path,
    artifacts_dir: Path,
    core_number: int,
    prefer_tidl: bool = True,
) -> tuple[Any, str]:
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.log_severity_level = 3
    if prefer_tidl and "TIDLExecutionProvider" in ort.get_available_providers():
        sess = ort.InferenceSession(
            str(onnx_path),
            providers=["TIDLExecutionProvider", "CPUExecutionProvider"],
            provider_options=[
                {
                    "artifacts_folder": str(artifacts_dir),
                    "core_number": int(core_number),
                    "debug_level": 0,
                },
                {},
            ],
            sess_options=so,
        )
        return sess, f"TIDLExecutionProvider(core={core_number})"

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"], sess_options=so)
    return sess, "CPUExecutionProvider"


def _prepare_input(rgb: np.ndarray, imgsz: int, is_uint8: bool) -> tuple[np.ndarray, float, float, float]:
    lb, sc, px, py = letterbox_rgb(rgb, imgsz)
    chw = np.ascontiguousarray(lb.transpose(2, 0, 1)[None, ...])
    if is_uint8:
        return chw, sc, px, py
    return chw.astype(np.float32) * np.float32(1.0 / 255.0), sc, px, py


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="NOCTIS-O1 Dual-C7x parallel benchmark runner")
    parser.add_argument("--onnx", type=Path, required=True, help="Path to detector ONNX model")
    parser.add_argument("--artifacts", type=Path, required=True, help="Path to TIDL artifacts directory")
    parser.add_argument("--imgsz", type=int, default=640, help="Square detector input size (e.g. 512 or 640)")
    parser.add_argument("--conf", type=float, default=0.001, help="Decode confidence threshold")
    parser.add_argument("--eval-conf", type=float, default=0.25, help="Evaluation confidence threshold")
    parser.add_argument("--iou", type=float, default=0.45, help="NMS IoU threshold")
    parser.add_argument("--test-dir", type=Path, default=TEAM_ROOT / "test-seti", help="Dataset directory")
    parser.add_argument("--tag", type=str, default=None, help="Run label (defaults to ONNX stem)")
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON output path")
    parser.add_argument("--core-a", type=int, default=1, help="First C7x core number")
    parser.add_argument("--core-b", type=int, default=2, help="Second C7x core number")
    parser.add_argument("--cpu-fallback", action="store_true", help="Allow CPU fallback when TIDL is unavailable")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    tag = args.tag or args.onnx.stem
    img_dir = args.test_dir / "goruntuler"
    lbl_dir = args.test_dir / "etiketler"
    class_names = load_class_names(args.test_dir)
    imgs = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    if not imgs:
        raise RuntimeError(f"No images found in {img_dir}")

    preloaded: list[tuple[np.ndarray, int, int]] = []
    lumas: list[float] = []
    gts: list[Any] = []
    for p in imgs:
        rgb = np.asarray(Image.open(p).convert("RGB"))
        h0, w0 = rgb.shape[:2]
        preloaded.append((rgb, w0, h0))
        lumas.append(compute_bt601_luma(rgb))
        gts.append(load_gt_boxes(lbl_dir / f"{p.stem}.txt", w0, h0))

    print(
        f"[DUAL-C7x] tag={tag} | imgsz={args.imgsz} | images={len(imgs)} "
        f"| conf={args.conf} | eval_conf={args.eval_conf}",
        flush=True,
    )

    s1 = s2 = None
    try:
        prefer_tidl = True
        s1, ep1 = _make_tidl_session(args.onnx, args.artifacts, args.core_a, prefer_tidl=prefer_tidl)
        s2, ep2 = _make_tidl_session(args.onnx, args.artifacts, args.core_b, prefer_tidl=prefer_tidl)
        if not args.cpu_fallback and ("CPUExecutionProvider" in (ep1, ep2)):
            raise RuntimeError(
                f"TIDL execution provider unavailable (got {ep1}, {ep2}); pass --cpu-fallback to allow CPU"
            )

        inp_meta = s1.get_inputs()[0]
        inp_name = inp_meta.name
        is_uint8 = "uint8" in str(inp_meta.type).lower()
        dummy_dtype = np.uint8 if is_uint8 else np.float32
        dummy = np.zeros((1, 3, args.imgsz, args.imgsz), dtype=dummy_dtype)
        s1.run(None, {inp_name: dummy})
        s2.run(None, {inp_name: dummy})
        print(
            f"[WARMUP] {ep1} & {ep2} ready @ {args.imgsz}x{args.imgsz} (input={inp_name}, dtype={inp_meta.type})",
            flush=True,
        )

        # 1) Single-core sequential pass
        seq_lats: list[float] = []
        t_seq = time.perf_counter()
        for rgb, w0, h0 in preloaded:
            t0 = time.perf_counter()
            inp, sc, px, py = _prepare_input(rgb, args.imgsz, is_uint8)
            outs = s1.run(None, {inp_name: inp})
            decode_yolov8_heads(
                outs,
                sc,
                px,
                py,
                w0,
                h0,
                input_size=args.imgsz,
                conf_thresh=args.conf,
                iou_thresh=args.iou,
                class_names=class_names,
            )
            seq_lats.append((time.perf_counter() - t0) * 1000.0)
        seq_total = time.perf_counter() - t_seq
        seq_fps = len(preloaded) / max(seq_total, 1e-9)

        # 2) Dual-C7x parallel pass
        def run_one(job: tuple[int, Any]):
            idx, sess = job
            rgb, w0, h0 = preloaded[idx]
            inp, sc, px, py = _prepare_input(rgb, args.imgsz, is_uint8)
            outs = sess.run(None, {inp_name: inp})
            dets = decode_yolov8_heads(
                outs,
                sc,
                px,
                py,
                w0,
                h0,
                input_size=args.imgsz,
                conf_thresh=args.conf,
                iou_thresh=args.iou,
                class_names=class_names,
            )
            return idx, dets

        t_par = time.perf_counter()
        par_preds: list[Any] = [None] * len(preloaded)
        with ThreadPoolExecutor(max_workers=2) as ex:
            jobs = [(i, s1 if (i % 2 == 0) else s2) for i in range(len(preloaded))]
            for idx, dets in ex.map(run_one, jobs):
                par_preds[idx] = dets
        par_total = time.perf_counter() - t_par
        par_fps = len(preloaded) / max(par_total, 1e-9)

        m_eval = evaluate_detections(par_preds, gts, len(class_names), eval_conf=args.eval_conf)

        def sub_eval(luma_th: float) -> dict[str, Any]:
            indices = [k for k, lm in enumerate(lumas) if lm < luma_th]
            if not indices:
                return {"mAP50": 0.0, "mAP50_95": 0.0, "n": 0}
            r = evaluate_detections(
                [par_preds[k] for k in indices],
                [gts[k] for k in indices],
                len(class_names),
                eval_conf=args.eval_conf,
            )
            return {
                "mAP50": round(float(r["map50"]), 4),
                "mAP50_95": round(float(r["map50_95"]), 4),
                "n": len(indices),
            }

        res: dict[str, Any] = {
            "metrik_adi": "mAP@0.5",
            "metrik_degeri": round(float(m_eval["map50"]), 4),
            "fps": round(par_fps, 2),
            "fps_tek_cekirdek": round(seq_fps, 2),
            "gecikme_ort_ms": round(float(np.mean(seq_lats)), 2),
            "gecikme_p95_ms": round(float(np.percentile(seq_lats, 95)), 2),
            "ornek_sayisi": len(imgs),
            "ek_metrikler": {
                "tag": tag,
                "onnx": str(args.onnx),
                "artifacts": str(args.artifacts),
                "imgsz": args.imgsz,
                "conf_thresh": args.conf,
                "eval_conf": args.eval_conf,
                "iou_thresh": args.iou,
                "backends": [ep1, ep2],
                "dual_core_speedup": round(par_fps / max(seq_fps, 1e-9), 2),
                "par_total_sn": round(par_total, 2),
                "seq_total_sn": round(seq_total, 2),
                "full_metrics": {k: round(float(v), 4) for k, v in m_eval.items()},
                "dark_luma_008": sub_eval(0.08),
                "vdark_luma_004": sub_eval(0.04),
                "pitch_luma_002": sub_eval(0.02),
            },
        }

        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"[SAVED] {args.output}", flush=True)

        print(f"\n=== DUAL-C7x PARALLEL RESULT ({tag}) ===\n" + json.dumps(res, indent=2, ensure_ascii=False), flush=True)
    finally:
        s1 = None
        s2 = None
        gc.collect()


if __name__ == "__main__":
    main()
