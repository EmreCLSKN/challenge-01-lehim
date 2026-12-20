"""Official T3 Gemstone Challenge-1 offline evaluator for Team karakulak (NOCTIS-O1)."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

SRC_DIR = Path(__file__).resolve().parent
TEAM_ROOT = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from noctis_pipeline import EXDARK_CLASSES, Detection, NoctisAsyncDualC7xPipeline, NoctisO1Pipeline  # noqa: E402

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_class_names(test_dir: Path) -> list[str]:
    cls_file = test_dir / "siniflar.txt"
    if cls_file.is_file():
        lines = [ln.strip() for ln in cls_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if lines:
            return lines
    return list(EXDARK_CLASSES)


def load_gt_boxes(lbl_path: Path, img_w: int, img_h: int) -> np.ndarray:
    """Load YOLO normalized labels -> Nx5 [cls_id, x1, y1, x2, y2] in pixel space."""
    if not lbl_path.is_file():
        return np.zeros((0, 5), dtype=np.float32)
    rows: list[list[float]] = []
    for ln in lbl_path.read_text(encoding="utf-8").splitlines():
        parts = ln.strip().split()
        if len(parts) < 5:
            continue
        cid = float(int(float(parts[0])))
        cx, cy, bw, bh = float(parts[1]) * img_w, float(parts[2]) * img_h, float(parts[3]) * img_w, float(parts[4]) * img_h
        rows.append([cid, cx - 0.5 * bw, cy - 0.5 * bh, cx + 0.5 * bw, cy + 0.5 * bh])
    return np.asarray(rows, dtype=np.float32) if rows else np.zeros((0, 5), dtype=np.float32)


def box_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute MxN IoU matrix between xyxy boxes_a (M,4) and boxes_b (N,4)."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)
    xa1 = boxes_a[:, 0:1]
    ya1 = boxes_a[:, 1:2]
    xa2 = boxes_a[:, 2:3]
    ya2 = boxes_a[:, 3:4]

    xb1 = boxes_b[None, :, 0]
    yb1 = boxes_b[None, :, 1]
    xb2 = boxes_b[None, :, 2]
    yb2 = boxes_b[None, :, 3]

    inter_w = np.maximum(0.0, np.minimum(xa2, xb2) - np.maximum(xa1, xb1))
    inter_h = np.maximum(0.0, np.minimum(ya2, yb2) - np.maximum(ya1, yb1))
    inter = inter_w * inter_h

    area_a = np.maximum(0.0, xa2 - xa1) * np.maximum(0.0, ya2 - ya1)
    area_b = np.maximum(0.0, xb2 - xb1) * np.maximum(0.0, yb2 - yb1)
    return inter / (area_a + area_b - inter + 1e-9)


def compute_ap(recall: np.ndarray, precision: np.ndarray) -> float:
    """101-point interpolated COCO Average Precision."""
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([1.0], precision, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    x = np.linspace(0.0, 1.0, 101)
    return float(np.mean(np.interp(x, mrec, mpre)))


def evaluate_detections(
    all_preds: list[list[Detection]],
    all_gts: list[np.ndarray],
    num_classes: int,
    eval_conf: float = 0.25,
) -> dict[str, float]:
    """Compute mAP@0.5, mAP@0.5:0.95, precision, and recall over all images."""
    iou_thresholds = np.linspace(0.50, 0.95, 10)
    aps_per_thresh = np.zeros((num_classes, len(iou_thresholds)), dtype=np.float64)
    gt_counts = np.zeros(num_classes, dtype=np.int64)

    for gt in all_gts:
        for cid in gt[:, 0].astype(int):
            if 0 <= cid < num_classes:
                gt_counts[cid] += 1

    # Gather predictions globally per class sorted by confidence descending
    total_tp_conf = 0
    total_fp_conf = 0
    for cid in range(num_classes):
        n_gt = int(gt_counts[cid])
        if n_gt == 0:
            continue

        preds_c: list[tuple[int, float, np.ndarray]] = []
        for img_idx, dets in enumerate(all_preds):
            for d in dets:
                if d.class_id == cid:
                    preds_c.append((img_idx, d.confidence, np.array([d.x1, d.y1, d.x2, d.y2], dtype=np.float32)))
        if not preds_c:
            continue

        preds_c.sort(key=lambda item: item[1], reverse=True)
        confs_c = np.array([p[1] for p in preds_c], dtype=np.float64)
        tp_mat = np.zeros((len(preds_c), len(iou_thresholds)), dtype=np.float64)

        gt_by_img: dict[int, np.ndarray] = {}
        matched_by_img: dict[int, np.ndarray] = {}
        for img_idx, gt in enumerate(all_gts):
            mask = gt[:, 0].astype(int) == cid
            if np.any(mask):
                g_boxes = gt[mask, 1:5]
                gt_by_img[img_idx] = g_boxes
                matched_by_img[img_idx] = np.zeros((len(g_boxes), len(iou_thresholds)), dtype=bool)

        for p_idx, (img_idx, _conf, p_box) in enumerate(preds_c):
            g_boxes = gt_by_img.get(img_idx)
            if g_boxes is None or len(g_boxes) == 0:
                continue
            ious = box_iou_matrix(p_box[None, :], g_boxes)[0]
            for t_idx, thr in enumerate(iou_thresholds):
                unmatched = ~matched_by_img[img_idx][:, t_idx]
                if not np.any(unmatched):
                    continue
                cand_ious = np.where(unmatched, ious, -1.0)
                best_g = int(np.argmax(cand_ious))
                if float(cand_ious[best_g]) >= thr:
                    matched_by_img[img_idx][best_g, t_idx] = True
                    tp_mat[p_idx, t_idx] = 1.0

        for t_idx in range(len(iou_thresholds)):
            tp_cum = np.cumsum(tp_mat[:, t_idx])
            fp_cum = np.cumsum(1.0 - tp_mat[:, t_idx])
            rec = tp_cum / (n_gt + 1e-9)
            prec = tp_cum / (tp_cum + fp_cum + 1e-9)
            aps_per_thresh[cid, t_idx] = compute_ap(rec, prec)

        conf_mask = confs_c >= eval_conf
        if np.any(conf_mask):
            tp_at_c = int(np.sum(tp_mat[conf_mask, 0]))
            total_tp_conf += tp_at_c
            total_fp_conf += int(np.sum(conf_mask)) - tp_at_c

    valid_classes = gt_counts > 0
    unlabeled_class_preds = sum(
        1
        for dets in all_preds
        for d in dets
        if d.confidence >= eval_conf and 0 <= d.class_id < num_classes and gt_counts[d.class_id] == 0
    )
    if not np.any(valid_classes):
        return {
            "map50": 0.0,
            "map50_95": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "evaluated_classes": 0,
            "total_classes": int(num_classes),
            "unlabeled_class_preds": int(unlabeled_class_preds),
        }

    map50 = float(np.mean(aps_per_thresh[valid_classes, 0]))
    map50_95 = float(np.mean(aps_per_thresh[valid_classes, :]))
    total_gt = int(np.sum(gt_counts))
    precision = float(total_tp_conf / max(total_tp_conf + total_fp_conf, 1))
    recall = float(total_tp_conf / max(total_gt, 1))
    return {
        "map50": round(map50, 4),
        "map50_95": round(map50_95, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "evaluated_classes": int(np.sum(valid_classes)),
        "total_classes": int(num_classes),
        "unlabeled_class_preds": int(unlabeled_class_preds),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="NOCTIS-O1 offline evaluation")
    parser.add_argument("--test-seti", type=Path, default=Path(os.environ.get("TEST_SETI", TEAM_ROOT / "test-seti")))
    parser.add_argument(
        "--cikti-dizini", type=Path, default=Path(os.environ.get("CIKTI_DIZINI", TEAM_ROOT / "cikti"))
    )
    parser.add_argument("--model-dir", type=Path, default=TEAM_ROOT / "model")
    parser.add_argument("--limit", type=int, default=0, help="Evaluate only first N images (0=all)")
    parser.add_argument("--luma-threshold", type=float, default=0.08)
    parser.add_argument("--conf-thresh", type=float, default=0.001, help="Candidate confidence threshold for PR curve")
    parser.add_argument("--iou-thresh", type=float, default=0.45, help="NMS IoU threshold")
    parser.add_argument("--eval-conf", type=float, default=0.25, help="Confidence threshold for Precision/Recall")
    parser.add_argument("--async-dual", action="store_true", help="Overlap Core 0 and Core 1 across frames")
    parser.add_argument("--require-tidl", action="store_true", help="Fail instead of falling back to CPU if TIDL is unavailable")
    parser.add_argument("--strict-core-pin", action="store_true", help="Fail if explicit C7x core_number pinning fails")
    args = parser.parse_args()

    if not (0.0 <= args.conf_thresh <= 1.0 and 0.0 <= args.eval_conf <= 1.0 and 0.0 <= args.iou_thresh <= 1.0):
        raise ValueError("conf_thresh, eval_conf, and iou_thresh must be in [0.0, 1.0]")
    if args.conf_thresh > args.eval_conf:
        raise ValueError(f"conf_thresh ({args.conf_thresh}) cannot exceed eval_conf ({args.eval_conf})")

    class_names = load_class_names(args.test_seti)
    img_dir = args.test_seti / "goruntuler"
    lbl_dir = args.test_seti / "etiketler"
    images = sorted(p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    if args.limit > 0:
        images = images[: args.limit]
    if not images:
        raise FileNotFoundError(f"No evaluation images found under {img_dir}")

    pipeline = NoctisO1Pipeline(
        model_dir=args.model_dir,
        luma_threshold=args.luma_threshold,
        conf_thresh=args.conf_thresh,
        iou_thresh=args.iou_thresh,
        prefer_tidl=True,
        require_tidl=args.require_tidl,
        strict_core_pin=args.strict_core_pin,
        class_names=class_names,
    )

    # Warmup run for stable latency timing
    first_rgb = np.asarray(Image.open(images[0]).convert("RGB"))
    pipeline.detect_rgb(first_rgb)

    all_preds: list[list[Detection]] = []
    all_gts: list[np.ndarray] = []
    latencies_ms: list[float] = []
    stage_timings: dict[str, list[float]] = {
        "luma_ms": [],
        "core0_ms": [],
        "letterbox_ms": [],
        "core1_ms": [],
        "decode_nms_ms": [],
    }
    core0_triggered = 0

    t_wall_start = time.perf_counter()
    if args.async_dual:
        rgb_iter = (np.asarray(Image.open(p).convert("RGB")) for p in images)
        with NoctisAsyncDualC7xPipeline(pipeline) as async_pipe:
            for img_path, (dets, meta) in zip(images, async_pipe.process_stream(rgb_iter)):
                h, w = meta["orig_hw"]
                all_preds.append(dets)
                all_gts.append(load_gt_boxes(lbl_dir / f"{img_path.stem}.txt", w, h))
                latencies_ms.append(float(meta["latency_ms"]))
                for k, arr in stage_timings.items():
                    arr.append(float(meta["timings_ms"][k]))
                if meta["enhanced"]:
                    core0_triggered += 1
    else:
        for img_path in images:
            rgb = np.asarray(Image.open(img_path).convert("RGB"))
            h, w = rgb.shape[:2]
            dets, meta = pipeline.detect_rgb(rgb)
            gt = load_gt_boxes(lbl_dir / f"{img_path.stem}.txt", w, h)
            all_preds.append(dets)
            all_gts.append(gt)
            latencies_ms.append(float(meta["latency_ms"]))
            for k, arr in stage_timings.items():
                arr.append(float(meta["timings_ms"][k]))
            if meta["enhanced"]:
                core0_triggered += 1
    wall_s = time.perf_counter() - t_wall_start

    metrics = evaluate_detections(all_preds, all_gts, num_classes=len(class_names), eval_conf=args.eval_conf)
    mean_ms = float(np.mean(latencies_ms))
    p95_ms = float(np.percentile(latencies_ms, 95))
    throughput_fps = float(len(images) / max(wall_s, 1e-6))
    fps = float(1000.0 / max(mean_ms, 1e-6))

    print(
        f"[NOCTIS-O1] Backends: core0={pipeline.core0_backend} | core1_raw={pipeline.core1_raw_backend} | core1_enh={pipeline.core1_enh_backend}",
        flush=True,
    )
    sonuc = {
        "metrik_adi": "mAP@0.5",
        "metrik_degeri": metrics["map50"],
        "fps": round(fps, 2),
        "gecikme_ort_ms": round(mean_ms, 2),
        "gecikme_p95_ms": round(p95_ms, 2),
        "ornek_sayisi": len(images),
        "ek_metrikler": {
            "mAP@0.5:0.95": metrics["map50_95"],
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "degerlendirilen_sinif_sayisi": int(metrics["evaluated_classes"]),
            "etiketsiz_sinif_tahmin_sayisi": int(metrics["unlabeled_class_preds"]),
            "conf_thresh": float(args.conf_thresh),
            "iou_thresh": float(args.iou_thresh),
            "eval_conf": float(args.eval_conf),
            "throughput_fps": round(throughput_fps, 2),
            "core0_tidl_aktif": 1 if "TIDL" in pipeline.core0_backend else 0,
            "core1_tidl_aktif": 1 if "TIDL" in pipeline.core1_enh_backend else 0,
            "core0_cekirdek_sabit": 1 if "(core=" in pipeline.core0_backend else 0,
            "core1_cekirdek_sabit": 1 if "(core=" in pipeline.core1_enh_backend else 0,
            "core0_tetiklenen_ornek": core0_triggered,
            "ort_luma_ms": round(float(np.mean(stage_timings["luma_ms"])), 3),
            "ort_core0_ms": round(float(np.mean(stage_timings["core0_ms"])), 3),
            "ort_letterbox_ms": round(float(np.mean(stage_timings["letterbox_ms"])), 3),
            "ort_core1_ms": round(float(np.mean(stage_timings["core1_ms"])), 3),
            "ort_decode_nms_ms": round(float(np.mean(stage_timings["decode_nms_ms"])), 3),
        },
    }

    args.cikti_dizini.mkdir(parents=True, exist_ok=True)
    out_json = args.cikti_dizini / "sonuc.json"
    out_json.write_text(json.dumps(sonuc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[NOCTIS-O1] Wrote {out_json}", flush=True)
    print(json.dumps(sonuc, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
