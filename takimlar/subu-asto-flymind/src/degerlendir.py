#!/usr/bin/env python3
"""SUBU ASTO Flymind - T3 Gemstone Challenge-01 cevrimdisi degerlendirme betigi.

model/ altindaki iki konnektom kisitli ONNX agini (FlyStereoDepthV3 ve
FlyBottleConnectomeNet) test-seti/ uzerinde internet baglantisi olmadan calistirir
ve sonuc.json dosyasini yazar.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort


def _prep_rgb(bgr: np.ndarray, w: int, h: int) -> np.ndarray:
    if bgr.shape[:2] != (h, w):
        bgr = cv2.resize(bgr, (w, h), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return rgb.transpose(2, 0, 1)[None]


def _box_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = a[0] - a[2] / 2, a[1] - a[3] / 2, a[0] + a[2] / 2, a[1] + a[3] / 2
    bx1, by1, bx2, by2 = b[0] - b[2] / 2, b[1] - b[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2
    inter = max(0.0, min(ax2, bx2) - max(ax1, bx1)) * max(0.0, min(ay2, by2) - max(ay1, by1))
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    return inter / (max(area_a + area_b - inter, 1e-12))


def _create_session(model_path: Path) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(model_path), sess_options=opts, providers=["CPUExecutionProvider"])


def evaluate_stereo(model_path: Path, test_dir: Path) -> dict:
    sess = _create_session(model_path)
    shape = sess.get_inputs()[0].shape
    ih, iw = int(shape[2]), int(shape[3])

    girdi_dir = test_dir / "girdi"
    hedef_dir = test_dir / "hedef"
    files = sorted(girdi_dir.glob("*.npz"))

    if not files:
        raise ValueError(f"Stereo girdisi yok: {girdi_dir}")
    # Warmup
    dummy = np.zeros((1, 3, ih, iw), dtype=np.float32)
    for _ in range(5):
        sess.run(None, {"left": dummy, "right": dummy})

    real_errs, syn_errs, all_preds, all_truths, lats = [], [], [], [], []
    for f in files:
        target_file = hedef_dir / f"{f.stem}.json"
        meta = json.loads(target_file.read_text(encoding="utf-8"))
        truth = float(meta["derinlik_m"])
        tip = meta.get("tip", "gercek_stereo")

        data = np.load(f)
        l_in = _prep_rgb(data["left"], iw, ih)
        r_in = _prep_rgb(data["right"], iw, ih)

        t0 = time.perf_counter()
        log_d = float(sess.run(None, {"left": l_in, "right": r_in})[0][0])
        lats.append((time.perf_counter() - t0) * 1000.0)

        pred = float(np.exp(log_d))
        err = abs(pred - truth)
        all_preds.append(pred)
        all_truths.append(truth)
        if tip == "sentetik_kalibre":
            syn_errs.append(err)
        else:
            real_errs.append(err)

    preds_arr = np.asarray(all_preds, dtype=np.float64)
    truths_arr = np.asarray(all_truths, dtype=np.float64)
    abs_errs = np.abs(preds_arr - truths_arr)
    corr = float(np.corrcoef(preds_arr, truths_arr)[0, 1]) if len(preds_arr) > 1 else 0.0

    return {
        "count": len(files),
        "mae_m": float(abs_errs.mean()) if len(abs_errs) else 0.0,
        "medae_m": float(np.median(abs_errs)) if len(abs_errs) else 0.0,
        "real_mae_m": float(np.mean(real_errs)) if real_errs else 0.0,
        "real_medae_m": float(np.median(real_errs)) if real_errs else 0.0,
        "syn_mae_m": float(np.mean(syn_errs)) if syn_errs else 0.0,
        "pearson_r": corr,
        "latencies_ms": lats,
    }


def evaluate_bottle(model_path: Path, test_dir: Path, threshold: float = 0.25) -> dict:
    sess = _create_session(model_path)
    shape = sess.get_inputs()[0].shape
    ih, iw = int(shape[2]), int(shape[3])

    img_dir = test_dir / "goruntuler"
    lbl_dir = test_dir / "etiketler"
    files = sorted(img_dir.glob("*.jpg"))

    if not files:
        raise ValueError(f"Görüntü yok: {img_dir}")
    dummy = np.zeros((1, 3, ih, iw), dtype=np.float32)
    for _ in range(5):
        sess.run(None, {"rgb": dummy})

    tp = fp = fn = 0
    image_tp = image_fp = image_fn = 0
    ious, lats = [], []
    for f in files:
        im = cv2.imread(str(f))
        if im is None:
            raise ValueError(f"Görüntü okunamadı: {f}")
        inp = _prep_rgb(im, iw, ih)
        t0 = time.perf_counter()
        obj_logits, box_wh = sess.run(None, {"rgb": inp})
        lats.append((time.perf_counter() - t0) * 1000.0)

        probs = 1.0 / (1.0 + np.exp(-np.clip(obj_logits[0, 0], -20.0, 20.0)))
        mh, mw = probs.shape
        idx = int(np.argmax(probs))
        iy, ix = divmod(idx, mw)
        score = float(probs[iy, ix])
        pred_box = (
            (ix + 0.5) / mw,
            (iy + 0.5) / mh,
            float(box_wh[0, 0, iy, ix]),
            float(box_wh[0, 1, iy, ix]),
        )

        lbl_path = lbl_dir / f"{f.stem}.txt"
        gt_boxes = []
        if not lbl_path.is_file():
            raise FileNotFoundError(lbl_path)
        for line in lbl_path.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if not parts:
                continue
            if len(parts) != 5 or parts[0] != "0":
                raise ValueError(f"Geçersiz etiket: {lbl_path}")
            gt_boxes.append(tuple(float(v) for v in parts[1:]))

        # One prediction per image. Unmatched references are false negatives.
        best_iou = max((_box_iou(pred_box, gb) for gb in gt_boxes), default=0.0)
        detected = score >= threshold
        image_tp += int(detected and bool(gt_boxes))
        image_fp += int(detected and not gt_boxes)
        image_fn += int(not detected and bool(gt_boxes))
        matched = int(detected and best_iou >= 0.5)
        tp += matched
        fp += int(detected) - matched
        fn += len(gt_boxes) - matched
        if gt_boxes:
            ious.append(best_iou)

    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = (2.0 * precision * recall) / max(precision + recall, 1e-9)
    return {
        "count": len(files),
        "presence_f1": 2 * image_tp / max(2 * image_tp + image_fp + image_fn, 1),
        "tp": tp, "fp": fp, "fn": fn,
        "f1": float(f1),
        "precision": float(precision),
        "recall": float(recall),
        "mean_iou": float(np.mean(ious)) if ious else 0.0,
        "latencies_ms": lats,
    }


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--test-seti", type=Path, default=root / "test-seti")
    p.add_argument("--sonuc", type=Path, required=True)
    p.add_argument("--stereo-model", type=Path, default=root / "model/fly_stereo_depth_v3.onnx")
    p.add_argument("--bottle-model", type=Path, default=root / "model/fly_bottle_connectome.onnx")
    args = p.parse_args()

    stereo = evaluate_stereo(args.stereo_model, args.test_seti)
    bottle = evaluate_bottle(args.bottle_model, args.test_seti)

    # The test sets are independent. Time each inference as one sample.
    st_lat = np.asarray(stereo["latencies_ms"], dtype=np.float64)
    bt_lat = np.asarray(bottle["latencies_ms"], dtype=np.float64)
    samples = np.concatenate((st_lat, bt_lat))
    mean_ms = float(samples.mean())
    p95_ms = float(np.percentile(samples, 95))
    fps = 1000.0 / max(mean_ms, 1e-6)

    sonuc = {
        "metrik_adi": "stereo_depth_mae_m",
        "metrik_degeri": round(stereo["mae_m"], 4),
        "gecikme_ort_ms": round(mean_ms, 3),
        "gecikme_p95_ms": round(p95_ms, 3),
        "ornek_sayisi": int(stereo["count"] + bottle["count"]),
        "ek_metrikler": {
            "stereo_toplam_medae_m": round(stereo["medae_m"], 4),
            "stereo_gercek_mae_m": round(stereo["real_mae_m"], 4),
            "stereo_gercek_medae_m": round(stereo["real_medae_m"], 4),
            "stereo_sentetik_mae_m": round(stereo["syn_mae_m"], 4),
            "stereo_pearson_r": round(stereo["pearson_r"], 4),
            "stereo_gecikme_ort_ms": round(float(st_lat.mean()), 3),
            "karma_cikarim_saniyede_ornek": round(fps, 1),
            "stereo_p95_ms": round(float(np.percentile(st_lat, 95)), 3),
            "sise_p95_ms": round(float(np.percentile(bt_lat, 95)), 3),
            "sise_tp": bottle["tp"], "sise_fp": bottle["fp"], "sise_fn": bottle["fn"],
            "sise_en_iyi_kutu_iou_ort": round(bottle["mean_iou"], 4),
            "sise_varlik_f1": round(bottle["presence_f1"], 4),
            "sise_coco_f1": round(bottle["f1"], 4),
            "sise_coco_precision": round(bottle["precision"], 4),
            "sise_coco_recall": round(bottle["recall"], 4),
            "sise_gecikme_ort_ms": round(float(bt_lat.mean()), 3),
        },
    }

    args.sonuc.parent.mkdir(parents=True, exist_ok=True)
    args.sonuc.write_text(json.dumps(sonuc, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(sonuc, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
