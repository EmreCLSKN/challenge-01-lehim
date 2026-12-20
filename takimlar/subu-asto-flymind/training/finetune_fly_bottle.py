#!/usr/bin/env python3
"""Fine-tune connectome-constrained FlyBottleConnectomeNet on verified real camera bottle frames."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from fly_bottle_net import FlyBottleConnectomeNet, FoldedFlyBottleEdge, IN_H, IN_W, MAP_H, MAP_W
from train_fly_bottle import (
    DATASET_DIR,
    augment_image_and_boxes,
    box_iou,
    build_targets,
    centernet_focal_loss,
    composite_bottle,
    decode_best,
    load_room_backgrounds,
)


def erase_box_with_bg(im: np.ndarray, bg: np.ndarray, box_xywh: list[int]) -> np.ndarray:
    """Create a hard negative with the exact same person/room by replacing only the bottle with clean bg."""
    out = im.copy()
    x, y, w, h = box_xywh
    x1 = max(0, x - 4)
    y1 = max(0, y - 4)
    x2 = min(im.shape[1], x + w + 4)
    y2 = min(im.shape[0], y + h + 4)
    mask = np.zeros((im.shape[0], im.shape[1]), dtype=np.float32)
    mask[y1:y2, x1:x2] = 1.0
    mask = cv2.GaussianBlur(mask, (9, 9), 0)[:, :, None]
    out = np.clip(bg.astype(np.float32) * mask + out.astype(np.float32) * (1.0 - mask), 0, 255).astype(np.uint8)
    return out


def random_crop_scale_bottle(
    bgr: np.ndarray,
    boxes: list[tuple[float, float, float, float]],
    rng: np.random.Generator,
) -> tuple[np.ndarray, list[tuple[float, float, float, float]]]:
    """Mild random crop/zoom + translation so the bottle appears at all positions and scales."""
    h, w = bgr.shape[:2]
    if not boxes or rng.random() < 0.30:
        return bgr, boxes
    scale = float(rng.uniform(0.75, 1.0))
    cw, ch = int(round(w * scale)), int(round(h * scale))
    cx, cy, bw, bh = boxes[0]
    # Keep bottle center inside crop
    min_x = max(0, int(round((cx + bw * 0.3) * w - cw)))
    max_x = min(w - cw, int(round((cx - bw * 0.3) * w)))
    min_y = max(0, int(round((cy + bh * 0.3) * h - ch)))
    max_y = min(h - ch, int(round((cy - bh * 0.3) * h)))
    if min_x > max_x or min_y > max_y:
        return bgr, boxes
    x0 = int(rng.integers(min_x, max_x + 1))
    y0 = int(rng.integers(min_y, max_y + 1))
    crop = cv2.resize(bgr[y0 : y0 + ch, x0 : x0 + cw], (w, h), interpolation=cv2.INTER_AREA)

    new_boxes = []
    for bx, by, b_w, b_h in boxes:
        x1 = np.clip(((bx - b_w * 0.5) * w - x0) / cw, 0.0, 1.0)
        y1 = np.clip(((by - b_h * 0.5) * h - y0) / ch, 0.0, 1.0)
        x2 = np.clip(((bx + b_w * 0.5) * w - x0) / cw, 0.0, 1.0)
        y2 = np.clip(((by + b_h * 0.5) * h - y0) / ch, 0.0, 1.0)
        nw, nh = float(x2 - x1), float(y2 - y1)
        if nw >= 0.03 and nh >= 0.08:
            new_boxes.append((float(0.5 * (x1 + x2)), float(0.5 * (y1 + y2)), nw, nh))
    return crop, new_boxes


def main() -> None:
    torch.manual_seed(77)
    np.random.seed(77)
    rng = np.random.default_rng(77)

    # 1. Load verified real bottle recording (60 frames)
    real_labels = json.loads((ROOT / "outputs/bottle_real_labels.json").read_text(encoding="utf-8"))
    real_imgs = [np.load(item["file"])["left"].copy() for item in real_labels]
    bg_median = cv2.imread(str(ROOT / "outputs/bottle_real_bg.png"))

    # Chronological split: frames 0..45 for training, frames 46..59 (13 pos + 1 neg) for unseen holdout!
    # Also include 25..31 (far left bottle) in train, and hold out 20..25? Better: strict chronological 0..44 train, 45..59 holdout!
    real_pos_train, real_pos_val = [], []
    real_neg_train, real_neg_val = [], []

    for item, im in zip(real_labels, real_imgs):
        idx = int(item["index"])
        box = item["box_xywh"]
        is_val = idx >= 45
        if box is not None:
            x, y, w, h = box
            norm_box = [(x + w * 0.5) / 256.0, (y + h * 0.5) / 144.0, w / 256.0, h / 144.0]
            if is_val:
                real_pos_val.append((im, [tuple(norm_box)]))
            else:
                real_pos_train.append((im, [tuple(norm_box)]))
                # Synthesize hard negative (same person & room, bottle erased!)
                real_neg_train.append(erase_box_with_bg(im, bg_median, box))
        else:
            if is_val:
                real_neg_val.append(im)
            else:
                real_neg_train.append(im)

    # Add synthetic hard negatives of the val frames (bottle erased) to strictly test face-without-bottle FPR!
    for item, im in zip(real_labels[45:], real_imgs[45:]):
        if item["box_xywh"] is not None:
            real_neg_val.append(erase_box_with_bg(im, bg_median, item["box_xywh"]))

    # 2. Load COCO & room datasets for regularization so general bottle shape is retained
    manifest = json.loads((DATASET_DIR / "manifest.json").read_text(encoding="utf-8"))
    coco_pos = [(cv2.imread(str(DATASET_DIR / e["file"])), e["boxes"]) for e in manifest["pos"][:-36]]
    coco_neg = [cv2.imread(str(DATASET_DIR / f)) for f in manifest["neg"][:-90]]
    neg_cuts = [
        cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
        for p in sorted((DATASET_DIR / "neg_cutouts").glob("*.png"))
    ]
    neg_cuts = [im for im in neg_cuts if im is not None and im.shape[2] == 4]
    room_bgs = load_room_backgrounds()
    room_val = room_bgs[-50:]
    room_train = room_bgs[:-50]

    print(
        f"Real train pos={len(real_pos_train)}, real train hard-neg={len(real_neg_train)} | "
        f"Real val pos={len(real_pos_val)}, real val hard-neg={len(real_neg_val)}, room_val_neg={len(room_val)}",
        flush=True,
    )

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = FlyBottleConnectomeNet(channels_per_type=4).to(dev)
    pretrained_pt = ROOT / "outputs/fly_bottle.pt"
    if pretrained_pt.exists():
        model.load_state_dict(torch.load(pretrained_pt, map_location=dev, weights_only=True))
        print(f"Loaded base weights from {pretrained_pt.name}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=6e-4, weight_decay=2e-4)
    total_steps = 1200
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=3e-5)

    def evaluate() -> dict:
        model.eval()

        def run_items(items, has_boxes):
            scores, ious = [], []
            with torch.no_grad():
                for bgr, boxes in items:
                    im = cv2.resize(bgr, (IN_W, IN_H), interpolation=cv2.INTER_AREA)
                    rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB).astype(np.float32).transpose(2, 0, 1)[None] / 255.0
                    ol, bwh = model(torch.tensor(rgb, device=dev))
                    sc, pbox = decode_best(ol.cpu().numpy(), bwh.cpu().numpy())
                    scores.append(sc)
                    if has_boxes and boxes:
                        ious.append(max(box_iou(pbox, gt) for gt in boxes))
            return np.array(scores), np.array(ious)

        s_pos, ious = run_items(real_pos_val, True)
        s_hneg, _ = run_items([(im, []) for im in real_neg_val], False)
        s_rneg, _ = run_items([(im, []) for im in room_val], False)

        all_neg = np.concatenate([s_hneg, s_rneg])
        best_f1, best_thr = -1.0, 0.5
        for thr in np.linspace(0.30, 0.85, 23):
            tp = (s_pos >= thr).sum()
            fp = (all_neg >= thr).sum()
            fn = (s_pos < thr).sum()
            f1 = (2 * tp) / max(2 * tp + fp + fn, 1)
            if f1 > best_f1:
                best_f1, best_thr = float(f1), float(thr)

        return {
            "f1": round(best_f1, 4),
            "thr": round(best_thr, 3),
            "real_holdout_recall": round(float((s_pos >= best_thr).mean()), 3),
            "real_holdout_iou": round(float(ious.mean()), 3),
            "real_holdout_pos_mean_score": round(float(s_pos.mean()), 3),
            "face_hard_neg_fpr": round(float((s_hneg >= best_thr).mean()), 3),
            "room_neg_fpr": round(float((s_rneg >= best_thr).mean()), 3),
            "face_hard_neg_max_score": round(float(s_hneg.max()), 3),
            "room_neg_max_score": round(float(s_rneg.max()), 3),
        }

    best_metric = -1.0
    best_state = None
    t0 = time.perf_counter()

    for step in range(total_steps):
        model.train()
        imgs_b, boxes_b = [], []

        # Batch of 32:
        # 12 real bottle frames (with crop/scale/flip/photometric jitter)
        # 4 COCO real bottles (generalization)
        # 6 person-without-bottle hard negatives (prevents face=bottle shortcut!)
        # 5 empty room negatives
        # 5 room + COCO non-bottle distractor negatives (cups, phones, books, etc.)
        for _ in range(12):
            bgr, boxes = real_pos_train[int(rng.integers(len(real_pos_train)))]
            bgr2, boxes2 = random_crop_scale_bottle(bgr, boxes, rng)
            x, bx = augment_image_and_boxes(bgr2, boxes2, rng)
            imgs_b.append(x); boxes_b.append(bx)
        for _ in range(4):
            bgr, boxes = coco_pos[int(rng.integers(len(coco_pos)))]
            x, bx = augment_image_and_boxes(bgr, boxes, rng)
            imgs_b.append(x); boxes_b.append(bx)
        for _ in range(6):
            bgr = real_neg_train[int(rng.integers(len(real_neg_train)))]
            x, _ = augment_image_and_boxes(bgr, [], rng)
            imgs_b.append(x); boxes_b.append([])
        for _ in range(5):
            bgr = room_train[int(rng.integers(len(room_train)))] if rng.random() < 0.7 else coco_neg[int(rng.integers(len(coco_neg)))]
            x, _ = augment_image_and_boxes(bgr, [], rng)
            imgs_b.append(x); boxes_b.append([])
        for _ in range(5):
            bg = room_train[int(rng.integers(len(room_train)))]
            nc = neg_cuts[int(rng.integers(len(neg_cuts)))]
            comp, _ = composite_bottle(bg, nc, rng)
            x, _ = augment_image_and_boxes(comp, [], rng)
            imgs_b.append(x); boxes_b.append([])

        x_t = torch.tensor(np.stack(imgs_b), dtype=torch.float32, device=dev)
        hm_t, wh_t, wh_m = build_targets(boxes_b, dev)
        obj_logits, box_wh = model(x_t)

        loss_obj = centernet_focal_loss(obj_logits, hm_t)
        n_wh = wh_m.sum().clamp(min=1.0)
        loss_wh = (F.smooth_l1_loss(box_wh, wh_t, reduction="none") * wh_m).sum() / n_wh
        loss = loss_obj + 5.0 * loss_wh

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
        opt.step()
        sched.step()

        if (step + 1) % 200 == 0:
            ev = evaluate()
            score = ev["f1"] + 0.35 * ev["real_holdout_iou"] - 0.5 * ev["face_hard_neg_fpr"] - 0.5 * ev["room_neg_fpr"]
            if score > best_metric:
                best_metric = score
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(
                f"step {step+1:4d}/{total_steps} | loss={loss.item():.3f} | F1={ev['f1']:.3f} (thr={ev['thr']:.2f}) "
                f"| holdout_rec={ev['real_holdout_recall']:.2f} IoU={ev['real_holdout_iou']:.2f} "
                f"| face_fpr={ev['face_hard_neg_fpr']:.2f} room_fpr={ev['room_neg_fpr']:.2f}",
                flush=True,
            )

    assert best_state is not None
    model.load_state_dict(best_state)
    final_ev = evaluate()
    model.eval().cpu()

    # Verify strict connectome & Dale's Law preservation
    zleaks, dviols = [], []
    for layer in (model.retina_to_lamina, model.lamina_to_medulla, model.medulla_to_lobula):
        w = layer.effective_weight().detach()
        m4 = layer.conn_mask.expand_as(w)
        zleaks.append(float(w[m4 == 0].abs().max().item()))
        dviols.append(float(((w * layer.dale_sign) < -1e-7).float().mean().item()))

    torch.save(model.state_dict(), ROOT / "outputs/fly_bottle.pt")
    edge = FoldedFlyBottleEdge(model).eval()
    dummy = torch.rand(1, 3, IN_H, IN_W)
    with torch.no_grad():
        fold_diff = max(float((a - b).abs().max().item()) for a, b in zip(model(dummy), edge(dummy)))

    onnx_path = ROOT / "exports/fly_bottle_connectome.onnx"
    torch.onnx.export(
        edge,
        dummy,
        str(onnx_path),
        input_names=["rgb"],
        output_names=["obj_logits", "box_wh"],
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    om = onnx.load(str(onnx_path))
    onnx.checker.check_model(om)

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
    d_np = dummy.numpy()
    for _ in range(20):
        sess.run(None, {"rgb": d_np})
    t_b = time.perf_counter()
    for _ in range(300):
        sess.run(None, {"rgb": d_np})
    lat_ms = (time.perf_counter() - t_b) * 1000.0 / 300

    report = {
        "train_time_sec": round(time.perf_counter() - t0, 2),
        "input_hw": [IN_H, IN_W],
        "edge_params": int(sum(p.numel() for p in edge.parameters())),
        "onnx_size_kb": round(onnx_path.stat().st_size / 1024.0, 2),
        "cpu_1thread_latency_ms": round(lat_ms, 3),
        "cpu_1thread_fps": round(1000.0 / lat_ms, 1),
        "folded_max_diff": fold_diff,
        "connectome_zero_leak_max": max(zleaks),
        "dale_law_violation_ratio": max(dviols),
        "validation": final_ev,
    }
    (ROOT / "outputs/fly_bottle_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
