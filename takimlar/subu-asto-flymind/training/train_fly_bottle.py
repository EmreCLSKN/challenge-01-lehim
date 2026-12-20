#!/usr/bin/env python3
"""Train and export connectome-constrained FlyBottleConnectomeNet (COCO + real-room domain adaptation)."""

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

DATASET_DIR = ROOT / "outputs/bottle_dataset"


def load_room_backgrounds() -> list[np.ndarray]:
    """Load real frames from this workspace's CSI stereo & orange recordings as hard negatives / backgrounds."""
    bgs: list[np.ndarray] = []
    for folder in (
        "outputs/stereo_depth_samples",
        "outputs/stereo_depth_samples_v2",
        "outputs/stereo_depth_samples_far",
    ):
        for p in sorted((ROOT / folder).glob("*.npz")):
            a = np.load(p)
            bgs.append(a["left"].copy())
    for cam in ("csi0", "csi1"):
        for p in sorted((ROOT / "outputs/orange_real" / cam).glob("*.jpg")):
            im = cv2.imread(str(p))
            if im is not None:
                bgs.append(cv2.resize(im, (256, 144), interpolation=cv2.INTER_AREA))
    return bgs


def composite_bottle(bg_bgr: np.ndarray, cutout_rgba: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, list[tuple[float, float, float, float]]]:
    """Paste a real segmented bottle cutout onto a background with realistic scale, tilt, and lighting."""
    bg = cv2.resize(bg_bgr, (256, 144), interpolation=cv2.INTER_AREA).copy()
    cut = cutout_rgba.copy()
    if rng.random() < 0.5:
        cut = cut[:, ::-1].copy()

    # Target height between 24% and 78% of frame height (covers ~0.4 m to ~2.5 m)
    ch, cw = cut.shape[:2]
    target_h = int(rng.uniform(34, 112))
    aspect_jit = float(rng.uniform(0.88, 1.12))
    target_w = max(8, int(round(target_h * (cw / max(ch, 1)) * aspect_jit)))
    target_w = min(target_w, 120)
    cut = cv2.resize(cut, (target_w, target_h), interpolation=cv2.INTER_AREA)

    # Mild rotation (+/- 14 deg)
    angle = float(rng.uniform(-14.0, 14.0))
    if abs(angle) > 1.5:
        pad = int(max(target_w, target_h) * 0.25)
        cut_pad = cv2.copyMakeBorder(cut, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(0, 0, 0, 0))
        ph, pw = cut_pad.shape[:2]
        M = cv2.getRotationMatrix2D((pw / 2.0, ph / 2.0), angle, 1.0)
        rot = cv2.warpAffine(cut_pad, M, (pw, ph), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0, 0))
        ys, xs = np.where(rot[:, :, 3] > 20)
        if len(xs) > 30:
            cut = rot[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]

    fh, fw = cut.shape[:2]
    if fh >= 142 or fw >= 254:
        scale = min(138.0 / max(fh, 1), 240.0 / max(fw, 1))
        fh, fw = max(8, int(fh * scale)), max(8, int(fw * scale))
        cut = cv2.resize(cut, (fw, fh), interpolation=cv2.INTER_AREA)

    x0 = int(rng.integers(2, max(3, 256 - fw - 2)))
    y0 = int(rng.integers(2, max(3, 144 - fh - 2)))

    # Match bottle lighting slightly toward room background
    roi = bg[y0 : y0 + fh, x0 : x0 + fw].astype(np.float32)
    fg = cut[:, :, :3].astype(np.float32)
    alpha = (cut[:, :, 3:4].astype(np.float32) / 255.0)
    mask_px = alpha[:, :, 0] > 0.2
    if mask_px.any():
        bg_mean = roi.mean(axis=(0, 1), keepdims=True)
        fg_mean = fg[mask_px].mean(axis=0).reshape(1, 1, 3)
        ratio = np.clip((bg_mean + 25.0) / (fg_mean + 25.0), 0.55, 1.6)
        blend = float(rng.uniform(0.25, 0.65))
        fg = np.clip(fg * ((1.0 - blend) + blend * ratio), 0.0, 255.0)

    # Slight transparency simulation (water bottles transmit background slightly)
    if rng.random() < 0.35:
        alpha = alpha * float(rng.uniform(0.75, 0.95))

    comp = fg * alpha + roi * (1.0 - alpha)
    bg[y0 : y0 + fh, x0 : x0 + fw] = np.clip(comp, 0.0, 255.0).astype(np.uint8)
    if rng.random() < 0.3:
        bg = cv2.GaussianBlur(bg, (3, 3), 0.6)

    cx = (x0 + fw * 0.5) / 256.0
    cy = (y0 + fh * 0.5) / 144.0
    nw = fw / 256.0
    nh = fh / 144.0
    return bg, [(cx, cy, nw, nh)]


def augment_image_and_boxes(
    bgr: np.ndarray, boxes: list[tuple[float, float, float, float]], rng: np.random.Generator
) -> tuple[np.ndarray, list[tuple[float, float, float, float]]]:
    im = cv2.resize(bgr, (IN_W, IN_H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    out_boxes = list(boxes)

    # Horizontal flip
    if rng.random() < 0.5:
        im = im[:, ::-1].copy()
        out_boxes = [(1.0 - cx, cy, w, h) for cx, cy, w, h in out_boxes]

    # Photometric jitter (brightness, contrast, color channel gains, sensor noise)
    gain = rng.uniform(0.75, 1.25)
    ch_gain = rng.uniform(0.90, 1.10, size=(1, 1, 3)).astype(np.float32)
    bias = rng.uniform(-0.06, 0.06)
    im = im * gain * ch_gain + bias
    if rng.random() < 0.4:
        im = im + rng.normal(0.0, 0.018, size=im.shape).astype(np.float32)
    im = np.clip(im, 0.0, 1.0)
    rgb = im[:, :, ::-1].copy()  # BGR -> RGB
    return rgb.transpose(2, 0, 1), out_boxes


def build_targets(
    batch_boxes: list[list[tuple[float, float, float, float]]], device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    bsz = len(batch_boxes)
    hm = np.zeros((bsz, 1, MAP_H, MAP_W), dtype=np.float32)
    wh = np.zeros((bsz, 2, MAP_H, MAP_W), dtype=np.float32)
    wh_mask = np.zeros((bsz, 1, MAP_H, MAP_W), dtype=np.float32)

    yy, xx = np.meshgrid(np.arange(MAP_H, dtype=np.float32), np.arange(MAP_W, dtype=np.float32), indexing="ij")
    for b, boxes in enumerate(batch_boxes):
        for cx, cy, bw, bh in boxes:
            gx = float(np.clip(cx * MAP_W, 0.0, MAP_W - 1.001))
            gy = float(np.clip(cy * MAP_H, 0.0, MAP_H - 1.001))
            ix, iy = int(gx), int(gy)
            sigma = max(0.85, min(2.0, 0.22 * np.sqrt((bw * MAP_W) * (bh * MAP_H))))
            g = np.exp(-((xx - ix) ** 2 + (yy - iy) ** 2) / (2.0 * sigma * sigma))
            hm[b, 0] = np.maximum(hm[b, 0], g)
            wh[b, 0, iy, ix] = bw
            wh[b, 1, iy, ix] = bh
            wh_mask[b, 0, iy, ix] = 1.0

    return (
        torch.tensor(hm, device=device),
        torch.tensor(wh, device=device),
        torch.tensor(wh_mask, device=device),
    )


def centernet_focal_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    probs = torch.sigmoid(logits).clamp(1e-5, 1.0 - 1e-5)
    pos_mask = targets.eq(1.0).float()
    neg_weights = torch.pow(1.0 - targets, 4.0)

    pos_loss = -torch.log(probs) * torch.pow(1.0 - probs, 2.0) * pos_mask
    neg_loss = -torch.log(1.0 - probs) * torch.pow(probs, 2.0) * neg_weights * (1.0 - pos_mask)
    num_pos = pos_mask.sum().clamp(min=1.0)
    return (pos_loss.sum() + neg_loss.sum()) / num_pos


def decode_best(obj_logits: np.ndarray, box_wh: np.ndarray) -> tuple[float, tuple[float, float, float, float]]:
    probs = 1.0 / (1.0 + np.exp(-np.clip(obj_logits[0, 0], -20, 20)))
    idx = int(np.argmax(probs))
    iy, ix = divmod(idx, MAP_W)
    score = float(probs[iy, ix])
    cx = (ix + 0.5) / MAP_W
    cy = (iy + 0.5) / MAP_H
    bw = float(box_wh[0, 0, iy, ix])
    bh = float(box_wh[0, 1, iy, ix])
    return score, (cx, cy, bw, bh)


def box_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = a[0] - a[2] / 2, a[1] - a[3] / 2, a[0] + a[2] / 2, a[1] + a[3] / 2
    bx1, by1, bx2, by2 = b[0] - b[2] / 2, b[1] - b[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    return inter / (area_a + area_b - inter + 1e-6)


def main() -> None:
    torch.manual_seed(42)
    np.random.seed(42)
    rng = np.random.default_rng(42)

    manifest = json.loads((DATASET_DIR / "manifest.json").read_text(encoding="utf-8"))
    pos_entries = manifest["pos"]
    neg_files = manifest["neg"]

    # Deterministic 80/20 split by image ID (ensures zero cutout leakage into validation!)
    n_pos_val = max(20, int(len(pos_entries) * 0.2))
    pos_val_entries = pos_entries[-n_pos_val:]
    pos_train_entries = pos_entries[:-n_pos_val]
    val_stem_set = {Path(e["file"]).stem for e in pos_val_entries}

    n_neg_val = max(40, int(len(neg_files) * 0.2))
    neg_val_files = neg_files[-n_neg_val:]
    neg_train_files = neg_files[:-n_neg_val]

    # Preload images into RAM (all 256x144 -> tiny ~25 MB total)
    pos_train = [(cv2.imread(str(DATASET_DIR / e["file"])), e["boxes"]) for e in pos_train_entries]
    pos_val = [(cv2.imread(str(DATASET_DIR / e["file"])), e["boxes"]) for e in pos_val_entries]
    neg_train = [cv2.imread(str(DATASET_DIR / f)) for f in neg_train_files]
    neg_val = [cv2.imread(str(DATASET_DIR / f)) for f in neg_val_files]

    cutouts_train, cutouts_val = [], []
    for p in sorted((DATASET_DIR / "cutouts").glob("*.png")):
        im = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
        if im is None or im.shape[2] != 4:
            continue
        img_stem = p.stem.split("_")[0]
        if img_stem in val_stem_set:
            cutouts_val.append(im)
        else:
            cutouts_train.append(im)

    neg_cutouts_all = []
    neg_cut_dir = DATASET_DIR / "neg_cutouts"
    if neg_cut_dir.exists():
        for p in sorted(neg_cut_dir.glob("*.png")):
            im = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
            if im is not None and im.shape[2] == 4:
                neg_cutouts_all.append(im)
    n_nc_val = max(15, int(len(neg_cutouts_all) * 0.2)) if neg_cutouts_all else 0
    neg_cut_val = neg_cutouts_all[-n_nc_val:] if n_nc_val else []
    neg_cut_train = neg_cutouts_all[:-n_nc_val] if n_nc_val else []

    room_bgs = load_room_backgrounds()
    n_room_val = max(25, int(len(room_bgs) * 0.2))
    room_val = room_bgs[-n_room_val:]
    room_train = room_bgs[:-n_room_val]

    print(
        f"Data ready | pos: {len(pos_train)}/{len(pos_val)} | bottle_cuts: {len(cutouts_train)}/{len(cutouts_val)} "
        f"| distractor_cuts: {len(neg_cut_train)}/{len(neg_cut_val)} "
        f"| COCO neg: {len(neg_train)}/{len(neg_val)} | room bg: {len(room_train)}/{len(room_val)}",
        flush=True,
    )

    # Prebuild deterministic room-composite validation sets (unseen room frames + unseen cutouts)
    val_rng = np.random.default_rng(123)
    room_comp_val = []
    room_dist_neg_val = []
    for i in range(60):
        bg = room_val[i % len(room_val)]
        cut = cutouts_val[i % len(cutouts_val)] if cutouts_val else cutouts_train[i % len(cutouts_train)]
        room_comp_val.append(composite_bottle(bg, cut, val_rng))
        if neg_cut_val:
            ncut = neg_cut_val[i % len(neg_cut_val)]
            comp_neg, _ = composite_bottle(bg, ncut, val_rng)
            room_dist_neg_val.append((comp_neg, []))

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = FlyBottleConnectomeNet(channels_per_type=4).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=2e-4)
    total_steps = 2400
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=5e-5)

    def eval_split() -> dict:
        model.eval()
        def run_set(items, is_pos):
            scores, ious = [], []
            with torch.no_grad():
                for bgr, boxes in items:
                    im = cv2.resize(bgr, (IN_W, IN_H), interpolation=cv2.INTER_AREA)
                    rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB).astype(np.float32).transpose(2, 0, 1)[None] / 255.0
                    ol, bwh = model(torch.tensor(rgb, device=dev))
                    sc, pred_box = decode_best(ol.cpu().numpy(), bwh.cpu().numpy())
                    scores.append(sc)
                    if is_pos and boxes:
                        ious.append(max(box_iou(pred_box, gt) for gt in boxes))
            return np.array(scores), np.array(ious)

        s_coco_pos, iou_coco = run_set(pos_val, True)
        s_room_pos, iou_room = run_set(room_comp_val, True)
        s_coco_neg, _ = run_set([(im, []) for im in neg_val], False)
        s_room_neg, _ = run_set([(im, []) for im in room_val], False)
        s_dist_neg, _ = run_set(room_dist_neg_val, False) if room_dist_neg_val else (np.array([]), np.array([]))

        # Pick best F1 threshold on combined val (including hard distractor negatives!)
        all_pos = np.concatenate([s_coco_pos, s_room_pos])
        all_neg = np.concatenate([s_coco_neg, s_room_neg, s_dist_neg]) if len(s_dist_neg) else np.concatenate([s_coco_neg, s_room_neg])
        best_f1, best_thr = -1.0, 0.5
        for thr in np.linspace(0.30, 0.85, 23):
            tp = (all_pos >= thr).sum()
            fp = (all_neg >= thr).sum()
            fn = (all_pos < thr).sum()
            f1 = (2 * tp) / max(2 * tp + fp + fn, 1)
            if f1 > best_f1:
                best_f1, best_thr = float(f1), float(thr)

        return {
            "f1": round(best_f1, 4),
            "thr": round(best_thr, 3),
            "real_pos_recall": round(float((s_coco_pos >= best_thr).mean()), 3),
            "room_pos_recall": round(float((s_room_pos >= best_thr).mean()), 3),
            "coco_neg_fpr": round(float((s_coco_neg >= best_thr).mean()), 3),
            "room_neg_fpr": round(float((s_room_neg >= best_thr).mean()), 3),
            "room_distractor_fpr": round(float((s_dist_neg >= best_thr).mean()), 3) if len(s_dist_neg) else 0.0,
            "real_mean_iou": round(float(iou_coco.mean()), 3),
            "room_mean_iou": round(float(iou_room.mean()), 3),
        }

    best_score = -1.0
    best_state = None
    t_start = time.perf_counter()

    for step in range(total_steps):
        model.train()
        imgs_b, boxes_b = [], []
        # Batch of 32: 12 real bottle photos + 6 room+bottle + 6 room+distractor_neg + 4 COCO neg + 4 room neg
        for _ in range(12):
            bgr, boxes = pos_train[int(rng.integers(len(pos_train)))]
            x, bx = augment_image_and_boxes(bgr, boxes, rng)
            imgs_b.append(x); boxes_b.append(bx)
        for _ in range(6):
            bg = room_train[int(rng.integers(len(room_train)))] if rng.random() < 0.7 else neg_train[int(rng.integers(len(neg_train)))]
            cut = cutouts_train[int(rng.integers(len(cutouts_train)))]
            comp_bgr, bx = composite_bottle(bg, cut, rng)
            x, bx = augment_image_and_boxes(comp_bgr, bx, rng)
            imgs_b.append(x); boxes_b.append(bx)
        for _ in range(6):
            bg = room_train[int(rng.integers(len(room_train)))] if rng.random() < 0.7 else neg_train[int(rng.integers(len(neg_train)))]
            if neg_cut_train:
                ncut = neg_cut_train[int(rng.integers(len(neg_cut_train)))]
                comp_bgr, _ = composite_bottle(bg, ncut, rng)
            else:
                comp_bgr = bg
            x, _ = augment_image_and_boxes(comp_bgr, [], rng)
            imgs_b.append(x); boxes_b.append([])
        for _ in range(4):
            bgr = neg_train[int(rng.integers(len(neg_train)))]
            x, _ = augment_image_and_boxes(bgr, [], rng)
            imgs_b.append(x); boxes_b.append([])
        for _ in range(4):
            bgr = room_train[int(rng.integers(len(room_train)))]
            x, _ = augment_image_and_boxes(bgr, [], rng)
            imgs_b.append(x); boxes_b.append([])

        x_t = torch.tensor(np.stack(imgs_b), dtype=torch.float32, device=dev)
        hm_t, wh_t, wh_m = build_targets(boxes_b, dev)

        obj_logits, box_wh = model(x_t)
        loss_obj = centernet_focal_loss(obj_logits, hm_t)
        n_wh = wh_m.sum().clamp(min=1.0)
        loss_wh = (F.smooth_l1_loss(box_wh, wh_t, reduction="none") * wh_m).sum() / n_wh
        loss = loss_obj + 4.0 * loss_wh

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
        opt.step()
        sched.step()

        if (step + 1) % 300 == 0:
            ev = eval_split()
            score = ev["f1"] + 0.25 * ev["real_mean_iou"] - 0.4 * ev["room_neg_fpr"] - 0.3 * ev["room_distractor_fpr"]
            if score > best_score:
                best_score = score
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(
                f"step {step+1:4d}/{total_steps} | loss={loss.item():.3f} | F1={ev['f1']:.3f} (thr={ev['thr']:.2f}) "
                f"| real_rec={ev['real_pos_recall']:.2f} coco_fpr={ev['coco_neg_fpr']:.2f} "
                f"| room_rec={ev['room_pos_recall']:.2f} dist_fpr={ev['room_distractor_fpr']:.2f} room_fpr={ev['room_neg_fpr']:.2f}",
                flush=True,
            )

    assert best_state is not None
    model.load_state_dict(best_state)
    final_eval = eval_split()
    model.eval().cpu()

    # Verify strict connectome & Dale's Law compliance
    zleaks, dviols = [], []
    for layer in (model.retina_to_lamina, model.lamina_to_medulla, model.medulla_to_lobula):
        w = layer.effective_weight().detach()
        m4 = layer.conn_mask.expand_as(w)
        zleaks.append(float(w[m4 == 0].abs().max().item()))
        dviols.append(float(((w * layer.dale_sign) < -1e-7).float().mean().item()))

    pt_path = ROOT / "outputs/fly_bottle.pt"
    torch.save(model.state_dict(), pt_path)

    edge = FoldedFlyBottleEdge(model).eval()
    dummy = torch.rand(1, 3, IN_H, IN_W)
    with torch.no_grad():
        o1 = model(dummy)
        o2 = edge(dummy)
        fold_diff = max(float((a - b).abs().max().item()) for a, b in zip(o1, o2))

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
    ops = sorted({n.op_type for n in om.graph.node})

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
    d_np = dummy.numpy()
    for _ in range(20):
        sess.run(None, {"rgb": d_np})
    t0 = time.perf_counter()
    for _ in range(300):
        ort_out = sess.run(None, {"rgb": d_np})
    lat_ms = (time.perf_counter() - t0) * 1000.0 / 300
    ort_diff = max(float(np.abs(a.detach().numpy() - b).max()) for a, b in zip(o2, ort_out))

    report = {
        "train_time_sec": round(time.perf_counter() - t_start, 2),
        "input_hw": [IN_H, IN_W],
        "retinotopic_map_hw": [MAP_H, MAP_W],
        "edge_params": int(sum(p.numel() for p in edge.parameters())),
        "onnx_size_kb": round(onnx_path.stat().st_size / 1024.0, 2),
        "onnx_ops": ops,
        "cpu_1thread_latency_ms": round(lat_ms, 3),
        "cpu_1thread_fps": round(1000.0 / lat_ms, 1),
        "folded_max_diff": fold_diff,
        "ort_max_diff": ort_diff,
        "connectome_zero_leak_max": max(zleaks),
        "dale_law_violation_ratio": max(dviols),
        "validation": final_eval,
        "dataset": {
            "coco_pos_train": len(pos_train),
            "coco_pos_val": len(pos_val),
            "coco_cutouts_train": len(cutouts_train),
            "coco_cutouts_val": len(cutouts_val),
            "coco_neg_train": len(neg_train),
            "coco_neg_val": len(neg_val),
            "room_bg_train": len(room_train),
            "room_bg_val": len(room_val),
        },
    }
    (ROOT / "outputs/fly_bottle_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
