#!/usr/bin/env python3
"""Prepare real internet bottle dataset (COCO val2017 bottles + polygon cutouts + indoor negatives)."""

from __future__ import annotations

import concurrent.futures
import json
import urllib.request
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
ANN_PATH = Path("/tmp/coco_bottle/instances_val2017.json")
OUT_DIR = ROOT / "outputs/bottle_dataset"


def fetch_image(url: str, timeout: float = 10.0) -> np.ndarray | None:
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            arr = np.frombuffer(resp.read(), dtype=np.uint8)
        return cv2.imdecode(arr, cv2.IMREAD_COLOR)
    except Exception:
        return None


def crop_to_16_9_with_boxes(
    img: np.ndarray, boxes_xywh: list[tuple[float, float, float, float]]
) -> tuple[np.ndarray, list[tuple[float, float, float, float]]]:
    """Center/box-aware 16:9 crop resized to 256x144, preserving aspect ratio."""
    h, w = img.shape[:2]
    target_ar = 16.0 / 9.0
    cur_ar = w / max(h, 1)

    if cur_ar > target_ar:
        new_w = int(round(h * target_ar))
        if boxes_xywh:
            bx = boxes_xywh[0][0] + boxes_xywh[0][2] * 0.5
            x0 = int(np.clip(round(bx - new_w * 0.5), 0, max(w - new_w, 0)))
        else:
            x0 = (w - new_w) // 2
        y0, cw, ch = 0, new_w, h
    else:
        new_h = int(round(w / target_ar))
        if boxes_xywh:
            by = boxes_xywh[0][1] + boxes_xywh[0][3] * 0.5
            y0 = int(np.clip(round(by - new_h * 0.5), 0, max(h - new_h, 0)))
        else:
            y0 = (h - new_h) // 2
        x0, cw, ch = 0, w, new_h

    crop = img[y0 : y0 + ch, x0 : x0 + cw]
    resized = cv2.resize(crop, (256, 144), interpolation=cv2.INTER_AREA)

    norm_boxes = []
    for bx, by, bw, bh in boxes_xywh:
        nx1 = np.clip((bx - x0) / cw, 0.0, 1.0)
        ny1 = np.clip((by - y0) / ch, 0.0, 1.0)
        nx2 = np.clip((bx + bw - x0) / cw, 0.0, 1.0)
        ny2 = np.clip((by + bh - y0) / ch, 0.0, 1.0)
        nw, nh = nx2 - nx1, ny2 - ny1
        if nw >= 0.03 and nh >= 0.10:
            norm_boxes.append((float(0.5 * (nx1 + nx2)), float(0.5 * (ny1 + ny2)), float(nw), float(nh)))
    return resized, norm_boxes


def extract_cutout(img: np.ndarray, ann: dict) -> np.ndarray | None:
    """Extract an RGBA bottle cutout from a COCO polygon segmentation."""
    seg = ann.get("segmentation")
    if not isinstance(seg, list) or not seg:
        return None
    h, w = img.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    for poly in seg:
        if len(poly) < 6:
            continue
        pts = np.asarray(poly, dtype=np.float32).reshape(-1, 2)
        cv2.fillPoly(mask, [np.round(pts).astype(np.int32)], 255)
    ys, xs = np.where(mask > 0)
    if len(xs) < 400:
        return None
    x1, x2 = int(xs.min()), int(xs.max()) + 1
    y1, y2 = int(ys.min()), int(ys.max()) + 1
    bw, bh = x2 - x1, y2 - y1
    # Keep upright/bottle-shaped objects (height > width * 1.15)
    if bh < 35 or bw < 14 or bh < bw * 1.15:
        return None
    # Reject heavily occluded cutouts that touch image border
    if x1 <= 1 or y1 <= 1 or x2 >= w - 1 or y2 >= h - 1:
        return None
    bgr = img[y1:y2, x1:x2]
    alpha = cv2.GaussianBlur(mask[y1:y2, x1:x2], (3, 3), 0)
    rgba = np.dstack([bgr, alpha])
    # Limit max cutout height to 160px for fast on-the-fly compositing
    if bh > 160:
        scale = 160.0 / bh
        rgba = cv2.resize(rgba, (max(8, int(round(bw * scale))), 160), interpolation=cv2.INTER_AREA)
    return rgba


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pos_dir = OUT_DIR / "pos"
    neg_dir = OUT_DIR / "neg"
    cut_dir = OUT_DIR / "cutouts"
    for d in (pos_dir, neg_dir, cut_dir):
        d.mkdir(parents=True, exist_ok=True)

    data = json.loads(ANN_PATH.read_text(encoding="utf-8"))
    cats = {c["id"]: c["name"] for c in data["categories"]}
    bottle_id = [k for k, v in cats.items() if v == "bottle"][0]
    indoor_neg_names = {"person", "chair", "laptop", "cup", "keyboard", "mouse", "tv", "cell phone", "book", "dining table", "couch", "backpack", "handbag"}
    indoor_neg_ids = {k for k, v in cats.items() if v in indoor_neg_names}
    imgs = {im["id"]: im for im in data["images"]}

    all_bottle_img_ids = {a["image_id"] for a in data["annotations"] if a["category_id"] == bottle_id}
    pos_anns: dict[int, list[dict]] = {}
    indoor_candidates: set[int] = set()
    for ann in data["annotations"]:
        cid = ann["category_id"]
        img_id = ann["image_id"]
        if cid == bottle_id and not ann.get("iscrowd", 0):
            im = imgs[img_id]
            _, _, bw, bh = ann["bbox"]
            if bh / im["height"] >= 0.14 and bw / im["width"] >= 0.035:
                pos_anns.setdefault(img_id, []).append(ann)
        elif cid in indoor_neg_ids and img_id not in all_bottle_img_ids:
            indoor_candidates.add(img_id)

    rng = np.random.default_rng(42)
    pos_ids = sorted(pos_anns.keys())
    neg_ids = sorted(indoor_candidates)
    rng.shuffle(neg_ids)
    neg_ids = neg_ids[:450]

    print(f"Downloading {len(pos_ids)} COCO bottle images + {len(neg_ids)} indoor negatives...", flush=True)

    pos_meta = []
    cutout_count = 0

    def proc_pos(img_id: int):
        im_info = imgs[img_id]
        url = im_info["coco_url"]
        img = fetch_image(url)
        if img is None:
            return None
        anns = sorted(pos_anns[img_id], key=lambda a: a["area"], reverse=True)
        boxes = [tuple(a["bbox"]) for a in anns]
        resized, norm_boxes = crop_to_16_9_with_boxes(img, boxes)
        if not norm_boxes:
            return None
        fname = f"{img_id:012d}.jpg"
        cv2.imwrite(str(pos_dir / fname), resized, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        cutouts = []
        for idx, ann in enumerate(anns[:2]):
            rgba = extract_cutout(img, ann)
            if rgba is not None:
                cname = f"{img_id:012d}_{idx}.png"
                cv2.imwrite(str(cut_dir / cname), rgba)
                cutouts.append(cname)
        return {"file": f"pos/{fname}", "boxes": norm_boxes, "cutouts": cutouts}

    def proc_neg(img_id: int):
        im_info = imgs[img_id]
        img = fetch_image(im_info["coco_url"])
        if img is None:
            return None
        resized, _ = crop_to_16_9_with_boxes(img, [])
        fname = f"{img_id:012d}.jpg"
        cv2.imwrite(str(neg_dir / fname), resized, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        return f"neg/{fname}"

    with concurrent.futures.ThreadPoolExecutor(max_workers=24) as pool:
        for res in pool.map(proc_pos, pos_ids):
            if res is not None:
                cutout_count += len(res["cutouts"])
                pos_meta.append({"file": res["file"], "boxes": res["boxes"]})
        neg_files = [r for r in pool.map(proc_neg, neg_ids) if r is not None]

    manifest = {
        "source": "COCO val2017 (bottle category + indoor hard negatives)",
        "num_pos": len(pos_meta),
        "num_neg": len(neg_files),
        "num_cutouts": cutout_count,
        "pos": pos_meta,
        "neg": neg_files,
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Done! pos={len(pos_meta)}, neg={len(neg_files)}, cutouts={cutout_count}", flush=True)


if __name__ == "__main__":
    main()
