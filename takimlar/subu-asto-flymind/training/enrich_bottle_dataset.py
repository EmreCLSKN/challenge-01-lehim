#!/usr/bin/env python3
"""Enrich bottle_dataset with clean single/few-bottle photos from HuggingFace + COCO non-bottle cutouts."""

from __future__ import annotations

import concurrent.futures
import json
import urllib.request
from pathlib import Path

import cv2
import numpy as np

from prepare_bottle_dataset import ANN_PATH, OUT_DIR, crop_to_16_9_with_boxes, extract_cutout, fetch_image


def fetch_json(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=15) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> None:
    manifest_path = OUT_DIR / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    pos_dir = OUT_DIR / "pos"
    neg_cut_dir = OUT_DIR / "neg_cutouts"
    neg_cut_dir.mkdir(parents=True, exist_ok=True)

    # 1. Fetch clean 1..4-bottle images from Francesco/soda-bottles via HuggingFace datasets-server
    existing_files = {e["file"] for e in manifest["pos"]}
    hf_rows = []
    for split, max_off in (("train", 1200), ("validation", 200)):
        for off in range(0, max_off, 100):
            try:
                url = f"https://datasets-server.huggingface.co/rows?dataset=Francesco/soda-bottles&config=default&split={split}&offset={off}&length=100"
                resp = fetch_json(url)
                for item in resp.get("rows", []):
                    row = item["row"]
                    bboxes = row["objects"]["bbox"]
                    w, h = row["width"], row["height"]
                    good = [b for b in bboxes if b[3] / max(h, 1) >= 0.16 and b[2] / max(w, 1) >= 0.05]
                    if 1 <= len(good) <= 4:
                        hf_rows.append((f"hf_{split}_{item['row_idx']:04d}", row["image"]["src"], good))
            except Exception:
                continue
            if len(hf_rows) >= 360:
                break
        if len(hf_rows) >= 360:
            break

    print(f"Found {len(hf_rows)} clean 1-4 bottle images on HuggingFace", flush=True)

    def proc_hf(entry):
        tag, src, good = entry
        fname = f"{tag}.jpg"
        rel = f"pos/{fname}"
        if rel in existing_files:
            return None
        img = fetch_image(src, timeout=10.0)
        if img is None:
            return None
        resized, norm_boxes = crop_to_16_9_with_boxes(img, [tuple(b) for b in good])
        if not norm_boxes:
            return None
        cv2.imwrite(str(pos_dir / fname), resized, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        return {"file": rel, "boxes": norm_boxes}

    added_hf = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=24) as pool:
        for res in pool.map(proc_hf, hf_rows):
            if res is not None:
                manifest["pos"].append(res)
                added_hf += 1

    # 2. Extract hard-negative non-bottle cutouts (cups, phones, books, bowls, remotes, vases) from COCO val2017
    coco = json.loads(ANN_PATH.read_text(encoding="utf-8"))
    cats = {c["id"]: c["name"] for c in coco["categories"]}
    bottle_id = [k for k, v in cats.items() if v == "bottle"][0]
    distractor_names = {"cup", "wine glass", "bowl", "cell phone", "book", "remote", "vase", "potted plant", "handbag", "backpack", "laptop", "mouse"}
    distractor_ids = {k for k, v in cats.items() if v in distractor_names}
    imgs = {im["id"]: im for im in coco["images"]}
    bottle_img_ids = {a["image_id"] for a in coco["annotations"] if a["category_id"] == bottle_id}

    distractor_anns: dict[int, list[dict]] = {}
    for ann in coco["annotations"]:
        if ann["category_id"] in distractor_ids and ann["image_id"] not in bottle_img_ids and not ann.get("iscrowd", 0):
            im = imgs[ann["image_id"]]
            _, _, bw, bh = ann["bbox"]
            if bh / im["height"] >= 0.14 and bw / im["width"] >= 0.05:
                distractor_anns.setdefault(ann["image_id"], []).append(ann)

    d_ids = sorted(distractor_anns.keys())[:180]
    print(f"Extracting hard-negative distractor cutouts from {len(d_ids)} COCO images...", flush=True)

    def proc_neg_cut(img_id: int):
        img = fetch_image(imgs[img_id]["coco_url"], timeout=10.0)
        if img is None:
            return 0
        saved = 0
        for idx, ann in enumerate(distractor_anns[img_id][:2]):
            # Relax upright aspect filter for general distractors
            seg = ann.get("segmentation")
            if not isinstance(seg, list) or not seg:
                continue
            h, w = img.shape[:2]
            mask = np.zeros((h, w), dtype=np.uint8)
            for poly in seg:
                if len(poly) < 6:
                    continue
                cv2.fillPoly(mask, [np.round(np.asarray(poly, dtype=np.float32).reshape(-1, 2)).astype(np.int32)], 255)
            ys, xs = np.where(mask > 0)
            if len(xs) < 400:
                continue
            x1, x2, y1, y2 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
            if x1 <= 1 or y1 <= 1 or x2 >= w - 1 or y2 >= h - 1:
                continue
            bw, bh = x2 - x1, y2 - y1
            if bw < 20 or bh < 20:
                continue
            rgba = np.dstack([img[y1:y2, x1:x2], cv2.GaussianBlur(mask[y1:y2, x1:x2], (3, 3), 0)])
            if max(bw, bh) > 150:
                sc = 150.0 / max(bw, bh)
                rgba = cv2.resize(rgba, (max(8, int(bw * sc)), max(8, int(bh * sc))), interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(neg_cut_dir / f"{img_id:012d}_{idx}.png"), rgba)
            saved += 1
        return saved

    neg_cuts = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=24) as pool:
        for c in pool.map(proc_neg_cut, d_ids):
            neg_cuts += c

    manifest["num_pos"] = len(manifest["pos"])
    manifest["num_neg_cutouts"] = neg_cuts
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Enriched! added_hf_pos={added_hf}, total_pos={len(manifest['pos'])}, neg_cutouts={neg_cuts}", flush=True)


if __name__ == "__main__":
    main()
