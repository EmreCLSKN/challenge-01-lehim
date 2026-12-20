"""Check the prepared COCO images, labels, and split separation."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image


def dhash(path: Path) -> int:
    with Image.open(path) as image:
        gray = image.convert("L").resize((9, 8), Image.Resampling.BILINEAR)
        pixels = list(gray.getdata())
    result = 0
    for row in range(8):
        for col in range(8):
            result = (result << 1) | (pixels[row*9+col] > pixels[row*9+col+1])
    return result


def main(root: Path) -> None:
    errors = []
    hashes = defaultdict(set)
    groups = defaultdict(set)
    visual_hashes = []
    counts = Counter()
    for split in ("train", "val", "test"):
        dataset = json.loads((root / "annotations" / f"instances_{split}.json").read_text())
        if dataset["categories"] != [{"id": 1, "name": "person", "supercategory": "person"}]:
            errors.append(f"Unexpected categories in {split}")
        images = {im["id"]: im for im in dataset["images"]}
        if len(images) != len(dataset["images"]):
            errors.append(f"Duplicate image id in {split}")
        for ann in dataset["annotations"]:
            im = images.get(ann["image_id"])
            if im is None or ann["category_id"] != 1:
                errors.append(f"Bad reference in {split}: {ann['id']}")
                continue
            x,y,w,h = ann["bbox"]
            if not (0 <= x < im["width"] and 0 <= y < im["height"] and
                    w > 0 and h > 0 and x+w <= im["width"]+0.01 and y+h <= im["height"]+0.01):
                errors.append(f"Bad box in {split}: {ann['id']}")
        for im in images.values():
            path = root / split / im["file_name"]
            if not path.is_file():
                errors.append(f"Missing image: {path}")
                continue
            try:
                with Image.open(path) as image:
                    if image.size != (im["width"], im["height"]):
                        errors.append(f"Size mismatch: {path}")
                    image.verify()
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                hashes[digest].add(split)
                visual_hashes.append((split, path.name, dhash(path)))
                groups[im["group"]].add(split)
            except Exception as error:
                errors.append(f"Unreadable image: {path}: {error}")
        counts[f"{split}_images"] = len(images)
        counts[f"{split}_boxes"] = len(dataset["annotations"])
        counts[f"{split}_negative_images"] = len(images) - len({a["image_id"] for a in dataset["annotations"]})
    exact_leaks = sum(len(splits) > 1 for splits in hashes.values())
    group_leaks = sum(len(splits) > 1 for splits in groups.values())
    if exact_leaks:
        errors.append(f"Exact image leaks across splits: {exact_leaks}")
    if group_leaks:
        errors.append(f"Source group leaks across splits: {group_leaks}")
    # This is a warning: dHash can collide on visually simple road/grass crops.
    near_pairs = []
    for i, (split_a, name_a, hash_a) in enumerate(visual_hashes):
        for split_b, name_b, hash_b in visual_hashes[i+1:]:
            if split_a != split_b and (hash_a ^ hash_b).bit_count() <= 4:
                if len(near_pairs) < 30:
                    near_pairs.append([split_a, name_a, split_b, name_b])
    report = {"counts": dict(counts), "exact_cross_split_duplicates": exact_leaks,
              "source_group_leaks": group_leaks, "near_hash_pairs_sample": near_pairs,
              "errors": errors}
    (root / "audit_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    main(parser.parse_args().root)
