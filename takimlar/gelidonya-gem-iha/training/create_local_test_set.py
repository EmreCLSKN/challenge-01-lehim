"""Create local, unlabelled test images from the user's TU Graz source archive.

The source license forbids redistribution of original or modified images.
Generated images and labels must stay local.
"""

from __future__ import annotations

import argparse
import io
import random
import zipfile
from collections import defaultdict
from pathlib import Path

from PIL import Image

from prepare_person_detection import CROP, GRAZ_ROOT, person_boxes, save_crop, split_for_graz


def candidates(archive: zipfile.ZipFile):
    positives = defaultdict(list)
    negatives = []
    names = sorted(n for n in archive.namelist()
                   if n.startswith(GRAZ_ROOT + "images/") and n.endswith(".jpg"))
    for name in names:
        stem = Path(name).stem
        split = split_for_graz(int(stem))
        if split not in {"train", "test"}:
            continue
        xml = GRAZ_ROOT + f"gt/bounding_box/label_me_xml/{stem}.xml"
        boxes = person_boxes(archive.read(xml), 6000, 4000)
        used = []
        for box in boxes:
            cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
            if any(abs(cx - x) < CROP / 3 and abs(cy - y) < CROP / 3 for x, y in used):
                continue
            used.append((cx, cy))
            size = max(CROP, round(max(box[2] - box[0], box[3] - box[1]) * 1.25))
            positives[split].append((name, boxes, (cx, cy), size, len(used)))
        if split == "test":
            positions = [(CROP / 2, CROP / 2), (6000 - CROP / 2, CROP / 2),
                         (CROP / 2, 4000 - CROP / 2), (6000 - CROP / 2, 4000 - CROP / 2),
                         (3000, 2000)]
            random.Random(int(stem)).shuffle(positions)
            for cx, cy in positions:
                left = max(0, min(round(cx - CROP / 2), 6000 - CROP))
                top = max(0, min(round(cy - CROP / 2), 4000 - CROP))
                if any(x2 > left and x1 < left + CROP and y2 > top and y1 < top + CROP
                       for x1, y1, x2, y2 in boxes):
                    continue
                negatives.append((name, boxes, (cx, cy), CROP, 0))
                break
    return positives, negatives


def spread(items, count):
    """Take one crop from each original frame before taking another."""
    by_frame = defaultdict(list)
    for item in items:
        by_frame[item[0]].append(item)
    result = []
    frames = sorted(by_frame)
    round_number = 0
    while len(result) < count:
        added = False
        for frame in frames:
            if len(by_frame[frame]) > round_number:
                result.append(by_frame[frame][round_number])
                added = True
                if len(result) == count:
                    break
        if not added:
            raise ValueError(f"Only {len(result)} candidates, need {count}")
        round_number += 1
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    images = args.output / "goruntuler"
    if images.exists() and any(images.iterdir()):
        raise SystemExit(f"Output already contains images: {images}")
    with zipfile.ZipFile(args.archive) as archive:
        positives, negatives = candidates(archive)
        selected = ([("test", x) for x in spread(positives["test"], 55)]
                    + [("train", x) for x in spread(positives["train"], 5)]
                    + [("negative", x) for x in spread(negatives, 20)])
        images.mkdir(parents=True, exist_ok=True)
        for index, (kind, item) in enumerate(selected, 1):
            source, boxes, center, size, ordinal = item
            with Image.open(io.BytesIO(archive.read(source))) as raw:
                image = raw.convert("RGB")
            if image.size != (6000, 4000):
                raise ValueError(f"Unexpected source dimensions: {source}: {image.size}")
            stem = Path(source).stem
            filename = f"graz_{stem}_p{ordinal:02d}.jpg" if kind != "negative" else f"graz_{stem}_negative.jpg"
            output_image = images / filename
            visible = save_crop(image, boxes if kind != "negative" else [], center, output_image, size)
            if kind != "negative" and not visible:
                raise ValueError(f"Positive crop has no person: {filename}")
            if index % 10 == 0:
                print(f"Created {index}/{len(selected)}", flush=True)
    print(f"Done: {len(selected)} images; 60 with person, 20 without", flush=True)


if __name__ == "__main__":
    main()
