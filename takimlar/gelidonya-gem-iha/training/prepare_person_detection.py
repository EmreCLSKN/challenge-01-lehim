"""Build a local person-only COCO dataset from audited aerial sources."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import random
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps


CROP = 960
SEED = 20261218
GRAZ_ROOT = "semantic_drone_dataset/training_set/"
HF_BATCH = "Batch-1.yolov8"
CATEGORY = [{"id": 1, "name": "person", "supercategory": "person"}]


def person_boxes(xml_bytes: bytes, width: int, height: int) -> list[tuple[float, float, float, float]]:
    root = ET.fromstring(xml_bytes)
    result = []
    for obj in root.findall("object"):
        if obj.findtext("name") != "person" or obj.findtext("deleted") == "1":
            continue
        pts = [(float(p.findtext("x")), float(p.findtext("y"))) for p in obj.findall("polygon/pt")]
        if len(pts) < 2:
            raise ValueError("object has fewer than two points")
        x1 = max(0, min(x for x, _ in pts))
        y1 = max(0, min(y for _, y in pts))
        x2 = min(width, max(x for x, _ in pts))
        y2 = min(height, max(y for _, y in pts))
        if not (x2 > x1 and y2 > y1):
            raise ValueError("invalid person box")
        result.append((x1, y1, x2, y2))
    return result


def split_for_graz(image_id: int) -> str:
    # Nearby numbered images stay in one split. Reserve complete scene blocks.
    group = image_id // 30
    slot = int(hashlib.sha256(f"graz-{group}-{SEED}".encode()).hexdigest()[:8], 16) % 10
    return "test" if slot == 0 else "val" if slot == 1 else "train"


def add_image(coco: dict, path: Path, boxes: list[tuple[float, float, float, float]], source: str, group: str) -> None:
    with Image.open(path) as image:
        width, height = image.size
        image.verify()
    image_id = len(coco["images"]) + 1
    coco["images"].append({
        "id": image_id, "file_name": path.name, "width": width, "height": height,
        "source": source, "group": group,
    })
    for x1, y1, x2, y2 in boxes:
        if x1 < 0 or y1 < 0 or x2 > width or y2 > height or x2 <= x1 or y2 <= y1:
            raise ValueError(f"bad box in {path}")
        coco["annotations"].append({
            "id": len(coco["annotations"]) + 1,
            "image_id": image_id,
            "category_id": 1,
            "bbox": [round(x1, 2), round(y1, 2), round(x2-x1, 2), round(y2-y1, 2)],
            "area": round((x2-x1)*(y2-y1), 2),
            "iscrowd": 0,
        })


def save_crop(image: Image.Image, src_boxes: list[tuple[float, float, float, float]],
              center: tuple[float, float], output: Path,
              crop_size: int = CROP) -> list[tuple[float, float, float, float]]:
    width, height = image.size
    crop_size = min(crop_size, width, height)
    left = max(0, min(round(center[0] - crop_size/2), width-crop_size))
    top = max(0, min(round(center[1] - crop_size/2), height-crop_size))
    crop = image.crop((left, top, left+crop_size, top+crop_size))
    if crop_size != CROP:
        crop = crop.resize((CROP, CROP), Image.Resampling.BILINEAR)
    scale = CROP / crop_size
    visible = []
    for x1, y1, x2, y2 in src_boxes:
        a, b = max(x1, left), max(y1, top)
        c, d = min(x2, left+crop_size), min(y2, top+crop_size)
        if c <= a or d <= b:
            continue
        if (c-a)*(d-b) < 0.5*(x2-x1)*(y2-y1):
            continue
        visible.append(((a-left)*scale, (b-top)*scale, (c-left)*scale, (d-top)*scale))
    output.parent.mkdir(parents=True, exist_ok=True)
    crop.save(output, quality=90, subsampling=0)
    return visible


def build(graz_zip: Path, hf_root: Path, output: Path) -> None:
    if output.exists() and any(output.iterdir()):
        raise SystemExit(f"Output already contains files: {output}")
    random.seed(SEED)
    coco = {split: {"info": {"description": "Low-altitude aerial person detection", "version": "1.0"},
                    "licenses": [], "images": [], "annotations": [], "categories": CATEGORY}
            for split in ("train", "val", "test")}
    stats = Counter()
    source_manifest = []
    review_candidates = []

    with zipfile.ZipFile(graz_zip) as archive:
        image_names = sorted(x for x in archive.namelist() if x.startswith(GRAZ_ROOT+"images/") and x.endswith(".jpg"))
        if len(image_names) != 400:
            raise ValueError(f"Expected 400 Graz images; found {len(image_names)}")
        for index, name in enumerate(image_names, 1):
            stem = Path(name).stem
            xml_name = GRAZ_ROOT + f"gt/bounding_box/label_me_xml/{stem}.xml"
            if xml_name not in archive.namelist():
                raise ValueError(f"Missing person XML: {stem}")
            image_bytes = archive.read(name)
            with Image.open(io.BytesIO(image_bytes)) as raw:
                image = raw.convert("RGB")
            boxes = person_boxes(archive.read(xml_name), *image.size)
            split = split_for_graz(int(stem))
            group = f"graz-{int(stem)//30}"
            stats[f"graz_{split}_original"] += 1
            stats["graz_person_boxes"] += len(boxes)
            centers = [((x1+x2)/2, (y1+y2)/2) for x1, y1, x2, y2 in boxes]
            used_centers = []
            for cx, cy in centers:
                if any(abs(cx-ux) < CROP/3 and abs(cy-uy) < CROP/3 for ux, uy in used_centers):
                    continue
                used_centers.append((cx, cy))
                path = output / split / f"graz_{stem}_p{len(used_centers):02d}.jpg"
                target_box = next(box for box in boxes if (box[0]+box[2])/2 == cx and (box[1]+box[3])/2 == cy)
                crop_size = max(CROP, round(max(target_box[2]-target_box[0], target_box[3]-target_box[1])*1.25))
                visible = save_crop(image, boxes, (cx, cy), path, crop_size)
                if not visible:
                    raise ValueError(f"Crop lost its target: {path}")
                add_image(coco[split], path, visible, "graz", group)
                if len(review_candidates) < 40 and index % 7 == 0:
                    review_candidates.append((path, visible))
            # One clean background crop per source image, only where no box overlaps.
            positions = [(CROP/2, CROP/2), (image.width-CROP/2, CROP/2),
                         (CROP/2, image.height-CROP/2), (image.width-CROP/2, image.height-CROP/2),
                         (image.width/2, image.height/2)]
            random.shuffle(positions)
            for cx, cy in positions:
                left = max(0, min(round(cx-CROP/2), image.width-CROP))
                top = max(0, min(round(cy-CROP/2), image.height-CROP))
                if any(x2 > left and x1 < left+CROP and y2 > top and y1 < top+CROP for x1,y1,x2,y2 in boxes):
                    continue
                path = output / split / f"graz_{stem}_negative.jpg"
                save_crop(image, [], (cx, cy), path)
                add_image(coco[split], path, [], "graz", group)
                stats["graz_negative_tiles"] += 1
                break
            source_manifest.append({"source": "graz", "original": stem, "split": split, "boxes": len(boxes)})
            if index % 50 == 0:
                print(f"Graz processed {index}/400", flush=True)

    # Batch 1 is the only DJI Mini subset close to downward view in the visual audit.
    # It is a short video of one site: thin every four supplied frames and train only.
    batch = hf_root / "Detection" / HF_BATCH
    hf_images = sorted(batch.rglob("*.jpg"))
    if len(hf_images) < 100:
        raise ValueError(f"Incomplete DJI Mini batch: {len(hf_images)} images")
    for image_path in hf_images[::4]:
        label_path = image_path.parent.parent / "labels" / (image_path.stem + ".txt")
        if not label_path.is_file():
            raise ValueError(f"Missing DJI Mini label: {image_path}")
        with Image.open(image_path) as source:
            image = source.convert("RGB")
        width, height = image.size
        boxes = []
        for line in label_path.read_text().splitlines():
            parts = line.split()
            if len(parts) != 5 or parts[0] != "0":
                raise ValueError(f"Bad DJI Mini annotation: {label_path}: {line}")
            cx, cy, bw, bh = map(float, parts[1:])
            if not (0 <= cx <= 1 and 0 <= cy <= 1 and 0 < bw <= 1 and 0 < bh <= 1):
                raise ValueError(f"Out-of-range DJI Mini annotation: {label_path}")
            x1, y1, x2, y2 = (cx-bw/2)*width, (cy-bh/2)*height, (cx+bw/2)*width, (cy+bh/2)*height
            boxes.append((max(0,x1),max(0,y1),min(width,x2),min(height,y2)))
        destination = output / "train" / f"mini_{image_path.stem}.jpg"
        destination.parent.mkdir(parents=True, exist_ok=True)
        image.save(destination, quality=95, subsampling=0)
        add_image(coco["train"], destination, boxes, "mini_batch1", "mini-batch1")
        source_manifest.append({"source": "mini_batch1", "original": image_path.name, "split": "train", "boxes": len(boxes)})
        stats["mini_selected"] += 1

    for split, dataset in coco.items():
        if not dataset["images"] or not dataset["annotations"]:
            raise ValueError(f"Empty split: {split}")
        ann_path = output / "annotations" / f"instances_{split}.json"
        ann_path.parent.mkdir(parents=True, exist_ok=True)
        ann_path.write_text(json.dumps(dataset, separators=(",", ":")), encoding="utf-8")
        stats[f"{split}_images"] = len(dataset["images"])
        stats[f"{split}_boxes"] = len(dataset["annotations"])
    (output / "source_manifest.json").write_text(json.dumps(source_manifest, indent=2), encoding="utf-8")
    (output / "quality_report.json").write_text(json.dumps(dict(stats), indent=2), encoding="utf-8")
    print(json.dumps(dict(stats), indent=2), flush=True)

    # The review sheet is generated from actual training tiles with source boxes.
    selected = review_candidates[:20]
    sheet = Image.new("RGB", (4*320, ((len(selected)+3)//4)*340), "white")
    draw = ImageDraw.Draw(sheet)
    for index, (path, boxes) in enumerate(selected):
        x, y = (index%4)*320, (index//4)*340
        with Image.open(path) as img:
            preview = ImageOps.contain(img.convert("RGB"), (300,300))
            painter = ImageDraw.Draw(preview)
            scale = preview.width / img.width
            for x1,y1,x2,y2 in boxes:
                painter.rectangle((x1*scale,y1*scale,x2*scale,y2*scale),outline="red",width=3)
        sheet.paste(preview,(x,y))
        draw.text((x,y+302),path.name,fill="black")
    sheet.save(output / "review_sheet.jpg", quality=85)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--graz-zip", type=Path, required=True)
    parser.add_argument("--hf-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    build(args.graz_zip, args.hf_root, args.output)
