"""Prepare ExDark YOLO dataset (raw or Core-0 enhanced) and PII-safe official test-seti/."""

from __future__ import annotations

import argparse
import csv
import re
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

TEAM_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = TEAM_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

EXDARK_CLASSES = [
    "Bicycle",
    "Boat",
    "Bottle",
    "Bus",
    "Car",
    "Cat",
    "Chair",
    "Cup",
    "Dog",
    "Motorbike",
    "People",
    "Table",
]
CLASS_TO_ID = {name.lower(): idx for idx, name in enumerate(EXDARK_CLASSES)}
SPLIT_CODE_TO_NAME = {"1": "train", "2": "val", "3": "test"}


def load_official_splits(split_file: Path) -> tuple[dict[str, str], dict[str, str]]:
    """Parse official ExDark imageclasslist.txt into filename->split and stem->split dicts."""
    by_name: dict[str, str] = {}
    by_stem: dict[str, str] = {}
    with open(split_file, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            line = line.strip()
            if not line or (idx == 0 and line.lower().startswith("name")):
                continue
            parts = line.split()
            if len(parts) < 5:
                continue
            fname, split_code = parts[0], parts[4]
            split_name = SPLIT_CODE_TO_NAME.get(split_code)
            if split_name:
                by_name[fname] = split_name
                by_stem[Path(fname).stem] = split_name
    return by_name, by_stem


def load_annotations(metadata_csv: Path) -> dict[str, list[tuple[int, float, float, float, float]]]:
    """Read ExDark metadata.csv using string class names -> normalized YOLO (cls, cx, cy, w, h)."""
    annos: dict[str, list[tuple[int, float, float, float, float]]] = defaultdict(list)
    with open(metadata_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            fname = row["file_name"].strip()
            cls_name = row["class"].strip().lower()
            if cls_name not in CLASS_TO_ID:
                continue
            cls_id = CLASS_TO_ID[cls_name]
            x = float(row["x"])
            y = float(row["y"])
            w = float(row["w"])
            h = float(row["h"])
            img_w = max(float(row["img_w"]), 1.0)
            img_h = max(float(row["img_h"]), 1.0)

            x1 = max(0.0, min(img_w, x))
            y1 = max(0.0, min(img_h, y))
            x2 = max(0.0, min(img_w, x + w))
            y2 = max(0.0, min(img_h, y + h))
            bw = max(0.0, x2 - x1)
            bh = max(0.0, y2 - y1)
            if bw <= 1.0 or bh <= 1.0:
                continue
            cx = (x1 + bw * 0.5) / img_w
            cy = (y1 + bh * 0.5) / img_h
            annos[fname].append((cls_id, cx, cy, bw / img_w, bh / img_h))
    return annos


class RetinexEnhancer:
    """Optional Core-0 (KarakulakRetinexNet) batch/single-image preprocessor for ExDark ablation."""

    def __init__(self, ckpt_path: Path, height: int = 384, width: int = 512) -> None:
        import torch
        from karakulak_retinex import KarakulakRetinexNet

        self.torch = torch
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.h = height
        self.w = width
        self.model = KarakulakRetinexNet().to(self.device).eval()
        ckpt = torch.load(str(ckpt_path), map_location=self.device, weights_only=True)
        state = ckpt["model_state"] if isinstance(ckpt, dict) and "model_state" in ckpt else ckpt
        self.model.load_state_dict(state)

    def enhance_bgr(self, bgr: np.ndarray) -> np.ndarray:
        orig_h, orig_w = bgr.shape[:2]
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (self.w, self.h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        inp = self.torch.from_numpy(resized.transpose(2, 0, 1)).unsqueeze(0).to(self.device)
        with self.torch.no_grad():
            out = self.model(inp).squeeze(0).clamp(0.0, 1.0).cpu().numpy().transpose(1, 2, 0)
        out_u8 = (out * 255.0).round().astype(np.uint8)
        out_bgr = cv2.cvtColor(out_u8, cv2.COLOR_RGB2BGR)
        if (orig_h, orig_w) != (self.h, self.w):
            out_bgr = cv2.resize(out_bgr, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
        return out_bgr


def resolve_image_path(exdark_img_root: Path, fname: str) -> Path | None:
    direct = exdark_img_root / fname
    if direct.is_file():
        return direct
    matches = list(exdark_img_root.rglob(fname))
    return matches[0] if matches else None


def build_yolo_dataset(
    exdark_root: Path,
    out_dir: Path,
    enhance_ckpt: Path | None = None,
    use_symlinks: bool = False,
) -> dict[str, int]:
    img_root = exdark_root / "ExDark" if (exdark_root / "ExDark" / "metadata.csv").is_file() else exdark_root
    metadata_csv = img_root / "metadata.csv"
    split_file = exdark_root / "imageclasslist.txt"

    by_name, by_stem = load_official_splits(split_file)
    annos = load_annotations(metadata_csv)
    enhancer = RetinexEnhancer(enhance_ckpt) if enhance_ckpt is not None else None

    for split in ("train", "val", "test"):
        shutil.rmtree(out_dir / "images" / split, ignore_errors=True)
        shutil.rmtree(out_dir / "labels" / split, ignore_errors=True)
        (out_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    counts = {"train": 0, "val": 0, "test": 0, "skipped": 0}
    for fname, boxes in sorted(annos.items()):
        split = by_name.get(fname) or by_stem.get(Path(fname).stem)
        if split is None:
            counts["skipped"] += 1
            continue
        src_img = resolve_image_path(img_root, fname)
        if src_img is None:
            counts["skipped"] += 1
            continue

        dst_img = out_dir / "images" / split / fname
        dst_lbl = out_dir / "labels" / split / f"{Path(fname).stem}.txt"

        if enhancer is not None:
            bgr = cv2.imread(str(src_img), cv2.IMREAD_COLOR)
            if bgr is None:
                counts["skipped"] += 1
                continue
            cv2.imwrite(str(dst_img), enhancer.enhance_bgr(bgr))
        elif use_symlinks:
            if dst_img.exists() or dst_img.is_symlink():
                dst_img.unlink()
            dst_img.symlink_to(src_img.resolve())
        else:
            shutil.copy2(src_img, dst_img)

        lines = [f"{c} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}" for c, cx, cy, bw, bh in boxes]
        dst_lbl.write_text("\n".join(lines) + "\n", encoding="utf-8")
        counts[split] += 1

    yaml_text = (
        f"path: {out_dir.resolve().as_posix()}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"test: images/test\n"
        f"nc: {len(EXDARK_CLASSES)}\n"
        f"names: {EXDARK_CLASSES}\n"
    )
    (out_dir / "exdark.yaml").write_text(yaml_text, encoding="utf-8")
    return counts


def build_official_test_seti(
    exdark_root: Path,
    test_seti_dir: Path,
    max_samples: int = 250,
    exclude_people: bool = True,
) -> int:
    """Export <=250 PII-safe test images into challenge-01 official nesne-tespiti format."""
    img_root = exdark_root / "ExDark" if (exdark_root / "ExDark" / "metadata.csv").is_file() else exdark_root
    by_name, by_stem = load_official_splits(exdark_root / "imageclasslist.txt")
    annos = load_annotations(img_root / "metadata.csv")
    people_id = CLASS_TO_ID["people"]

    goruntuler = test_seti_dir / "goruntuler"
    etiketler = test_seti_dir / "etiketler"
    for d in (goruntuler, etiketler):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)

    (test_seti_dir / "siniflar.txt").write_text("\n".join(EXDARK_CLASSES) + "\n", encoding="utf-8")

    candidates = []
    for fname, boxes in sorted(annos.items()):
        split = by_name.get(fname) or by_stem.get(Path(fname).stem)
        if split != "test":
            continue
        if exclude_people and any(c == people_id for c, *_ in boxes):
            continue
        candidates.append((fname, boxes))

    step = max(1, len(candidates) // max_samples) if len(candidates) > max_samples else 1
    selected = candidates[::step][:max_samples]

    written = 0
    for fname, boxes in selected:
        src_img = resolve_image_path(img_root, fname)
        if src_img is None:
            continue
        safe_stem = re.sub(r"[^a-z0-9_-]", "_", Path(fname).stem.lower())
        dst_img = goruntuler / f"{safe_stem}.jpg"
        dst_lbl = etiketler / f"{safe_stem}.txt"

        bgr = cv2.imread(str(src_img), cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        cv2.imwrite(str(dst_img), bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
        lines = [f"{c} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}" for c, cx, cy, bw, bh in boxes]
        dst_lbl.write_text("\n".join(lines) + "\n", encoding="utf-8")
        written += 1

    return written


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--exdark-root", type=Path, default=Path(r"C:\T3_Gemstone_Challenge\datasets\exdark"))
    parser.add_argument("--out-dir", type=Path, default=Path(r"C:\T3_Gemstone_Challenge\datasets\exdark_yolo"))
    parser.add_argument("--enhance-ckpt", type=Path, default=None)
    parser.add_argument("--symlinks", action="store_true")
    parser.add_argument("--build-test-seti", action="store_true")
    parser.add_argument("--test-seti-dir", type=Path, default=TEAM_ROOT / "test-seti")
    parser.add_argument("--max-test-samples", type=int, default=250)
    args = parser.parse_args()

    if args.build_test_seti:
        n = build_official_test_seti(args.exdark_root, args.test_seti_dir, max_samples=args.max_test_samples)
        print(f"[TEST-SETI] Exported {n} PII-safe test images to {args.test_seti_dir}", flush=True)
        return

    counts = build_yolo_dataset(
        args.exdark_root, args.out_dir, enhance_ckpt=args.enhance_ckpt, use_symlinks=args.symlinks
    )
    print(f"[YOLO-PREP] Prepared ExDark YOLO dataset at {args.out_dir}: {counts}", flush=True)


if __name__ == "__main__":
    main()
