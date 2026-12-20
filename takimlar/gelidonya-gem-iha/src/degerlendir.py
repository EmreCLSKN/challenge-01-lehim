"""Evaluate the TIDL person detector with the competition's YOLO test format."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort


def read_labels(path: Path, width: int, height: int) -> list[np.ndarray]:
    if not path.is_file():
        raise FileNotFoundError(path)
    boxes = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != 5 or parts[0] != "0":
            raise ValueError(f"Invalid label: {path}:{number}")
        xc, yc, bw, bh = map(float, parts[1:])
        if not all(np.isfinite([xc, yc, bw, bh])) or not all(0 <= v <= 1 for v in (xc, yc, bw, bh)) or bw <= 0 or bh <= 0:
            raise ValueError(f"Invalid normalized box: {path}:{number}")
        boxes.append(np.array([(xc - bw / 2) * width, (yc - bh / 2) * height,
                               (xc + bw / 2) * width, (yc + bh / 2) * height], dtype=np.float32))
    return boxes


def iou(a: np.ndarray, b: np.ndarray) -> float:
    x1, y1 = np.maximum(a[:2], b[:2])
    x2, y2 = np.minimum(a[2:], b[2:])
    intersection = max(0.0, float(x2 - x1)) * max(0.0, float(y2 - y1))
    area_a = max(0.0, float(a[2] - a[0])) * max(0.0, float(a[3] - a[1]))
    area_b = max(0.0, float(b[2] - b[0])) * max(0.0, float(b[3] - b[1]))
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


def ap50(truth: dict[str, list[np.ndarray]], predictions: list[tuple[float, str, np.ndarray]]) -> float:
    total = sum(map(len, truth.values()))
    if total == 0:
        raise ValueError("AP cannot be measured without person boxes")
    used = {name: set() for name in truth}
    matches = []
    for score, name, box in sorted(predictions, key=lambda row: -row[0]):
        overlaps = [iou(box, target) for target in truth[name]]
        best = int(np.argmax(overlaps)) if overlaps else -1
        matched = best >= 0 and overlaps[best] >= 0.5 and best not in used[name]
        if matched:
            used[name].add(best)
        matches.append(int(matched))
    if not matches:
        return 0.0
    tp = np.cumsum(matches)
    fp = np.cumsum(1 - np.asarray(matches))
    recall = tp / total
    precision = tp / np.maximum(tp + fp, 1)
    return float(np.mean([np.max(precision[recall >= threshold], initial=0.0)
                          for threshold in np.linspace(0, 1, 101)]))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--test-seti", type=Path, required=True)
    parser.add_argument("--sonuc", type=Path, required=True)
    args = parser.parse_args()
    classes = (args.test_seti / "siniflar.txt").read_text(encoding="utf-8").splitlines()
    if classes != ["person"]:
        raise ValueError("siniflar.txt must contain exactly one line: person")
    image_dir = args.test_seti / "goruntuler"
    images = sorted([*image_dir.glob("*.jpg"), *image_dir.glob("*.png")])
    if not images:
        raise ValueError("No test images in test-seti/goruntuler")

    model = args.model.resolve()
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    session = ort.InferenceSession(
        str(model / "model/person_yolox_s_lite.onnx"),
        sess_options=options,
        providers=["TIDLExecutionProvider", "CPUExecutionProvider"],
        provider_options=[{
            "artifacts_folder": str(model / "artifacts"),
            "object_detection:meta_layers_names_list": str(model / "model/person_yolox_s_lite.prototxt"),
            "object_detection:meta_arch_type": "6",
        }, {}],
    )
    if "TIDLExecutionProvider" not in session.get_providers():
        raise RuntimeError("TIDL provider is unavailable")
    if [out.name for out in session.get_outputs()] != ["dets", "labels"]:
        raise RuntimeError("Unexpected model outputs")
    input_name = session.get_inputs()[0].name

    truth = {}
    predictions = []
    durations = []
    for index, path in enumerate(images, 1):
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Cannot decode: {path}")
        height, width = image.shape[:2]
        truth[path.name] = read_labels(args.test_seti / "etiketler" / (path.stem + ".txt"), width, height)
        tick = time.perf_counter()
        resized = cv2.resize(image, (640, 640), interpolation=cv2.INTER_LINEAR)
        tensor = np.ascontiguousarray(resized.transpose(2, 0, 1)[None], dtype=np.float32)
        dets, labels = session.run(None, {input_name: tensor})
        durations.append(time.perf_counter() - tick)
        for box, label in zip(np.asarray(dets)[0], np.asarray(labels)[0]):
            if int(label) != 0 or len(box) != 5 or not np.isfinite(box).all() or box[4] <= 0:
                continue
            x1, y1 = float(box[0]) * width / 640, float(box[1]) * height / 640
            x2, y2 = float(box[2]) * width / 640, float(box[3]) * height / 640
            candidate = np.array([max(0, min(width, x1)), max(0, min(height, y1)),
                                  max(0, min(width, x2)), max(0, min(height, y2))], dtype=np.float32)
            if candidate[2] > candidate[0] and candidate[3] > candidate[1]:
                predictions.append((float(box[4]), path.name, candidate))
        if index % 25 == 0:
            print(f"Evaluated {index}/{len(images)} images", flush=True)

    result = {
        "metrik_adi": "AP@0.50 (person, 101-point)",
        "metrik_degeri": ap50(truth, predictions),
        "fps": len(durations) / sum(durations),
        "gecikme_ort_ms": 1000 * float(np.mean(durations)),
        "gecikme_p95_ms": 1000 * float(np.percentile(durations, 95)),
        "ornek_sayisi": len(images),
    }
    args.sonuc.parent.mkdir(parents=True, exist_ok=True)
    args.sonuc.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
