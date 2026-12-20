"""Single-frame A0 CPU inference on BGR images."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from posture import POSTURE, Posture
from center_detector import decode, iou, resize
from preprocessing import CLASSES, patch
from yolox import Yolo, digest, suppress

CENTER = "9cf43181cb7c8fb42f175f0b57a297757a24d61566233e270bf781d65e0e0f7a"


def combine(primary, grid):
    """Keep YOLOX boxes and add non-overlapping center proposals."""
    if grid.shape != (5, 24, 48) or not np.isfinite(grid).all():
        raise ValueError("Invalid center grid")
    boxes = suppress(primary)
    more = [
        [*rect, score]
        for score, *rect in decode(grid, 0.35)
        if all(iou(rect, box[:4]) < 0.50 for box in boxes)
    ]
    return boxes + more


class A0:
    def __init__(self, center: Path, posture: Path, detector: Path):
        if digest(center) != CENTER or digest(posture) != POSTURE:
            raise ValueError("Center or posture weights differ from A0")
        cv2.setNumThreads(1)
        self.yolo = Yolo(detector)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = opts.inter_op_num_threads = 1
        self.center = ort.InferenceSession(
            str(center), opts, providers=["CPUExecutionProvider"]
        )
        self.pose = Posture(posture)
        for session in (self.yolo.session, self.center, self.pose.session):
            session.disable_fallback()
            if session.get_providers() != ["CPUExecutionProvider"]:
                raise RuntimeError("A0 requires the CPU provider")

    def run(self, bgr):
        primary = self.yolo.detect(bgr)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        (grid,) = self.center.run(["grid"], {"gray": resize(gray)[None, None]})
        boxes = combine(primary, grid[0])
        poses = [int(np.argmax(self.pose.predict(patch(bgr, box[:4])))) for box in boxes]
        return boxes, poses


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="One authorized local frame")
    parser.add_argument("--model-dir", type=Path, required=True, help="Directory containing all three A0 ONNX files")
    args = parser.parse_args()
    img = cv2.imread(str(args.image), cv2.IMREAD_COLOR)
    if img is None:
        parser.error("Cannot read image")
    root = args.model_dir
    paths = [root / n for n in ("merkez.onnx", "durus.onnx", "8220-embedded.onnx")]
    if not all(p.is_file() for p in paths):
        parser.error("Missing A0 weights. See model/README.md.")
    boxes, poses = A0(*paths).run(img)
    records = [
        {"xyxy": b[:4], "skor": b[4], "durus": CLASSES[p]}
        for b, p in zip(boxes, poses, strict=True)
    ]
    print(json.dumps(records, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
