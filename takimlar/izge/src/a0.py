"""İZGE A0 · tek BGR kare için çevrimdışı CPU çıkarımı."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from durus import Durus
from merkez import decode, iou, resize
from yama import CLASSES, patch
from yolox import Yolo, digest, suppress

CENTER = "9cf43181cb7c8fb42f175f0b57a297757a24d61566233e270bf781d65e0e0f7a"
POSTURE = "9bb8fa83323036ec510107ee9874a69d0aa191cde109c111e1db42f1ed5dda37"


def combine(primary, grid):
    """YOLOX önceliklidir. Yalnız örtüşmeyen merkez adaylarını ekle."""
    if grid.shape != (5, 24, 48) or not np.isfinite(grid).all():
        raise ValueError("Geçersiz Merkez ızgarası")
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
            raise ValueError("Merkez veya duruş sürümü A0 ile eşleşmiyor")
        cv2.setNumThreads(1)
        self.yolo = Yolo(detector)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = opts.inter_op_num_threads = 1
        self.center = ort.InferenceSession(
            str(center), opts, providers=["CPUExecutionProvider"]
        )
        self.pose = Durus(posture)
        for session in (self.yolo.session, self.center, self.pose.session):
            session.disable_fallback()
            if session.get_providers() != ["CPUExecutionProvider"]:
                raise RuntimeError("A0 yalnız CPU sağlayıcısını kullanır")

    def run(self, bgr):
        primary = self.yolo.detect(bgr)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        (grid,) = self.center.run(["grid"], {"gray": resize(gray)[None, None]})
        boxes = combine(primary, grid[0])
        poses = [int(np.argmax(self.pose.predict(patch(bgr, box[:4])))) for box in boxes]
        return boxes, poses


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="İşleme izni olan tek yerel kare")
    parser.add_argument("--model-dir", type=Path, required=True, help="Üç A0 ONNX dosyasının dizini")
    args = parser.parse_args()
    img = cv2.imread(str(args.image), cv2.IMREAD_COLOR)
    if img is None:
        parser.error("Görüntü okunamadı")
    root = args.model_dir
    paths = [root / n for n in ("merkez.onnx", "durus.onnx", "8220-embedded.onnx")]
    if not all(p.is_file() for p in paths):
        parser.error("A0 ağırlıkları eksik. Beklenen sürümler için model/README.md dosyasına bakın.")
    boxes, poses = A0(*paths).run(img)
    records = [
        {"xyxy": b[:4], "skor": b[4], "durus": CLASSES[p]}
        for b, p in zip(boxes, poses, strict=True)
    ]
    print(json.dumps(records, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
