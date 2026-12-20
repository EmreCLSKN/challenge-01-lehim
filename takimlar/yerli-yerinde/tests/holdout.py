"""Frozen-model stress check. Does not read or write test-seti or select a threshold."""
from pathlib import Path
import json
import sys
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"training"))
from bench import sample
from core import Engine, classify
from evaluate import stats


def run(split="stress", model=None):
    net = Engine("opencv", model=model)
    true, pred = [], []
    rng = np.random.default_rng(53371 if split == "stress" else 37031)
    for i in range(120):
        _, pair, y = sample(i, split)
        ref, now = np.hsplit(pair, 2)
        # A second camera with half the linear resolution, a large penumbra and JPEG loss.
        x, y_axis = np.meshgrid(np.linspace(-1, 1, now.shape[1]), np.linspace(-1, 1, now.shape[0]))
        angle = rng.uniform(0, np.pi*2)
        grad = np.cos(angle)*x + np.sin(angle)*y_axis
        shade = 1. - .38/(1 + np.exp(-10*(grad-rng.uniform(-.6,.6))))
        reduced = cv2.resize(np.uint8(now*shade[..., None]), (192,144), interpolation=cv2.INTER_AREA)
        buf = cv2.imencode(".jpg", reduced, [cv2.IMWRITE_JPEG_QUALITY, 64])[1]
        degraded = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        out, _ = classify(net.encode(ref), net.encode(degraded))
        true.append(y)
        pred.append(out)
    metrics, matrix = stats(true, pred)
    return {"split":split, "pairs":len(true), "stats":metrics, "matrix":matrix}


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["stress", "final"], default="stress")
    parser.add_argument("--model", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.split, args.model), indent=2))
