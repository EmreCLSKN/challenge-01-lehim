"""E22 grayscale center detector for the optional D3 replay."""

import cv2
import numpy as np
import onnxruntime as ort


def preprocess(bgr, width, height):
    if bgr.ndim != 3 or bgr.shape[2] != 3 or bgr.dtype != np.uint8:
        raise ValueError("Expected HxWx3 uint8 BGR")
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    image = cv2.resize(gray, (width, height), interpolation=cv2.INTER_AREA)
    return (image.astype(np.float32) / 127.5 - 1)[None, None]


def decode(grid, threshold=0.35):
    """NumPy only. Decode stride-8 centered offsets and log sizes, then suppress duplicates."""
    _, h, w = grid.shape
    if not np.isfinite(grid).all():
        raise ValueError("Non-finite detector output")
    score = 1 / (1 + np.exp(-np.clip(grid[0], -25, 25)))
    y, x = np.nonzero(score >= threshold)
    sel = np.argsort(-score[y, x], kind="stable")[:240]
    y, x = y[sel], x[sel]
    dx, dy, lw, lh = grid[1:, y, x]
    cx, cy = (x + 0.5 + dx) / w, (y + 0.5 + dy) / h
    rx = np.exp(lw.clip(-3, 2.4)) * 3 / w
    ry = np.exp(lh.clip(-3, 2.4)) * 3 / h
    boxes = np.stack([cx - rx, cy - ry, cx + rx, cy + ry, score[y, x]], axis=1).clip(
        0, 1
    )
    area = np.prod(boxes[:, 2:4] - boxes[:, :2], axis=1)
    ids = np.flatnonzero(area > 0)
    out = []
    while len(ids) and len(out) < 100:
        i, ids = ids[0], ids[1:]
        out.append(boxes[i].tolist())
        wh = np.minimum(boxes[i, 2:4], boxes[ids, 2:4]) - np.maximum(
            boxes[i, :2], boxes[ids, :2]
        )
        inter = wh.clip(0).prod(1)
        ids = ids[
            (inter < 0.5 * (area[i] + area[ids] - inter))
            & (inter < 0.8 * np.minimum(area[i], area[ids]))
        ]
    return out


class Detector:
    def __init__(self, onnx_path, *, intra_op_num_threads=2):
        options = ort.SessionOptions()
        options.intra_op_num_threads = intra_op_num_threads
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(onnx_path), options, providers=["CPUExecutionProvider"]
        )
        (inp,) = self.session.get_inputs()
        self.name = inp.name
        _, _, self.height, self.width = inp.shape
        self.threshold = float(
            self.session.get_modelmeta().custom_metadata_map.get("threshold", "0.35")
        )

    def __call__(self, bgr_image):
        x = preprocess(bgr_image, self.width, self.height)
        (grid,) = self.session.run(None, {self.name: x})
        return decode(grid[0], self.threshold)
