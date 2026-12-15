"""TI YOLOX-S 8220 · COCO 19, gömülü giriş dönüşümü ve CPU oturumu."""

from hashlib import sha256

import cv2
import numpy as np
import onnxruntime as ort

from merkez import iou

EMBEDDED = "d7c93e93bc5f3849cf0c5ac6dd6181355072110919a194e5ac063c8d419d69ee"


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def prepare(img, size=416):
    h, w = img.shape[:2]
    scale = min(size / w, size / h)
    a, b = round(w * scale), round(h * scale)
    src = cv2.resize(img, (a, b), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    canvas[:b, :a] = cv2.cvtColor(src, cv2.COLOR_BGR2RGB)
    return np.ascontiguousarray(canvas.transpose(2, 0, 1)[None]), a, b


def decode(raw, a, b, cow, score, *, dynamic=False):
    det, lab = raw
    n = det.shape[0] if dynamic and det.ndim == 2 else 200
    if (
        det.shape != (n, 5)
        or lab.shape != (n,)
        or not np.isfinite(det).all()
        or not np.isfinite(lab).all()
    ):
        raise RuntimeError("Model çıkış sözleşmesi değişti")
    valid = det[(lab == cow) & (det[:, 4] >= score)]
    if not len(valid):
        return []
    boxes = np.clip(valid[:, :4] / [a, b, a, b], 0, 1)
    ok = np.all(boxes[:, 2:] - boxes[:, :2] > 0, axis=1)
    return np.c_[boxes[ok], valid[ok, 4]].round(7).tolist()


def suppress(boxes):
    """Tek sınıfta, ONNX NMS düğümündeki 0,65 IoU sınırını uygula."""
    keep = []
    for box in sorted(boxes, key=lambda b: -b[4]):
        if all(iou(box[:4], other[:4]) <= 0.65 for other in keep):
            keep.append(box)
    return keep


class Yolo:
    def __init__(self, model, threads=3):
        self.digest = digest(model)
        if self.digest != EMBEDDED:
            raise ValueError("Karttaki YOLOX-S modeliyle eşleşmeyen kaynak")
        so = ort.SessionOptions()
        so.inter_op_num_threads = 1
        so.intra_op_num_threads = threads
        self.session = ort.InferenceSession(str(model), so, providers=["CPUExecutionProvider"])
        (v,) = self.session.get_inputs()
        self.name = v.name
        if v.type != "tensor(uint8)" or v.shape != [1, 3, 640, 640]:
            raise ValueError("Gömülü girdi sözleşmesi")
        self.session.disable_fallback()

    def detect(self, img):
        x, a, b = prepare(img, 640)
        raw = self.session.run(["dets", "labels"], {self.name: x})
        # ORT'nin standart NMS çıktısı değişken uzunlukta, TIDL ise 200 satır döndürür.
        return decode(raw, a, b, 19, 0.40, dynamic=True)
