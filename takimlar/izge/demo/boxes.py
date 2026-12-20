"""Team implementation of RGB letterboxing and single-class ONNX postprocessing."""

import math
import cv2
import numpy as np
import onnxruntime as ort


def visible(row):
    x0, y0, x1, y1, p = map(float, row)
    if not all(map(math.isfinite, (x0, y0, x1, y1, p))) or not 0 <= p <= 1:
        raise ValueError("nonfinite output or invalid score")
    x0, y0, x1, y1 = (min(1, max(0, v)) for v in (x0, y0, x1, y1))
    return (x0, y0, x1, y1, p) if x0 < x1 and y0 < y1 else None


def clean(rows):
    return [box for row in rows if (box := visible(row)) is not None]


class Detector:
    threshold = 0.25

    def __init__(self, path, intra_op_num_threads):
        options = ort.SessionOptions()
        options.intra_op_num_threads = intra_op_num_threads
        options.inter_op_num_threads = 1
        self.s = ort.InferenceSession(
            str(path), options, providers=["CPUExecutionProvider"]
        )
        self.name = self.s.get_inputs()[0].name
        _, _, self.h, self.w = self.s.get_inputs()[0].shape
        if (self.h, self.w) != (384, 640):
            raise ValueError("Expected WS24 input")
        if self.s.get_outputs()[0].shape != [1, 5, 5040]:
            raise ValueError("Expected WS24 grid")

    def pre(self, bgr):
        H, W = bgr.shape[:2]
        s = min(self.w / W, self.h / H)
        nw, nh = round(W * s), round(H * s)
        img = np.full((self.h, self.w, 3), 114, np.uint8)
        dx, dy = (self.w - nw) // 2, (self.h - nh) // 2
        img[dy : dy + nh, dx : dx + nw] = cv2.resize(
            bgr, (nw, nh), interpolation=cv2.INTER_LINEAR
        )
        x = img[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        return np.ascontiguousarray(x), (s, dx, dy, W, H)

    def raw(self, bgr):
        x, meta = self.pre(bgr)
        return self.s.run(None, {self.name: x})[0][0], meta

    def post(self, out, meta, thr):
        s, dx, dy, W, H = meta
        sc = out[4]
        k = sc >= thr
        if not k.any():
            return []
        cx, cy, w, h = out[:4, k]
        b = np.stack([(cx - w / 2 - dx) / s, (cy - h / 2 - dy) / s, w / s, h / s], 1)
        keep = cv2.dnn.NMSBoxes(b.tolist(), sc[k].tolist(), thr, 0.6)
        keep = np.array(keep).reshape(-1)[:100]
        res = []
        for i in keep:
            x0, y0, ww, hh = b[i]
            res.append(
                [
                    max(0, x0 / W),
                    max(0, y0 / H),
                    min(1, (x0 + ww) / W),
                    min(1, (y0 + hh) / H),
                    float(sc[k][i]),
                ]
            )
        return res

    def __call__(self, bgr):
        out, meta = self.raw(bgr)
        if not np.isfinite(out).all():
            raise ValueError("Non-finite boxes")
        return clean(b for b in self.post(out, meta, 0.01) if b[4] >= self.threshold)
