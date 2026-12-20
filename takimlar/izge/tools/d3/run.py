"""Offline D3 replay for a single 2 Hz clip. No camera or network access."""

import argparse
from collections import deque
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from detector import Detector


def iou_matrix(a, b):
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)))
    a, b = np.asarray(a)[:, None, :4], np.asarray(b)[None, :, :4]
    lt = np.maximum(a[..., :2], b[..., :2])
    rb = np.minimum(a[..., 2:], b[..., 2:])
    inter = np.prod(np.clip(rb - lt, 0, None), -1)

    def area(z):
        return np.prod(z[..., 2:] - z[..., :2], -1)

    return inter / (area(a) + area(b) - inter + 1e-9)


def nms(boxes, scores, thr=0.6, contain=0.9):
    order = np.argsort(-scores)
    out = []
    for i in order:
        b = boxes[i]
        if b[2] - b[0] <= 0.005 or b[3] - b[1] <= 0.005:
            continue
        ok = True
        for j in out:
            o = boxes[j]
            iw = max(0, min(b[2], o[2]) - max(b[0], o[0]))
            ih = max(0, min(b[3], o[3]) - max(b[1], o[1]))
            inter = iw * ih
            ab = (b[2] - b[0]) * (b[3] - b[1])
            ao = (o[2] - o[0]) * (o[3] - o[1])
            if inter / (ab + ao - inter) > thr or inter / min(ab, ao) > contain:
                ok = False
                break
        if ok:
            out.append(i)
    return [[*map(float, boxes[i]), float(scores[i])] for i in out]


class Student:
    def __init__(self, model):
        self.d = Detector(model, intra_op_num_threads=4)
        if self.d.threshold != 0.30 or (self.d.width, self.d.height) != (512, 288):
            raise ValueError(
                "Expected E22 with metadata threshold 0.30 and 512x288 input"
            )

    def __call__(self, img, score=None):
        boxes = [list(map(float, b[:5])) for b in self.d(img)]
        if not boxes:
            return [], []
        return nms(
            np.array([b[:4] for b in boxes]), np.array([b[4] for b in boxes])
        ), []


def session(path, threads):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads, opts.inter_op_num_threads = threads, 1
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


class Posture:
    def __init__(self, path):
        self.sess = session(path, 1)

    @staticmethod
    def patch(gray, box):
        h, w = gray.shape
        x, y, u, v = box
        crop = gray[
            max(0, round(h * y)) : min(h, round(h * v)),
            max(0, round(w * x)) : min(w, round(w * u)),
        ]
        if not crop.size:
            return None
        a, b = crop.shape
        s = 80 / max(a, b)
        nh, nw = max(1, round(a * s)), max(1, round(b * s))
        roi = cv2.resize(
            crop, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR
        )
        out = np.full((80, 80), 127, np.uint8)
        j, i = (80 - nh) // 2, (80 - nw) // 2
        out[j : j + nh, i : i + nw] = roi
        return out

    def __call__(self, gray, boxes):
        patches = [self.patch(gray, b[:4]) for b in boxes]
        res = []
        for p in patches:
            if p is None:
                res.append((0, 0.5))
                continue
            z = self.sess.run(
                ["logits"],
                {"gray": ((p[None, None].astype(np.float32) - 127.5) / 127.5)},
            )[0][0]
            e = np.exp(z - z.max())
            pr = e / e.sum()
            res.append((int(pr.argmax()), float(pr.max())))
        return res


class Track:
    nid = 1

    def __init__(self, box, t):
        self.id = Track.nid
        Track.nid += 1
        self.box = np.array(box[:4], float)
        self.conf = box[4]
        self.vel = np.zeros(4)
        self.t = self.first = t
        self.hits, self.miss = 1, 0
        self.hist = deque(maxlen=120)  # (t, cx, cy, w, h, posture, head_energy)
        self.alert_since = None
        self.posture = (0, 0.5)
        self.prev_head = None

    def predict(self, t):
        return self.box + self.vel * (t - self.t)


class Tracker:
    def __init__(self):
        self.tracks, self.lost, self.recovered = [], [], 0

    def update(self, boxes, t):
        preds = [tr.predict(t) for tr in self.tracks]
        m = iou_matrix(preds, boxes)
        pairs, used_t, used_d = [], set(), set()
        for idx in np.argsort(-m, axis=None):
            i, j = divmod(int(idx), m.shape[1] if m.size else 1)
            if m.size == 0 or m[i, j] < 0.2:
                break
            if i in used_t or j in used_d:
                continue
            used_t.add(i)
            used_d.add(j)
            pairs.append((i, j))
        for i, j in pairs:
            tr = self.tracks[i]
            nb = np.array(boxes[j][:4])
            dt = max(1e-3, t - tr.t)
            tr.vel = 0.6 * tr.vel + 0.4 * (nb - tr.box) / dt
            tr.box = 0.3 * tr.predict(t) + 0.7 * nb
            tr.conf, tr.t, tr.hits, tr.miss = boxes[j][4], t, tr.hits + 1, 0
        for i, tr in enumerate(self.tracks):
            if i not in used_t:
                tr.miss += 1
                tr.vel *= 0.5
        for j, b in enumerate(boxes):
            if j not in used_d:
                # identity recovery: a detection back at a recently-lost location (tie-stall slot)
                # inherits that track's id and history instead of starting a new one
                cand = [
                    (iou_matrix([g.box], [b])[0, 0], g)
                    for g in self.lost
                    if t - g.t <= 30
                ]
                best = max(cand, key=lambda c: c[0], default=(0, None))
                if best[0] >= 0.3:
                    g = best[1]
                    self.lost.remove(g)
                    g.box, g.conf, g.t, g.miss, g.vel = (
                        np.array(b[:4]),
                        b[4],
                        t,
                        0,
                        np.zeros(4),
                    )
                    g.hits += 1
                    self.tracks.append(g)
                    self.recovered += 1
                else:
                    self.tracks.append(Track(b, t))
        keep = []
        for tr in self.tracks:
            if tr.miss <= 6:
                keep.append(tr)
            elif tr.hits >= 3:
                self.lost.append(tr)
        self.tracks = keep
        self.lost = [g for g in self.lost if t - g.t <= 30][-200:]
        return [tr for tr in self.tracks if tr.miss == 0 and tr.hits >= 2]


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def masks(gray, tracks, seg):
    result = [dict(contours=[], holes=[], mask_status="not_selected") for _ in tracks]
    if not tracks:
        return result
    gray = cv2.resize(gray, (640, 360), interpolation=cv2.INTER_AREA)
    boxes = [tr.box for tr in tracks]
    overlaps = iou_matrix(boxes, boxes)
    np.fill_diagonal(overlaps, 0)
    calls = 0
    for i in sorted(
        range(len(tracks)), key=lambda i: (-overlaps[i].max(), -tracks[i].conf)
    ):
        tr = tracks[i]
        x, y, u, v = np.rint(np.clip(tr.box, 0, 1) * [640, 360, 640, 360]).astype(int)
        if min(u - x, v - y) < 20:
            result[i]["mask_status"] = "too_small"
            continue
        patch = cv2.resize(gray[y:v, x:u], (64, 64), interpolation=cv2.INTER_LINEAR)
        logits = seg.run(
            ["logits"], {"gray": patch.astype(np.float32)[None, None] / 127.5 - 1}
        )[0][0, 0]
        if logits.shape != (64, 64) or not np.isfinite(logits).all():
            raise ValueError("Invalid mask logits")
        mask = (
            cv2.resize(logits, (u - x, v - y), interpolation=cv2.INTER_LINEAR) > 0
        ).astype("uint8")
        calls += 1
        result[i].update(
            mask_status="rejected",
            mask_area_fraction=float(mask.mean()),
            mask_sha256=sha(mask.tobytes()),
            mask_roi=[int(k) for k in (x, y, u, v)],
        )
        if 0.12 < mask.mean() < 0.96 and (np.abs(logits) >= 1).mean() > 0.55:
            curves, hierarchy = cv2.findContours(
                mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE
            )
            for k, curve in enumerate(curves):
                if len(curve) < 3 or cv2.contourArea(curve) <= 0:
                    continue
                # Native contour vertices, no fitted polygons, in normalized image coordinates.
                ring = (
                    (curve[:, 0, :].astype("float64") + [x + 0.5, y + 0.5]) / [640, 360]
                ).tolist()
                result[i]["holes" if hierarchy[0, k, 3] >= 0 else "contours"].append(
                    ring
                )
            if result[i]["contours"]:
                result[i]["mask_status"] = "accepted"
        if calls == 6:
            break
    return result


def infer(frame, t, tracker, student, pose, seg):
    boxes, _ = student(frame)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    tracks = tracker.update(boxes, t)
    poses = pose(gray, [tr.box for tr in tracks])
    segmented = masks(gray, tracks, seg)
    objects = []
    for tr, (label, prob), mask in zip(tracks, poses, segmented, strict=True):
        posture = ("standing", "lying")[label] if prob >= 0.85 else "unknown"
        objects.append(
            dict(
                id=int(tr.id),
                box=np.clip(tr.box, 0, 1).tolist(),
                score=float(tr.conf),
                posture=posture,
                posture_score=prob,
                age=int(tr.hits),
                **mask,
            )
        )
    return dict(seconds=t, detections=len(boxes), objects=objects)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--frames", type=Path, required=True)
    args = parser.parse_args()
    paths = sorted(args.frames.glob("*.png"))
    if len(paths) < 2 or any(p.name != f"{i:06d}.png" for i, p in enumerate(paths)):
        parser.error("Expected consecutive PNGs starting with 000000.png, at least two")
    models = [
        args.models / name for name in ("student.onnx", "durus_c5w.onnx", "mask.onnx")
    ]
    if not all(p.is_file() for p in models):
        parser.error("Missing D3 weights. Supply authorized E22, C5W and SEG18 models.")
    student, pose, seg = Student(models[0]), Posture(models[1]), session(models[2], 4)
    tracker = Tracker()
    for i, path in enumerate(paths):
        frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if frame is None or frame.shape != (540, 960, 3):
            parser.error(f"Expected 960x540 image at index {i}")
        print(
            json.dumps(
                infer(frame, i / 2, tracker, student, pose, seg), allow_nan=False
            )
        )


if __name__ == "__main__":
    main()
