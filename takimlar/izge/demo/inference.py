"""Local CPU inference for a single constant-frame-rate video."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import cv2
import numpy as np
from boxes import Detector

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools/d3"))
from run import Tracker, masks, session  # noqa: E402

MODELS = {
    "mask.onnx": "416439ee748ad6a5866f56f4bdf99aa8a69ed0805bb7262b09e21ec48a821f55",
    "p28.onnx": "93bb8caa2e08311283c8937a30f1ef9fb64809ea9d8d4e7c5d9231e010b4113d",
    "ws24.onnx": "0cd134a4990cd4f33cbb8d739edcb2f27b1b95cfef8e4b0867fa83898c88c4ba",
}
SIZE = 112


def letterbox(image, box, size=SIZE):
    h, w = image.shape[:2]
    x, y, u, v = box
    crop = image[
        max(0, round(h * y)) : min(h, round(h * v)),
        max(0, round(w * x)) : min(w, round(w * u)),
    ]
    a, b = crop.shape[:2]
    s = size / max(a, b)
    nh, nw = max(1, round(a * s)), max(1, round(b * s))
    roi = cv2.resize(
        crop, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR
    )
    out = np.full((size, size, 3), 127, np.uint8)
    j, i = (size - nh) // 2, (size - nw) // 2
    out[j : j + nh, i : i + nw] = roi
    return out


def load_models(root):
    for name, digest in MODELS.items():
        path = root / name
        if (
            not path.is_file()
            or path.stat().st_size > 64 * 1024**2
            or hashlib.sha256(path.read_bytes()).hexdigest() != digest
        ):
            raise ValueError(f"Missing or unverified {name}. See demo/README.md.")
    return (
        Detector(root / "ws24.onnx", 4),
        session(root / "p28.onnx", 1),
        session(root / "mask.onnx", 4),
    )


def infer(frame, t, tracker, models):
    detector, pose, seg = models
    boxes = detector(frame)
    tracks = tracker.update(boxes, t)
    objects = []
    if tracks:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        batch = np.ascontiguousarray(
            np.array([letterbox(frame, tr.box) for tr in tracks]).transpose(0, 3, 1, 2),
            dtype=np.float32,
        )
        logits = pose.run(["logits"], {"bgr": batch})[0]
        if logits.shape != (len(tracks), 2) or not np.isfinite(logits).all():
            raise ValueError("Invalid P28 logits")
        exp = np.exp(logits - logits.max(axis=1, keepdims=True))
        regions = masks(gray, tracks, seg)
        for tr, prob, region in zip(
            tracks, exp / exp.sum(axis=1, keepdims=True), regions, strict=True
        ):
            if region["mask_status"] == "not_selected":
                region = masks(gray, [tr], seg)[0]
            confidence = float(prob.max())
            posture = (
                ("standing", "lying")[int(prob.argmax())]
                if confidence >= 0.85
                else "unknown"
            )
            objects.append(
                dict(
                    id=int(tr.id),
                    box=np.clip(tr.box, 0, 1).tolist(),
                    score=float(tr.conf),
                    posture=posture,
                    posture_score=confidence,
                    age=int(tr.hits),
                    **region,
                )
            )
    return dict(seconds=t, detections=len(boxes), objects=objects)


def render(frame, objects):
    for obj in objects:
        x, y, u, v = np.rint(np.array(obj["box"]) * [960, 540, 960, 540]).astype(int)
        cv2.rectangle(frame, (x, y), (u, v), (50, 210, 250), 2)
        for ring in obj["contours"] + obj["holes"]:
            cv2.polylines(
                frame,
                [np.rint(np.array(ring) * [960, 540]).astype(np.int32)],
                True,
                (80, 250, 130),
                2,
            )
        cv2.putText(
            frame,
            f"#{obj['id']} {obj['posture']}",
            (x, max(16, y - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (50, 210, 250),
            2,
        )
    return frame


def replay(video, models, output):
    if not video.is_file():
        raise ValueError("Expected a local video file")
    cap = cv2.VideoCapture(str(video.resolve()))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not cap.isOpened() or not math.isfinite(fps) or fps < 2:
            raise ValueError("Cannot open video or source below 2 fps")
        tracker = Tracker()
        i = sample = 0
        output.mkdir(mode=0o700, exist_ok=False)
        with (output / "tracks.jsonl").open("x") as out:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if frame.shape != (540, 960, 3):
                    raise ValueError("Use a 960x540 video")
                if i == round(sample * fps / 2):
                    rec = infer(frame, sample / 2, tracker, models)
                    rec["source_index"] = i
                    if not cv2.imwrite(
                        str(output / f"{sample:06d}.jpg"), render(frame, rec["objects"])
                    ):
                        raise OSError("Image write failed")
                    print(json.dumps(rec, allow_nan=False), file=out)
                    sample += 1
                i += 1
        if sample < 2:
            raise ValueError("Need at least two samples")
        return sample
    finally:
        cap.release()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("models", "input", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    a = p.parse_args()
    try:
        print("Samples:", replay(a.input, load_models(a.models), a.output))
    except (OSError, ValueError, cv2.error) as e:
        p.error(str(e))
