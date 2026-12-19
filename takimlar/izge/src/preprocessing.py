"""Convert BGR crops to 80 by 80 grayscale inputs."""

import numpy as np

SIZE = 80
CLASSES = ("ayakta", "yatiyor")


def patch(image, box):
    import cv2  # Only the full-frame detector crops and resizes images.

    h, w = image.shape[:2]
    x, y, u, v = box
    if not (0 <= x < u <= 1 and 0 <= y < v <= 1):
        raise ValueError("Invalid box")
    crop = image[
        max(0, round(h * y)) : min(h, round(h * v)), max(0, round(w * x)) : min(w, round(w * u))
    ]
    if not crop.size:
        raise ValueError("Empty crop")
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    a, b = gray.shape
    scale = SIZE / max(a, b)
    nh, nw = max(1, round(a * scale)), max(1, round(b * scale))
    roi = cv2.resize(gray, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    out = np.full((SIZE, SIZE), 127, dtype=np.uint8)
    j, i = (SIZE - nh) // 2, (SIZE - nw) // 2
    out[j : j + nh, i : i + nw] = roi
    return out


def tensor(patches):
    x = np.asarray(patches, dtype=np.float32)
    if x.ndim != 3 or x.shape[1:] != (SIZE, SIZE):
        raise ValueError("Expected 80x80 grayscale input")
    return np.ascontiguousarray((x[:, None] - 127.5) / 127.5)
