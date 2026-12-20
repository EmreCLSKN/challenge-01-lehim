"""Procedural, labelled part silhouettes. No photographs or external training data."""
import math
import cv2
import numpy as np


def render(seed, side=64):
    rng = np.random.default_rng(seed)
    u, n = rng.uniform, rng.integers
    k = int(n(0, 11))
    r = int(u(.16, .34) * side)
    c = side // 2
    base = rng.uniform(20, 207, 3)
    if n(3) == 0:
        base[:] = u(25, 185)
    m = np.zeros((side, side), np.uint8)
    ink = np.zeros_like(m)

    def polygon(count, rad, ratio=1):
        a = np.arange(count) * math.tau / count + angle
        radii = np.where(np.arange(count) % 2, rad, rad * ratio)
        pts = np.stack((np.cos(a), np.sin(a)), axis=1)
        cv2.fillPoly(m, [np.int32(np.rint(c + pts * radii[:, None]))], 255)

    angle = u(0, math.tau)
    if k < 4:
        polygon([6, 64, 4, 24][k], r, .78 if k == 3 else 1.)
        if k != 2 or n(2):
            cv2.circle(m, (c, c), int(u(.19, .69) * r), 0, -1)
    elif k == 4:
        polygon(10, r, .55)
    elif k < 7:
        w = int(r * u(.18, .8))
        cv2.rectangle(m, (c-r, c-w), (c+r, c+w), 255, -1)
        if k == 6:
            cv2.rectangle(m, (c-r, c-w-3), (c-r//2, c+w+3), 255, -1)
            for x in range(c-r//2, c+r, 4):
                cv2.line(ink, (x, c-w), (x-2, c+w), 255, 1)
        elif n(2):
            cv2.rectangle(m, (c-r+3, c-w+3), (c+r-3, c+w-3), 0, -1)
    elif k == 7:
        t = int(u(.22, .49) * r)
        cv2.rectangle(m, (c-r, c-t), (c+r, c+t), 255, -1)
        cv2.rectangle(m, (c-t, c-r), (c+t, c+r), 255, -1)
    elif k == 8:
        cv2.ellipse(m, (c, c), (r, r//2), 0, 0, int(u(190, 345)), 255, int(n(2, 7)))
    elif k == 9:
        polygon(3, r)
    else:
        for _ in range(int(n(3, 7))):
            pos = tuple(int(x) for x in rng.uniform(c-r*.6, c+r*.6, 2))
            cv2.circle(m, pos, int(r * u(.28, .66)), 255, -1)
    if n(2):
        cv2.line(ink, (c-r, c+2), (c+r, c-2), 255, int(n(1, 5)))
    rot = cv2.getRotationMatrix2D((c, c), math.degrees(angle), 1.)
    alpha = cv2.warpAffine(m, rot, (side, side)).astype(np.float32) / 255.
    detail = cv2.warpAffine(ink, rot, (side, side)).astype(np.float32) / 255.
    return alpha, base, detail


def specimen(seed, side=64):
    alpha, base, ink = render(seed, side)
    rng = np.random.default_rng(seed + 3_000_000)
    x = np.linspace(-1, 1, side)
    light = x * rng.uniform(-43, 43) + x[:, None] * rng.uniform(-45, 45)
    rgb = base + (light + ink * rng.uniform(-72, 80))[:, :, None]
    rgb = rgb.clip(6, 232)
    return np.uint8(255 - alpha[:, :, None] * (255 - rgb))
