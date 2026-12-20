"""Independent procedural kit scenes, including part families absent in training."""
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
from core import GRID, STATES, Engine, compare  # noqa: E402

# Part number means a particular geometry, size and finish. No split shares a part number.
PALETTE = ["de5438", "087b74", "e2a01a", "325289", "404a59", "8a939c", "532d81", "b24b68"]
DEMO = [0, 1, 2, 3, 4, 5, 6, 7, 8, -1, 10, 11]


def draw(index, pitch, rng, strength):
    """Draw the object before camera pose, lighting and sensor noise."""
    s = 192
    img = np.zeros((s, s, 3), np.uint8)
    mask = np.zeros((s, s), np.uint8)
    c = (96, 96)
    shape = index % 12
    identity = np.random.default_rng(42000 + index)
    angle = identity.uniform(-30, 30) + rng.uniform(-55, 55)*strength
    scale = identity.uniform(.76, 1.06) * rng.uniform(.98, 1.02)
    color = np.array(list(bytes.fromhex(PALETTE[(index + index//12 * 3) % 8]))[::-1], float)
    if index < 12:
        angle = [12, -18, 25, 8, 13, -15, -18, 27, -32, 0, -16, 19][index] + rng.uniform(-6, 6)
        color = np.array(list(bytes.fromhex(["9aa4ac", "007966", "d35b36", "313b48", "fab224",
                        "2559a2", "9cabb4", "24313f", "078b83", "e5792f", "637080", "d64134"][index]))[::-1], float)
        scale = 1
    def paint(factor):
        return tuple(np.clip(color*factor, 7, 250).astype(int).tolist())
    def disk(x, y, r, factor):
        cv2.circle(img, (x, y), r, paint(factor), -1)
        cv2.circle(mask, (x, y), r, 0 if not factor else 255, -1)
    def rect(x1, y1, x2, y2, factor):
        cv2.rectangle(img, (x1, y1), (x2, y2), paint(factor), -1)
        cv2.rectangle(mask, (x1, y1), (x2, y2), 255 if factor else 0, -1)
    def polygon(n, r, factor, alt=1.):
        a = np.arange(n) * np.pi * 2 / n
        rr = np.where(np.arange(n) % 2, r * alt, r)
        pts = np.rint(np.stack([96+np.cos(a)*rr, 96+np.sin(a)*rr], 1)).astype(np.int32)
        cv2.fillPoly(img, [pts], paint(factor))
        cv2.fillPoly(mask, [pts], 255)
    def hole(x, y, r):
        disk(x, y, r+4, 1.29)
        disk(x, y, r+2, .48)
        disk(x, y, r, 0)
    if shape in (0, 4, 6, 10):
        n = {0: 6, 4: 28, 6: 88, 10: 8}[shape]
        alt = .78 if shape == 4 else 1.
        polygon(n, 55, .48, alt)
        polygon(n, 53, 1.22, alt)
        polygon(n, 49, .96, alt)
        if shape == 10:
            for x, y in [(65, 96), (127, 96), (96, 65), (96, 127)]:
                hole(x, y, 6)
        hole(96, 96, {0: 23, 4: 12, 6: 35, 10: 11}[shape])
    elif shape == 1:
        rect(44, 54, 148, 138, .56)
        rect(46, 56, 146, 135, 1.)
        for x in range(57, 144, 13):
            disk(x, 66, 4, 1.9)
            disk(x, 125, 4, 1.9)
            cv2.line(img, (x, 66), (96, 95), (93, 161, 160), 1)
        rect(74, 76, 118, 115, .36)
        disk(82, 83, 3, 1.55)
        for x in (59, 131):
            rect(x, 84, x+5, 105, 2.)
    elif shape in (2, 9, 11):
        if shape == 11:
            disk(96, 96, 43, .52)
            disk(96, 96, 40, 1.)
            disk(96, 96, 32, .79)
        else:
            rect(49, 62, 143, 130, .55)
            rect(51, 64, 141, 127, 1.)
        for x in (77, 115):
            for y in (82, 110):
                disk(x, y+1, 12, .55)
                disk(x, y-1, 11, 1.19)
                if shape != 2:
                    hole(x, y, 5)
    elif shape == 3:
        for i in range(8):
            y = 54 + i*12
            rect(56, y, 136, y+5, 2.55)
        rect(68, 47, 124, 145, .55)
        rect(71, 50, 121, 142, 1.)
        disk(81, 60, 5, 1.8)
        rect(84, 88, 108, 91, 2.)
        rect(84, 99, 106, 101, 1.8)
    elif shape == 5:
        rect(58, 40, 131, 151, .48)
        rect(60, 43, 129, 147, 1.)
        for y in (61, 96, 131):
            disk(95, y, 14, .42)
            disk(95, y, 11, 2.05)
            rect(85, y-2, 105, y+2, .65)
    elif shape == 7:
        rect(72, 72, 120, 152, .5)
        for y in range(74, 151, 6):
            rect(73, y, 119, y+2, 1.6)
        rect(55, 39, 137, 79, .56)
        rect(57, 41, 135, 74, 1.17)
        rect(93, 39, 99, 54, .27)
    else:
        for x in (62, 96, 130):
            rect(x-6, 49, x+6, 144, .64)
            disk(x, 49, 6, .64)
            disk(x, 144, 6, .64)
        rect(48, 70, 144, 122, .73)
        rect(50, 71, 142, 118, 1.14)
        for x in (62, 96, 130):
            hole(x, 95, 9)
    t = cv2.getRotationMatrix2D(c, angle, scale)
    t[:, 2] += rng.uniform(-15, 15, 2)*strength
    mask = cv2.warpAffine(mask, t, (s, s))
    img = cv2.warpAffine(img, t, (s, s)).astype(np.float32)
    ramp = np.linspace(-1, 1, s)
    img *= (1 - .26*ramp[:, None] - .16*ramp)[..., None]
    # Explicit bevel and soft offset shadow, independent from the training renderer.
    img += 29 * (mask.astype(float) - np.roll(mask, 2, 0))[..., None]/255
    shadow = cv2.GaussianBlur(np.roll(mask, (5, 3), axis=(0, 1)), (17, 17), 5)
    paper = np.broadcast_to([246, 248, 248], img.shape) - shadow[..., None] * .39
    out = np.where((mask > 120)[..., None], img, paper).clip(0, 255).astype(np.uint8)
    return cv2.resize(out, (pitch, pitch), interpolation=cv2.INTER_AREA)


def scene(ids, seed, pitch=96, strength=1.):
    rng = np.random.default_rng(seed)
    out = np.empty((pitch*3, pitch*4, 3), np.uint8)
    for i, num in enumerate(ids):
        row, col = divmod(i, 4)
        cell = out[row*pitch:(row+1)*pitch, col*pitch:(col+1)*pitch]
        if num < 0:
            cell[:] = [246, 248, 248]
        else:
            cell[:] = draw(int(num), pitch, rng, strength)
        cv2.rectangle(cell, (1, 1), (pitch-2, pitch-2), (213, 220, 218), 1)
    if strength < .2:
        return out
    y, x = np.mgrid[-1:1:complex(0, 3*pitch), -1:1:complex(0, 4*pitch)]
    illum = rng.uniform(.70, 1.03) + x*rng.uniform(-.14, .14) + y*rng.uniform(-.11, .11)
    white = rng.uniform(.90, 1.06, 3)
    noisy = out * illum[..., None] * white + rng.normal(0, 3.2, out.shape)
    return cv2.GaussianBlur(np.uint8(noisy.clip(0, 255)), (5, 5), rng.uniform(.25, 1.18))


def variants(ids, case, indices, replacement):
    ids = ids.copy()
    a, b, hole = indices
    if case in ("missing", "mixed"):
        ids[a] = -1
    if case in ("extra", "mixed"):
        ids[hole] = replacement
    if case == "swap":
        ids[a], ids[b] = ids[b], ids[a]
    if case in ("wrong", "mixed"):
        ids[b] = replacement + 1
    if case == "move":
        ids[hole], ids[a] = ids[a], -1
    return ids


def labels(ref, cur):
    return [0 if a == b else 1 if b < 0 else 2 if a < 0 else 3 for a, b in zip(ref, cur)]


def write_image(path, image, quality=90):
    params = [cv2.IMWRITE_JPEG_QUALITY, quality] if path.suffix == ".jpg" else []
    ok, encoded = cv2.imencode(path.suffix, image, params)
    if not ok:
        raise OSError(f"Görüntü kodlanamadı: {path}")
    path.write_bytes(encoded.tobytes())


def demonstrations():
    folder = ROOT/"model"/"prova"
    folder.mkdir(exist_ok=True, parents=True)
    ref = scene(DEMO, 98142, 192, .1)
    write_image(folder/"reference.png", ref)
    net = Engine()
    for case in ["ok", "missing", "extra", "swap", "wrong", "mixed"]:
        ids = variants(DEMO, case, (1, 6, 9), 15)
        now = scene(ids, 22831, 192, .1)
        write_image(folder/(case+".png"), now)
        pred = compare(net.encode(ref), net.encode(now))
        print(case, pred["actions"])
        assert labels(DEMO, ids) == [STATES.index(x["state"]) for x in pred["cells"]]


def sample(i, split):
    # Distinct seeds, part identities, rotations, white balance and lighting per split.
    rng = np.random.default_rng(dict(val=110000, test=220000, stress=330000, final=440000)[split]+i)
    offset = dict(val=72, test=336, stress=864, final=1392)[split]
    ids = (rng.permutation(12) + offset + 12*(i % (20 if split == "val" else 40))).tolist()
    a, b, h = rng.choice(12, 3, replace=False)
    ids[h] = -1
    case = ["ok", "ok", "missing", "extra", "swap", "wrong", "move", "mixed"][i % 8]
    replacement = offset + 12*((i+1) % (20 if split == "val" else 40)) + (ids[b]+4) % 12
    now = variants(ids, case, (a, b, h), replacement)
    pair = [scene(parts, rng.integers(2**31)) for parts in (ids, now)]
    return case, np.hstack(pair), labels(ids, now)


def generate(folder, count, split):
    (folder/"goruntuler").mkdir(parents=True, exist_ok=True)
    (folder/"etiketler").mkdir(parents=True, exist_ok=True)
    (folder/"siniflar.txt").write_text("\n".join(STATES)+"\n", encoding="utf-8")
    for i in range(count):
        case, pair, truth = sample(i, split)
        stem = f"k{i:03}_{case}"
        write_image(folder/"goruntuler"/(stem+".jpg"), pair, quality=89)
        (folder/"etiketler"/(stem+".txt")).write_text(" ".join(map(str, truth))+"\n", encoding="utf-8")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=["demo", "val", "test"])
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.split == "demo":
        demonstrations()
    else:
        if not args.out:
            parser.error("--out gerekli")
        generate(args.out, 96 if args.split == "val" else 192, args.split)
