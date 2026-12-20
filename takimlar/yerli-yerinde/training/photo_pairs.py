"""Generate a disjoint composite benchmark from CC0 Gray3 component photos."""
import argparse
import hashlib
from pathlib import Path
import zipfile

import cv2
import numpy as np
from bench import labels, write_image

SHA = "d5b33c962f964b1611691cfa1a841b622502f708abeff50d3d97e0949baf1d7b"


def split_sources(data):
    """Test dizisini sabit tut. Doğrulama için yalnızca benzersiz pikselleri seç."""
    rng = np.random.default_rng(4242)
    order = np.stack([rng.permutation(578) + 578*k for k in range(3)])
    test = order[:, :384].copy()
    fingerprints = [hashlib.sha256(x.tobytes()).digest() for x in data]
    used = {fingerprints[i] for i in test.flat}
    # Her kare üç kaynaktan oluşur. Her sınıf için dördüncü kaynak yalnızca
    # fazla, yanlış veya karışık senaryosunda gerekebilir.
    val = np.full((3, 48, 4), -1, dtype=int)
    extras = [i for i in range(48) if i % 8 in (3, 5, 7)]
    for group in range(3):
        fresh = []
        for index in order[group, 384:]:
            if fingerprints[index] not in used:
                fresh.append(index)
                used.add(fingerprints[index])
        if len(fresh) < 144 + len(extras):
            raise ValueError("Doğrulama için yeterli benzersiz fotoğraf yok.")
        val[group, :, :3] = np.array(fresh[:144]).reshape(48, 3)
        val[group, extras, 3] = fresh[144:144+len(extras)]
    return test, val.reshape(3, 192)


def project(numbers, data, rng):
    paper = np.zeros((3, 4, 96, 96), np.uint8)
    for num, cell in zip(numbers, paper.reshape(-1, 96, 96)):
        cell[:] = 235
        if num < 0:
            continue
        # Preserve the photographed silhouette and shadows. Model local white paper.
        sample = data[num]
        adjusted = sample.astype(np.float32) * (235/np.percentile(sample, 86))
        mat = cv2.getRotationMatrix2D((14.5, 14.5), rng.uniform(-38, 38), rng.uniform(1.72, 1.88))
        mat[:, 2] += 33 + rng.uniform(-6, 6, 2)
        crop = cv2.warpAffine(adjusted, mat, (96, 96), borderValue=235)
        cell[:] = np.uint8(crop.clip(0, 255))
    sheet = paper.transpose(0, 2, 1, 3).reshape(288, 384)
    lighting = rng.uniform(.66, 1.) + np.linspace(-1, 1, 384) * rng.uniform(-.1, .1)
    return np.uint8((sheet * lighting + rng.normal(0, 2.2, sheet.shape)).clip(0, 255))


def generate(archive, folder, split):
    if hashlib.sha256(archive.read_bytes()).hexdigest() != SHA:
        raise ValueError("Gray3.zip SHA256 uyuşmuyor.")
    data = []
    with zipfile.ZipFile(archive) as source:
        for name in sorted(source.namelist()):
            if name.endswith(".png"):
                data.append(cv2.imdecode(np.frombuffer(source.read(name), np.uint8), 0))
    assert np.shape(data) == (1734, 30, 30)
    test, val = split_sources(data)
    chunks = test if split == "test" else val
    rng = np.random.default_rng(3784 if split == "test" else 8745)
    for i in range(96 if split == "test" else 48):
        start = 4*i
        ids = rng.permutation([*chunks[:, start:start+3].flatten(), -1, -1, -1])
        now = ids.copy()
        a, b = rng.choice(np.flatnonzero(ids >= 0), 2, replace=False)
        if ids[a]//578 == ids[b]//578:
            b = rng.choice(np.flatnonzero((ids >= 0) & (ids//578 != ids[a]//578)))
        h = rng.choice(np.flatnonzero(ids < 0))
        case = ["ok", "ok", "missing", "extra", "swap", "wrong", "move", "mixed"][i % 8]
        if case in ("missing", "mixed"):
            now[a] = -1
        if case in ("extra", "mixed"):
            now[h] = chunks[(ids[b]//578+2) % 3, start+3]
        if case in ("wrong", "mixed"):
            now[b] = chunks[(ids[b]//578+1) % 3, start+3]
        if case == "swap":
            now[a], now[b] = now[b], now[a]
        if case == "move":
            now[a], now[h] = -1, now[a]
        stem = f"p{i:03}_{case}"
        pair = np.hstack([project(ids, data, rng), project(now, data, rng)])
        write_image(folder/"goruntuler"/(stem+".jpg"), pair, quality=90)
        (folder/"etiketler"/(stem+".txt")).write_text(" ".join(map(str, labels(ids, now)))+"\n", encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("archive", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("split", choices=["val", "test"])
    args = p.parse_args()
    generate(args.archive, args.out, args.split)
