"""Aynı fotoğrafı tekrar kullanmadan, elektronik parça sınıflarını karşılaştır."""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import zipfile

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "training")]
from bench import labels
from core import Engine, classify
from evaluate import stats, baseline
from photo_pairs import project, SHA


def examples(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA:
        raise ValueError("Gray3.zip SHA256 eşleşmedi.")
    with zipfile.ZipFile(path) as z:
        files = sorted(n for n in z.namelist() if n.endswith(".png"))
        data = [cv2.imdecode(np.frombuffer(z.read(n), np.uint8), 0) for n in files]
        if np.shape(data) != (1734, 30, 30):
            raise ValueError("Gray3 veri yapısı beklenenden farklı.")
    # Yalnızca mevcut fotoğraf test havuzu. Her çekim bu deneyde en çok bir kez kullanılır.
    pool = np.random.default_rng(4242)
    order = np.stack([pool.permutation(578)[:384] + 578*k for k in range(3)])
    used = set()
    chunks = []
    for row in order:
        fresh = []
        for index in row:
            digest = hashlib.sha256(data[index].tobytes()).digest()
            if digest not in used:
                fresh.append(index)
                used.add(digest)
        if len(fresh) < 360:
            raise ValueError("En az 360 benzersiz fotoğraf gerekli.")
        chunks.append(fresh[:360])
    chunks = np.array(chunks)
    rng = np.random.default_rng(94723)
    for k in range(3):
        rng.shuffle(chunks[k])
    for i in range(72):
        slots = rng.permutation([0, 0, 1, 1, 2, 2, -1, -1, -1, -1, -1, -1])
        actual = slots.copy()
        a = rng.choice(np.flatnonzero(slots >= 0))
        b = rng.choice(np.flatnonzero((slots >= 0) & (slots != slots[a])))
        h = rng.choice(np.flatnonzero(slots < 0))
        case = ("ok", "ok", "missing", "extra", "swap", "wrong", "move", "mixed")[i % 8]
        if case in ("missing", "mixed"):
            actual[a] = -1
        if case in ("wrong", "mixed"):
            actual[b] = (slots[b] + rng.integers(1, 3)) % 3
        if case in ("extra", "mixed"):
            actual[h] = rng.choice([c for c in range(3) if (actual == c).sum() < 3])
        if case == "swap":
            actual[a], actual[b] = actual[b], actual[a]
        if case == "move":
            actual[h], actual[a] = slots[a], -1
        pair = []
        # Her sınıf için iki referans, en çok üç kontrol kırpımı.
        for side, classes in enumerate((slots, actual)):
            ids = np.full(12, -1, dtype=int)
            for group in range(3):
                positions = np.flatnonzero(classes == group)
                start = 5*i+2*side
                assert len(positions) <= (2 if not side else 3)
                ids[positions] = chunks[group, start:start+len(positions)]
            pair.append(project(ids, data, rng))
        ok, jpeg = cv2.imencode(".jpg", np.hstack(pair), [cv2.IMWRITE_JPEG_QUALITY, 90])
        if not ok:
            raise ValueError("JPEG yazılamadı.")
        ref, now = np.hsplit(cv2.imdecode(jpeg, cv2.IMREAD_COLOR), 2)
        yield ref, now, labels(slots, actual)


def measure(path, model=None, threshold=None):
    engine = Engine("opencv", model=model)
    truth, pred, naive = [], [], []
    for ref, now, expected in examples(path):
        options = {} if threshold is None else {"threshold": threshold}
        result, _ = classify(engine.encode(ref), engine.encode(now), **options)
        truth.append(expected)
        pred.append(result)
        naive.append(baseline(ref, now))
    report, matrix = stats(truth, pred)
    return {"cift": len(pred), "model": report, "karisiklik": matrix,
            "piksel_makro_f1": stats(truth, naive)[0]["hata_makro_f1"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Orijinal Gray3.zip")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--esik", type=float)
    args = parser.parse_args()
    print(json.dumps(measure(args.archive, args.model, args.esik), indent=2, ensure_ascii=False))
