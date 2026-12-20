"""Select the operating point using validation pairs only. Never tune on test-seti."""
import argparse
from pathlib import Path
import sys
import cv2
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from evaluate import samples, stats, pixels  # noqa: E402
from core import Engine, classify, ROOT  # noqa: E402


def validation_pairs(folder):
    """Use both the original pair and one deterministic low-bandwidth camera view."""
    rng = np.random.default_rng(20261215)
    for _, ref, now, y in samples(folder):
        yield ref, now, y
        x = np.linspace(-1, 1, now.shape[1])
        v = np.linspace(-1, 1, now.shape[0])[:, None]
        angle = rng.uniform(0., np.pi*2)
        axis = np.sin(angle)*v + np.cos(angle)*x - rng.uniform(-.5, .5)
        gain = 1. - rng.uniform(.2,.4)/(1 + np.exp(-8*axis))
        scaled = cv2.resize(np.uint8(now*gain[..., None]), (192,144), interpolation=cv2.INTER_AREA)
        jpeg = cv2.imencode(".jpg", scaled, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(55,81))])[1]
        yield ref, cv2.imdecode(jpeg, cv2.IMREAD_COLOR), y


def search(folder, model=None):
    if folder.resolve() == (ROOT/"test-seti").resolve():
        raise ValueError("Doğrulama için ayrı veri gerekiyor.")
    net = Engine("opencv", model=model)
    records = []
    for ref, now, y in validation_pairs(folder):
        a, b = pixels(ref), pixels(now)
        r, c = net.encode(ref), net.encode(now)
        pred, dist = classify(r, c, threshold=2.)
        records.append([y, pred, dist.diagonal() * (r.occupied & c.occupied),
                        (1-a).mean(1), (1-b).mean(1), abs(a-b).mean(1)])
    y, occupancy, dist, a, b, diff = np.array(records).transpose(1, 0, 2)
    def score(pred):
        m, _ = stats(y.astype(int), pred.astype(int))
        return (round(m["hata_makro_f1"], 6), round(m["tam_eslesme"], 6),
                -m["kacan_kit"], -m["yanlis_alarm"])
    candidates = [(score(np.where((occupancy == 0) & (dist > t), 3, occupancy)), float(t))
                  for t in np.arange(5, 41)/100]
    print("CNN (max F1)", max(candidates))
    # For deployment prioritize catching incomplete kits, with <= 1 false alarm
    # across the 72 good views. Ties prefer higher F1, then the lower threshold.
    eligible = [(s, t) for s, t in candidates if -s[3] <= 1]
    if eligible:
        best = max(eligible, key=lambda pair: (pair[0][2], pair[0][0], pair[0][1], -pair[1]))
        print("CNN (operating point)", best)
    else:
        print("CNN: no threshold meets the false alarm budget")
    print("Pixel MAE", max((score(np.select([(a >= v) & (b < v), (a < v) & (b >= v),
                                             (a >= v) & (b >= v) & (diff >= d)], [1, 2, 3], default=0)), d, v)
                           for d in np.arange(1, 31)/200 for v in np.arange(1, 16)/200))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("val", type=Path)
    p.add_argument("--model", type=Path)
    args = p.parse_args()
    search(args.val, args.model)
