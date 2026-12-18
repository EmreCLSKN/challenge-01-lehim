from collections import defaultdict
from statistics import fmean


def weights(rows):
    cells = defaultdict(list)
    rows = list(rows)
    for group, label, p in rows:
        if not group or label not in (0, 1) or not 0 <= p <= 1:
            raise ValueError("Invalid support")
        cells[group, label].append(p)
    means = {k: fmean(v) for k, v in cells.items()}
    return [1 + 0.5 * (p - means[group, label]) for group, label, p in rows]
