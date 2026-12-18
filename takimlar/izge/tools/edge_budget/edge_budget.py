from math import isfinite
from statistics import median


def summarize(reference, candidate):
    if not reference or reference.keys() != candidate.keys():
        raise ValueError("Unpaired samples")
    times = sorted(ms for ms, _ in candidate.values())
    if not all(isfinite(t) and t >= 0 for t in times):
        raise ValueError("Invalid elapsed time")
    i, r = divmod(95 * (len(times) - 1), 100)
    p95 = times[i] + (times[min(i + 1, len(times) - 1)] - times[i]) * r / 100
    return dict(
        n=len(times),
        p50_ms=median(times),
        p95_ms=p95,
        on_time=sum(t <= 500 for t in times),
        matched=sum(reference[k] == v[1] for k, v in candidate.items()),
    )
