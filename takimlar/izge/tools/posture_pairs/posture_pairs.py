def compare(baseline, x1, y1, x2, y2):
    arms = (x1, y1, x2, y2)
    if not baseline or any(a.keys() != baseline.keys() for a in arms):
        raise ValueError("Unpaired crops")
    if any(v not in (0, 1) for a in (baseline, *arms) for v in a.values()):
        raise ValueError("Expected binary decisions")

    def disagreements(a, b):
        return sum(a[k] != v or b[k] != v for k, v in baseline.items())

    return (
        disagreements(x1, y1),
        disagreements(x2, y2),
        sum(all(a[k] != v for a in arms) for k, v in baseline.items()),
    )
