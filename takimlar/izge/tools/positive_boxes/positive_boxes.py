from math import isfinite, fsum


def positive_loss(rows):
    terms = []
    for state, errors in rows:
        if state in ("ignore", "unlabeled"):
            continue
        if state != "positive" or len(errors) != 4 or not all(map(isfinite, errors)):
            raise ValueError("Invalid assigned target")
        terms.extend(0.5 * x * x if abs(x) < 1 else abs(x) - 0.5 for x in errors)
    return fsum(terms) / len(terms) if terms else None
