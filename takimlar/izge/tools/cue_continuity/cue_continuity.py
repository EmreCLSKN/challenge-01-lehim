def spans(rows):
    seen = set()
    result = []
    last = None
    for seq, t, count in rows:
        if (
            any(type(x) is not int for x in (seq, t, count))
            or seq < 1
            or t < 0
            or count < 0
        ):
            raise ValueError("Invalid observation")
        duplicate = seq in seen
        seen.add(seq)
        if count != 1 or duplicate:
            last = None
            continue
        if last is None or seq != last[0] + 1 or t <= last[1]:
            result.append(0)
            start = t
        result[-1] = t - start
        last = (seq, t)
    return result
