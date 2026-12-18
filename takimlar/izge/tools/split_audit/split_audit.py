def audit(rows):
    sources = {}
    groups = {}
    for r in rows:
        if r["kind"] in ("review", "revision"):
            continue
        if (
            r["kind"] != "original"
            or r["split"] not in ("train", "validation", "test")
            or type(r["accepted"]) is not bool
        ):
            raise ValueError("Unknown record")
        key, group, split = r["key"], r["group"], r["split"]
        if not all(isinstance(v, str) and v.strip() for v in (key, group)):
            raise ValueError("Missing identity")
        if groups.setdefault(group, split) != split:
            raise ValueError("Dependency crosses splits")
        entry = (group, split, r["accepted"])
        if sources.setdefault(key, entry) != entry:
            raise ValueError("Conflicting source")
    return len(sources), sum(s == "train" and a for _, s, a in sources.values())
