"""Recompute the decision using only the sanitized counts."""
import json
from pathlib import Path

if not __debug__:
    raise RuntimeError("Enable assertions")

data = json.loads(Path(__file__).with_name("evidence.json").read_text())
assert (data["frames"], data["boxes"], data["small_boxes"]) == (939, 5198, 189)
assert (data["score"], data["iou"]) == (0.35, 0.50)
runs = data["runs"]
ref = runs["E32"]
assert (ref["matched"], ref["unmatched"], ref["small"]) == (2684, 1516, 91)


def prefer(row):
    return (
        row["matched"] * ref["unmatched"] > ref["matched"] * row["unmatched"]
        and row["matched"] >= ref["matched"]
        and row["small"] >= ref["small"]
    )


for name in ("E32", "S10", "LR48"):
    row = runs[name]
    assert all(type(v) is int and v >= 0 for v in row.values())
    m, u, s = row["matched"], row["unmatched"], row["small"]
    assert u == row["near_box"] + row["low_overlap"] + row["duplicate"]
    assert s <= min(m, 189) and m - s <= 5198 - 189 and m + u > 0
    print(name, f"precision {m/(m+u):.2%} recall {m/5198:.2%} small {s/189:.2%}")
    if name == "E32":
        continue
    for key, field, n in (("overall", "matched", 5198), ("small", "small", 189)):
        pair = data["paired"][name][key]
        assert all(type(v) is int and v >= 0 for v in pair.values())
        assert pair["kept"] + pair["lost"] == ref[field]
        assert pair["kept"] + pair["gained"] == row[field]
        assert sum(pair.values()) <= n
    for key in ("matched", "small", "precision", "unmatched"):
        groups = data["camera_groups"][name][key]
        assert all(type(v) is int and v >= 0 for v in groups.values())
        assert sum(groups.values()) == 10
    print("Fewer unmatched than E32", u < ref["unmatched"])

assert data["camera_groups"]["S10"]["precision"]["down"] == 9
assert not prefer(runs["S10"])
choice = "LR48" if prefer(runs["LR48"]) else "E32"
assert choice == data["training_comparator"]
print("Training comparator", choice)
