"""Check the published aggregates with Python's standard library."""
import json
from pathlib import Path

if not __debug__:
    raise RuntimeError("Run without optimization")

data = json.loads(Path(__file__).with_name("evidence.json").read_text())
assert (data["frames"], data["boxes"], data["small_boxes"]) == (939, 5198, 189)
assert data["score"] == 0.35 and data["iou"] == 0.50
rows = data["runs"]
ref = rows["BG025"]
assert (ref["matched"], ref["unmatched"], ref["small"]) == (2561, 1502, 81)


def prefer(row):
    return (
        row["matched"] * ref["unmatched"] > ref["matched"] * row["unmatched"]
        and row["matched"] >= ref["matched"]
        and row["small"] >= ref["small"]
    )


for name in ("BG025", "BG050", "E32"):
    r = rows[name]
    assert all(isinstance(v, int) and v >= 0 for v in r.values())
    assert r["duplicate"] + r["near_box"] + r["low_overlap"] == r["unmatched"]
    m, u, s = r["matched"], r["unmatched"], r["small"]
    assert s <= min(data["small_boxes"], m) and m <= data["boxes"]
    assert m - s <= data["boxes"] - data["small_boxes"]
    print(name, f"precision {m/(m+u):.2%} recall {m/5198:.2%} small {s/189:.2%}")

for key, field in (("overall", "matched"), ("small", "small")):
    p = data["paired"][key]
    assert all(isinstance(v, int) and v >= 0 for v in p.values())
    assert p["kept"] + p["lost"] == ref[field]
    assert p["kept"] + p["gained"] == rows["E32"][field]
    assert sum(p.values()) <= data["small_boxes" if key == "small" else "boxes"]

assert data["groups"] == data["bg050_fewer"] == 10
assert 0 <= data["e32_more"] <= 10 - data["e32_fewer"] <= 10
assert not prefer(rows["BG050"])
decision = "E32" if prefer(rows["E32"]) else "BG025"
assert data["training_comparator"] == decision
print("Training comparator", decision)
