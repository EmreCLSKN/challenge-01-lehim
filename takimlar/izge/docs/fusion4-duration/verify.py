"""Recompute LR48 training agreement and the predeclared decision."""
import json
from pathlib import Path

if not __debug__:
    raise RuntimeError("Assertions required")

root = Path(__file__).parent
report = root.with_suffix(".md").read_text()
data = json.loads((root / "evidence.json").read_text())
assert (data["frames"], data["score"], data["iou"]) == (939, 0.35, 0.5)
old, new = [data["runs"][k] for k in ("32", "48")]
for epoch, row in ((32, old), (48, new)):
    assert all(type(v) is int and v >= 0 for v in row.values())
    assert (row["reference"], row["small_n"]) == (5198, 189)
    m, u, s = row["matched"], row["unmatched"], row["small"]
    assert u == row["duplicate"] + row["near_box"] + row["low_overlap"]
    assert s <= min(m, 189) and m - s <= 5198 - 189 and m + u > 0
    line = (
        f"| {epoch} | {m:,} | {u:,} | {row['ignored']:,} | {m/(m+u):.2%} | "
        f"{m/5198:.2%} | {s} | {s/189:.2%} |"
    )
    assert report.splitlines().count(line) == 1
    print(line)
for key, field, n in (("overall", "matched", 5198), ("small", "small", 189)):
    p = data["paired"][key]
    assert min(p.values()) >= 0 and sum(p.values()) <= n
    assert p["kept"] + p["lost"] == old[field]
    assert p["kept"] + p["gained"] == new[field]
for group in data["camera_groups"].values():
    assert min(group.values()) >= 0 and sum(group.values()) == 10
r = data["prior_precision"]
assert 0 <= r["recovered_to_e32_or_higher"] <= r["improved_vs_lr48"] <= r["previous_regressions"] == 4
assert (old["matched"], old["unmatched"], old["small"]) == (3025, 1624, 113)
assert m * 1624 > 3025 * u and m >= 3025 and s >= 113
assert u - 1624 == 121
print("48 epochs pass the primary criteria. Unmatched count increased by 121.")
