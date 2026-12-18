"""Verify the published detector comparison using only aggregate counts."""
import json
from pathlib import Path

folder = Path(__file__).resolve().parent
data = json.loads((folder / "evidence.json").read_text())
report = folder.with_suffix(".md").read_text()
assert data["scope"] == "training_only_teacher_agreement"
n, small = data["boxes"], data["small_boxes"]
assert (n, small, data["frames"]) == (5198, 189, 939)
assert (data["score"], data["iou"], data["small_area_fraction_below"], data["epochs"]) == (
    0.35, 0.50, 0.01, 16
)
counts = data["counts"]
assert set(counts) == {"Merkez512", "Fusion4", "Fusion4 BG025"}
for name, row in counts.items():
    tp, fp, hit = row["tp"], row["fp"], row["small_tp"]
    assert 0 <= hit <= min(small, tp) and 0 < tp <= n and fp >= 0
    expected = (
        f"| {name} | {tp:,} | {fp:,} | {tp / (tp + fp):.2%} | "
        f"{tp / n:.2%} | {hit} | {hit / small:.2%} |"
    )
    assert report.splitlines().count(expected) == 1, name
for key, phrase in (
    ("tp", "more teacher boxes"),
    ("fp", "more unmatched predictions"),
    ("small_tp", "additional small matches"),
):
    delta = counts["Fusion4 BG025"][key] - counts["Merkez512"][key]
    assert f"{delta} {phrase}" in report
print("Verified three rows and three changes against aggregate counts.")
