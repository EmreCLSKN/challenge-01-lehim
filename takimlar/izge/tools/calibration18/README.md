# Barn-v1 blind calibration

Keep unmatched and disputed boxes out of training. Retain both revisions. An omitted box must not become a background target.

| Calibration | Primary | Blind | Matched | All flags agree | Primary only | Blind only |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 16 | 19 | 16 | 14 | 0 | 3 |
| 2 | 8 | 11 | 8 | 7 | 0 | 3 |
| 3 | 27 | 26 | 24 | 23 | 3 | 2 |
| 4 | 12 | 14 | 11 | 11 | 1 | 3 |

In the fourth check, all 11 matched pairs agreed on all three flags. One of the 12 primary boxes lacked a match at IoU 0.50, so the full-frame gate stayed closed. Excluding that box from training does not change the original denominator.

Across the four checks, 55 of 59 matched pairs agreed. The 4 primary-only and 11 blind-only boxes need separate review. Neither pass is human ground truth. Accuracy and recall were not measured. Calibration contributed zero production frames.

Run `python3 takimlar/izge/tools/calibration18/verify.py` from the repository root. Rows store the check number, primary count, blind count, matched count, agreement count and production credit. Totals report matches, agreements, disagreements, primary-only and blind-only counts. The tests check arithmetic and duplicate IDs, without recomputing geometry.
