# Detector decision · 18 December 2026

**First experiment.** We retained Merkez512 as the initial development baseline. Fusion4 BG025 matched 560 more teacher boxes than Merkez512 and produced 572 more unmatched predictions. That trade-off warrants a follow-up experiment before a change to the O1 pipeline.

## What changed

Merkez512 predicts one center per 8 × 8 pixel cell. Fusion4 combines shallow and deep features and predicts four centers per original cell, spaced four pixels apart. The finer grid could separate animals whose centers fall in the same cell. It also creates many more background positions.

Both Fusion4 runs started from the same Merkez512 checkpoint and used the same training frames, seed, augmentation, batch size and 16 additional epochs. BG025 changed only the classification loss weight of supervised background cells from 1 to 0.25. The positive, ignored and box regression terms stayed fixed. Comparing the two Fusion4 runs isolates the weighting change. Comparing either with the parent also includes extra training.

## Training agreement

The reference contains 5,198 automatic boxes on 939 training frames. Of those boxes, 189 cover less than 1% of a frame. All three diagnostics use a score threshold of 0.35 and one-to-one matching at IoU ≥ 0.50. After suppression, unmatched detections overlapping an uncertain region at IoU ≥ 0.50 are excluded. The parent demo used a different score threshold of 0.30.

| Detector | Matched | Unmatched | Precision | Recall | Small matches | Small recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Merkez512 | 2,001 | 930 | 68.27% | 38.50% | 56 | 29.63% |
| Fusion4 | 580 | 116 | 83.33% | 11.16% | 31 | 16.40% |
| Fusion4 BG025 | 2,561 | 1,502 | 63.03% | 49.27% | 81 | 42.86% |

The first Fusion4 model scored higher on precision while missing most reference boxes. BG025 recovered coverage, including 25 additional small matches over the parent. Some unmatched predictions may correspond to real animals missing from the automatic labels. These measurements cannot establish field accuracy, real alert frequency or emergency detection. Neither new head has an integrated O1 timing result.

## Next decision

Test a background weight of 0.50 with the remaining settings fixed. Check whether precision recovers toward the parent while overall and small-box recall stay above it. Before considering a switch, require independent, camera-separated evidence and full-pipeline O1 timing against the 500 ms P95 target. No model was promoted.

Run `python3 -B takimlar/izge/docs/fusion4-grid/verify.py` from the repository root to check the table and decision arithmetic against the [aggregate counts](fusion4-grid/evidence.json). This verifies arithmetic only. Training data and model files remain local.
