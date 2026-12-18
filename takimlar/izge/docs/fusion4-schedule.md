# Fusion4 precision and recall at a fixed score

## Why change the experiment?

Fusion4 predicts centers on a four-pixel grid. BG025 and BG050 label two background loss weights. E32 keeps the BG025 weight and doubles training from 16 to 32 epochs.

The initial Fusion4 experiment found that giving supervised background cells a weight of 0.25 increased recall. Doubling that weight to 0.50 reduced matches in all ten training camera groups. BG050 removed 1,030 unmatched predictions but also lost 1,167 matches in aggregate. The loss included 29 small boxes. We rejected that change and tested a longer training schedule at the original weight.

## Protocol

All runs used the same parent checkpoint, stride-4 detector, 512 × 288 grayscale input, seed, batch size, augmentation, regression loss and decoding. Each started from the same parent. E32 extended training and the cosine learning rate schedule together. We selected the last epoch in advance. The architecture and exported tensor shapes stayed fixed.

The 939 training frames contain 5,198 automatically generated reference boxes, including 189 smaller than 1% of a frame. At score 0.35 we greedily match predictions to unused references at IoU ≥ 0.50. We exclude remaining predictions overlapping uncertain regions at IoU ≥ 0.50. Precision divides matches by matches plus unmatched predictions. Recall divides matches by reference count.

To replace BG025 as the training comparator, a run must exceed 2,561 / 4,063 precision and match at least 2,561 references overall and 81 small references. We use exact counts before rounding.

## Results

| Run | Background weight | Epochs | Matches | Unmatched | Precision | Recall | Small matches | Small recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BG025 | 0.25 | 16 | 2,561 | 1,502 | 63.03% | 49.27% | 81 | 42.86% |
| BG050 | 0.50 | 16 | 1,394 | 472 | 74.71% | 26.82% | 52 | 27.51% |
| E32 | 0.25 | 32 | 2,684 | 1,516 | 63.90% | 51.64% | 91 | 48.15% |

### Where predictions went unmatched

The highest IoU with any reference classifies each remaining prediction. A duplicate overlaps a previously assigned reference by at least 0.50. A near miss has IoU from 0.25 up to but excluding 0.50. Low overlap also includes potential omissions in automatic labels. The excluded column is outside the precision denominator.

| Run | Duplicate | Near miss | Low overlap | Excluded |
| --- | ---: | ---: | ---: | ---: |
| BG025 | 144 | 484 | 874 | 1,376 |
| BG050 | 32 | 153 | 287 | 630 |
| E32 | 126 | 479 | 911 | 1,464 |

### Same reference boxes, BG025 to E32

A gain means E32 alone matched the reference. A loss means BG025 alone matched it. These are per-frame boxes and do not identify individual animals.

| Subset | Both | Gained | Lost | Neither |
| --- | ---: | ---: | ---: | ---: |
| Overall | 2,413 | 271 | 148 | 2,366 |
| Small | 76 | 15 | 5 | 93 |

E32 matched more references in 9 camera groups, fewer in 0 and the same number in 1. The groups share the training distribution.

## Decision

Use **E32** as the training comparator.

E32 clears all three thresholds. Matches rose by 123 while unmatched predictions also rose by 14. Precision improved because matches grew faster. E32 lost five previously matched small references and gained 15. The additional 37 low-overlap predictions warrant follow-up even though duplicates and near misses declined.

These results measure agreement with automatic training labels from a single seed. Label omissions and overfitting can change these numbers. They do not establish independent accuracy, alarm quality, or O1 latency. No production change follows from this decision.

Repeat the paired schedules with another seed and track the absolute unmatched count alongside precision. Require independent accuracy checks and an integrated O1 run before considering promotion.

Run `python3 -B takimlar/izge/docs/fusion4-schedule/verify.py` from the repository root to check the [aggregate counts](fusion4-schedule/evidence.json), reproduce the percentages and verify the decision. The verifier operates on aggregates only.
