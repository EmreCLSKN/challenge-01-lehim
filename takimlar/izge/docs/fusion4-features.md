# Fusion4 on fixed cameras · scale and feature learning

## Why test two alternatives?

Fusion4 predicts centers on a four-pixel grid. E32 uses a background loss weight of 0.25. LR48 refers to the initial learning rate of 0.00048. All three runs used 32 epochs.

The 32-epoch E32 training comparator improved recall, with 14 extra unmatched predictions. We tried two separate changes against that same comparator. Each run began from the same parent checkpoint.

- **S10** narrowed the base scale interval to 0.90–1.10 from 0.73–1.39. This reduces cropping and padding but also reduces scale diversity. S10 gained 172 matches at the cost of 174 more unmatched predictions. Precision decreased in nine of ten training camera groups. We rejected this change.
- **LR48** restored the original E32 scale range and raised the initial learning rate of the inherited feature layers from 0.00012 to 0.00048. The prediction head rate stayed at 0.0018. The question was whether allowing those layers to adapt faster would improve localization and reduce confusion.

## Comparison rule

All runs used the same architecture, 512 × 288 grayscale input, fixed seed, batch size, training frames and cosine schedule duration. The final checkpoint at epoch 32 was chosen in advance. Each run used 939 frames with 5,198 automatic training references including 189 small boxes occupying less than 1% of a frame.

At score 0.35, each prediction can match one unused reference at IoU ≥ 0.50. We exclude remaining predictions that overlap uncertain regions at IoU ≥ 0.50. Precision divides matches by matches plus unmatched predictions. Overall and small recall use the respective reference counts.

A candidate must exceed 2,684 / 4,200 precision and retain at least 2,684 total and 91 small matches to become the training comparator. A separate goal is fewer than 1,516 unmatched predictions. The verifier uses integer counts before rounding.

## Results

| Run | Matches | Unmatched | Excluded | Precision | Recall | Small matches | Small recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| E32 | 2,684 | 1,516 | 1,464 | 63.90% | 51.64% | 91 | 48.15% |
| S10 | 2,856 | 1,690 | 1,588 | 62.82% | 54.94% | 94 | 49.74% |
| LR48 | 3,025 | 1,624 | 1,755 | 65.07% | 58.20% | 113 | 59.79% |

### Paired matches against E32

A gain is a reference matched only by the candidate. A loss is one matched only by E32. The same animal can appear in multiple frames.

| Run | Reference set | Kept | Gained | Lost | Neither |
| --- | --- | ---: | ---: | ---: | ---: |
| S10 | Overall | 2,538 | 318 | 146 | 2,196 |
| S10 | Small | 85 | 9 | 6 | 89 |
| LR48 | Overall | 2,483 | 542 | 201 | 1,972 |
| LR48 | Small | 85 | 28 | 6 | 70 |

### Training camera groups

Counts describe the direction of the change from E32 within each group. Small recall is undefined for groups without small references. Camera groups are part of the same training data.

| Run | Measure | Increased | Decreased | Tied | Undefined |
| --- | --- | ---: | ---: | ---: | ---: |
| S10 | Precision | 1 | 9 | 0 | 0 |
| S10 | Recall | 8 | 2 | 0 | 0 |
| S10 | Small recall | 3 | 2 | 2 | 3 |
| S10 | Unmatched count | 9 | 1 | 0 | 0 |
| LR48 | Precision | 6 | 4 | 0 | 0 |
| LR48 | Recall | 9 | 0 | 1 | 0 |
| LR48 | Small recall | 5 | 0 | 2 | 3 |
| LR48 | Unmatched count | 8 | 2 | 0 | 0 |

## Decision

Use **LR48** as the training comparator.

LR48 passed all three primary criteria. Nine camera groups gained matches and one tied. Precision increased in six groups and declined in four. The net gain of 22 small matches includes six references lost and 28 gained.

The secondary target remains open. Unmatched predictions rose by 108, including a net increase of 107 predictions with best reference IoU below 0.25. Near misses at IoU from 0.25 to below 0.50 declined by one. Duplicates overlapping an already matched reference at IoU ≥ 0.50 rose by two. Matches grew faster than unmatched predictions, which explains the higher precision.

## Limitations and next test

These are single-seed, in-sample comparisons against automatic labels. Teacher omissions can contribute to unmatched counts. We have no independent evidence here for field accuracy, risk-event detection or O1 timing. No model is promoted.

Repeat the E32 and LR48 comparison with another seed before attributing the effect to the learning rate across runs. Track low-overlap predictions and the four groups with lower precision. Require independent accuracy checks and an integrated O1 run before considering deployment.

Run `python3 -B takimlar/izge/docs/fusion4-features/verify.py` from the repository root to reproduce the rates and decision using the [aggregate snapshot](fusion4-features/evidence.json). The camera directions are aggregate observations. They cannot be reconstructed from global counts alone.
