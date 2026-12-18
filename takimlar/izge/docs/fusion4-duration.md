# Fusion4 LR48 training duration

**Use 48 epochs for the next training comparison.** The longer schedule gained 326 matches, including ten more small matches in aggregate. The secondary goal of reducing unmatched predictions remains open.

## Controlled change

LR48 refers to the inherited feature layers' initial learning rate of 0.00048. Both runs started from the same Merkez512 checkpoint. We extended the training duration and cosine learning rate horizon together from 32 to 48 epochs. The final checkpoint was chosen in advance. Both runs kept seed 1813, batch size 16, the 0.0018 prediction head rate, augmentation, loss and model architecture fixed.

We used the same 939 training frames with 5,198 automatic references. Of these, 189 cover less than 1% of a frame. Predictions at score 0.35 or higher match an unused reference greedily at IoU ≥ 0.50. Remaining predictions overlapping an uncertain region at IoU ≥ 0.50 are excluded. The precision denominator includes matches and unmatched predictions. Recall uses the corresponding reference count.

## Results

| Epochs | Matches | Unmatched | Excluded | Precision | Recall | Small matches | Small recall |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 3,025 | 1,624 | 1,755 | 65.07% | 58.20% | 113 | 59.79% |
| 48 | 3,351 | 1,745 | 1,979 | 65.76% | 64.47% | 123 | 65.08% |

The 48-epoch run exceeded 3,025 / 4,649 precision and retained at least 3,025 overall and 113 small matches. Of the references matched by the 32-epoch run, 2,881 remained matched and 144 were lost. The longer run gained 470 new matches. Among the small references it kept 104, lost nine and gained 19.

All ten training camera groups gained matches. Precision rose in seven and fell in three. Seven groups had small references. Small recall rose in four, fell in one and tied in two. When the initial feature learning rate rose from 0.00012 (E32) to 0.00048 (LR48), four groups had lost precision. Two of those four improved with longer training, and one reached or exceeded its E32 precision.

Unmatched predictions increased by 121. Predictions with best reference IoU below 0.25 increased by 125. Those from 0.25 up to but excluding 0.50 increased by seven. Duplicates overlapping an already assigned reference at 0.50 or higher decreased by 11.

## Limits and next test

These results describe one seed and agreement with automatic training labels. Repeated views, incomplete labels and overfitting limit interpretation. An unmatched prediction cannot establish a false alarm. No independent accuracy, emergency detection or O1 performance claim follows from this comparison.

Repeat the paired schedules with a second seed. Investigate low-overlap predictions and check the camera groups that still trail their earlier precision. Independent accuracy tests and an integrated O1 benchmark remain prerequisites for deployment.

Run `python3 -B takimlar/izge/docs/fusion4-duration/verify.py` to reproduce the table and selection decision from the [aggregate evidence](fusion4-duration/evidence.json). Camera directions and paired matches are recorded aggregates. Global totals alone cannot reproduce them.
