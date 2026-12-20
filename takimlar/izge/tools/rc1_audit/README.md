# RC1 evidence audit

**Keep D3 for recorded playback.** On a partial teacher reference, WS10 recovered four more small boxes than WS9 at a shared precision proxy floor, but lost 89 matches overall and 11 lying matches. Neither result establishes field accuracy. This tool checks those trade-offs without changing the detector, tracker, mask policy or official scoring entry point.

The [20 December snapshot](evidence.json) contains aggregate counts, model shapes and measurement summaries. The [auditor](audit.py) recomputes derived ratios and validates the accounting. It does not need model files, annotated boxes, images, raw logs, network access or a board.

## Reproduce from the repository root

Use Python 3.10 or later. All dependencies are in the standard library. The figure command expects a new output directory and refuses to overwrite an existing one.

```sh
python3 -B takimlar/izge/tools/rc1_audit/test_audit.py
python3 -B takimlar/izge/tools/rc1_audit/audit.py
python3 -B takimlar/izge/tools/rc1_audit/audit.py --json
python3 -B takimlar/izge/tools/rc1_audit/audit.py --figures rc1-figures
```

[Five Turkish figures](figures.py) reproduce the architecture, board timings, detector comparison, training history and mask scheduling plot. The audit reports stored quantiles and AP. Recalculating them from individual outputs requires the original local records.

## Which measurements belong together?

| Input and protocol | Question | Result |
|---|---|---|
| 76 recorded frames across seven clips, same order in each CPU run | How long did the two full pipelines take? | P95 was 597.632 ms for D3 and 963.362 ms for WS5. |
| 482 validation frames with 2,685 partial teacher boxes | How often did the detector recover a reference? | At the common floor, WS9 recovered 2,177 and WS10 recovered 2,088. |
| Stored mask candidates for the same 76 input positions, fixed tracks | What changes when six region slots are redistributed? | The 4+2 split preserved every eligible two-second window in both replays. |
| 67 frames in the local playback subset | Does every observed track have a contour after filling the cache? | 981/981 D3 and 652/652 WS5 observations, with 287 extra local computations. |

A track can contribute many observations. A missed animal may never produce a track. Full contour coverage cannot measure detection recall, identity accuracy or boundary IoU. No full-coverage board time was measured.

## Board timing

D3 used E22 at 0.30. The comparison used the WS5 detector at 0.25. Both ran ONNX Runtime on the O1 CPU with four detector threads. Each frame includes PNG reading and verification, detection, tracking, C5W posture and up to six SEG18 masks. Each track was scored for posture at that step. The interval excludes session startup, transport and display. Do not pool this sample with older runs that cached posture or skipped frames.

| Observed quantity | D3 | WS5 |
|---|---:|---:|
| Total P50 / P95 / maximum, ms | 541.003 / 597.632 / 609.716 | 923.379 / 963.362 / 983.006 |
| Frames over 500 / 1,000 ms | 62 / 0 | 76 / 0 |
| Detector P95, ms | 118.340 | 590.546 |
| Posture P95, ms | 305.305 | 209.723 |
| Confirmed track observations | 1,111 | 750 |
| Posture unknown below 0.85 | 488 | 366 |
| Mask calls / accepted contours | 414 / 414 | 414 / 414 |
| Peak worker RSS, MiB | 84.94 | 140.28 |

The first frame after each reset had no eligible track. The other 69 frames each used all six slots. Per-stage percentiles cannot be added. Total P95 was interpolated at zero-based rank `0.95 × (76 − 1)` in sorted per-frame totals. These are two individual runs on recorded input. The 500 and 1,000 ms marks are reference periods, not pass criteria or evidence of sustained camera operation.

## Validation and failure attribution

S1 fold 2 uses score-ordered one-to-one matching at IoU ≥ 0.50. Unmatched predictions overlapping an ignore region by IoU > 0.30 are excluded. Other unmatched predictions are unjudged. Define `proxy = matched / (matched + unjudged)`. This conservative proxy treats every unjudged prediction as a cost. The reference is incomplete and may itself be wrong.

The fixed 0.25 comparison differs from the common-floor sweep. The latter chooses the most matches with `3644 × matched ≥ 2024 × (matched + unjudged)`, grouping equal scores. Selection and reporting use the same fold. These operating points are diagnostic, with no independent generalization claim.

| Model | Matches at 0.25 | Floor threshold | Matches at floor | Small / 135 | Lying / 346 | AP50 |
|---|---:|---:|---:|---:|---:|---:|
| WS5 | 2,024 | 0.249963 | 2,025 | 19 | 251 | 0.62837 |
| WS7 | 2,176 | 0.327787 | 1,994 | 28 | 249 | 0.61531 |
| WS8 | 1,887 | 0.167282 | 2,112 | 42 | 263 | 0.63105 |
| WS9 | 1,904 | 0.147183 | 2,177 | 45 | 253 | 0.65980 |
| WS10 | 1,844 | 0.167120 | 2,088 | 49 | 242 | 0.63917 |

Small boxes occupy less than 1% of the image. Small and lying subsets can overlap. In WS10 at 0.25, the 135 small boxes split into 35 matches, 97 low scores, two localization failures and one assignment conflict. This attribution was unavailable for E22. A missing measurement stays null.

The detector plot uses 41 sampled pairs of reference recall and precision proxy per displayed curve. Its squares come from the full sweep. Do not recompute AP from the sampled points. The training table stores epoch, training box loss, validation box loss and trainer mAP50 for the first ten archived epochs. The trainer score and the independent reference evaluation have different protocols.

## Selection and coverage

A quota `4+2` means up to four slots prioritizing continuity, then the remaining slots by overlap. The high-overlap counter uses intersection divided by the smaller box area ≥ 0.40. An eligible observation has confidence ≥ 0.40 and overlap below that cutoff. A link also requires uninterrupted timing, the same track, IoU ≥ 0.30 and a margin ≥ 0.10 over the strongest alternative. A full window has five accepted observations separated by four 0.5 s steps. Adjacent windows may share observations.

Under 6+0, D3 retained 72/72 eligible adjacent pairs and WS5 retained 138/139. Under 4+2 those counts fell to 71 and 134, while all 18 and 65 eligible windows remained full. The overlap-only 0+6 policy had zero full eligible windows. This result depends on the quality filter. It does not establish that masks in crowded regions failed.

The tool compares the recorded alternatives and does not apply them. The local all-track view fills previously missing cache entries on the Mac. It is not a measurement of an all-track pipeline on O1. A separate held-out comparison with human-reviewed misses, identities and contours is needed before advancing a model.
