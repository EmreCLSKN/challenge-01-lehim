# From a barn frame to an İZGE result

[Team overview](../README.md) · [Reproduction commands](../README.md#kurulum-ve-çalıştırma) · [Weight manifest](../model/README.md)

A viewer sees a box, a number and a posture. The box answers *where*, the number answers *which recent track*, and the posture answers *what the crop looks like*. If two animals overlap, the tracker can exchange their IDs. Even an accurate posture prediction may then describe the wrong animal.

## Two ways into the system

| Starting point | Question | What you can inspect |
|---|---|---|
| Recorded barn video | Can the O1 process a scene while playback advances? | D3 frame counts, latency and display behaviour. The recording and the Student E22 and C5W weights are private. |
| Public 80 × 80 crops | Can a classifier separate standing from lying when the location is given? | [500 crops](../test-seti/README.md), Conv4 weights, [evaluation code](../src/evaluate.py) and the error matrix. |

The optional [A0 reference](../src/README.md) is a third, single-image experiment. It combines YOLOX and Merkez proposals and evaluates crops with Conv4. It needs additional model files. Its detector timings belong to the [earlier CPU study](README.md).

## What happens on the board

![A recorded frame passes through Student E22, tracking and scheduled C5W updates on O1 before the Mac displays the result](o1-flow.svg)

1. **Choose a frame.** The O1 reader advances to the current playback position in a 10 FPS recording. A slow iteration leaves gaps in the observations. This choice keeps the panel near playback time, at the cost of potentially missing brief events.
2. **Locate cattle.** Student E22 receives a 512 × 288 grayscale image. Its output contains a confidence channel and four box channels on a 64 × 36 grid. The decoder takes candidates at a score of at least 0.30, reconstructs their centres and sizes, then suppresses duplicates. A missed detection can leave the posture stage without a usable crop.
3. **Associate boxes.** The tracker predicts each track's next box using velocity. It ranks candidate matches by intersection over union (IoU), the area shared by two boxes divided by their combined area. The first matching pass takes the highest remaining overlap of at least 0.20 and uses each box and track at most once. A track reaches the posture stage only after at least two hits and a match on the current step. Track IDs are temporary.
4. **Estimate posture.** C5W sees a grayscale crop centred on an 80 × 80 canvas. The longer side fits the canvas and the padding has intensity 127. The board scores a newly confirmed track immediately. When a track returns after a gap in visibility, the D3 engine clears its previous posture and history before scoring it again. Existing tracks share the inference work across three processed frames.
5. **Update state.** Below 0.85 posture confidence the board marks the observation as uncertain. It also maintains per-track history for an experimental motion rule. The label threshold controls what the viewer sees. The history can still contain low-confidence observations.
6. **Show the result.** O1 sends the source index and structured results. The Mac reads the matching frame from its own copy of the recording and draws the boxes, IDs, posture labels and metrics. The board timer starts before the reader advances and ends at the frame decision. Transport and rendering occur afterwards. The run used the ONNX Runtime CPU provider.

### What crosses the device boundary

The board and the viewer check the same recording and runtime manifest. The viewer checks the reported provider, source and stream version before accepting updates. Each result contains a monotonically increasing source index, a time, track state and timing data. The result stream carries no image pixels. The viewer can paint a box on the correct source frame even when consecutive processed indices are far apart.

Three counters answer three different questions.

| Value | Unit | What advances it |
|---|---|---|
| Source index | Input frames | Playback time. The increment can exceed one. |
| Processing step | Completed board iterations | A frame processed by the D3 engine |
| Posture age | Processed steps | An update that reused the previous score. A new C5W estimate resets the age to zero. |

A new sequence of observations is started if source time stops increasing or the gap exceeds half a second. In this recording the board stayed in a single sequence. A frame with a recent index can still show an older posture estimate.

### One track over four steps

Suppose a new ID 7 gets its first detection at step 2. Its second match at step 3 confirms the track. Here, step counts processed frames from zero, before the counter increments. The periodic refresh condition is `track_id % 3 == step % 3`. This example illustrates the scheduler, using invented scores.

| Processed step | Why | Posture source | Label |
|---:|---|---|---|
| 3 | No prior value | Fresh standing prediction, 0.82 | Unsure |
| 4 | Both remainders equal 1 | Fresh lying prediction, 0.91 | Lying |
| 5 | Remainders differ | Reuse step 4 | Lying |
| 6 | Remainders differ | Reuse step 4 | Lying |

The next refresh is due at step 7. A box can move while the posture stays cached. The viewer shows the age of that estimate in processed steps. Skipped source frames do not advance this schedule.

### How the recorded run used the cache

Each visible, confirmed track contributes one observation per processed frame in which it appears. Across 280 frames there were 4,449 such observations. The board computed 1,710 fresh scores (333 for new or returning tracks and 1,377 scheduled refreshes) and reused 2,739. Of the reused values, 1,444 were one step old and 1,295 were two steps old. These are repeated observations of tracks. Counting them as individual animals or independently labelled examples would inflate the sample size.

### Why the counters differ

The last source index was 778, starting at zero. The board processed 280 of those 779 positions and skipped 499. Over 78.09 seconds of board time, this gives 3.59 processed frames per second. The receiver obtained all 280 results. The 77.8-second display recording sampled 278 distinct updates across 778 display frames. The recorder's 10 FPS describes the output file.

The 95th percentile is the 266th smallest board time among 280 processed frames, 332.74 ms. Even the maximum of 440.62 ms was under 500 ms. Skipped inputs have no measured processing time. There were no verified positive emergencies and the test signal was disabled. This run cannot establish emergency recall or a false-alarm rate.

## How to audit the score

![Conv4 selection, input tensor and counts for each reference and prediction pair](jury-flow.svg)

**Model selection.** The [training record](../training/README.md) describes session separation and near-duplicate exclusion. AdamW trained the 26,366-parameter Conv4 network for eight epochs with batches of 64. Validation balanced accuracy selected epoch four for export to ONNX opset 13. The exported weights stay fixed during evaluation.

**Input contract.** [The runner](../degerlendir.sh) launches the evaluator. It checks the model digest before scoring. The [PNG decoder](../src/gray_png.py) reads 8-bit grayscale crops. [Preprocessing](../src/preprocessing.py) maps intensity `x` to `(x - 127.5) / 127.5`. The model consumes one tensor shaped `[1, 1, 80, 80]`. The [scorer](../src/posture.py) checks two finite logits, applies softmax and selects the larger probability in class order `ayakta`, `yatiyor`. The jury path always selects a class.

**Outputs.** Run the [direct evaluation](../README.md#kurulum-ve-çalıştırma) in a fresh output directory. Check the following before comparing a new result.

| File | Expected value | Interpretation |
|---|---|---|
| `sonuc.json` | `ornek_sayisi = 500`, `metrik_degeri = 0.81758` | Rounded mean of both class recalls |
| `denetim.json` | `metrics.confusion = [[273, 5], [77, 145]]` | Rows are reference classes, columns are predictions |
| `denetim.json` | `metrics.macro_f1 = 0.8245` | Mean of the two class F1 scores |

**Read the errors first.** The classifier gets 418 of 500 crops right. It recovers 273 of 278 standing examples but only 145 of 222 lying examples. Equal weighting gives `(273/278 + 145/222) / 2`. Of 82 errors, 77 are lying cattle classified as standing. For a future field evaluation, measure missed cattle on full frames separately from posture mistakes on visible crops.

Two O1 boards produced the same counts on these same 500 inputs. Their per-crop P95 times were 14.62 and 14.68 ms, including PNG reading through class selection and excluding session creation. The D3 timer covers the reader, detector, tracker and frame decision. Direct comparisons between those times would mix different workloads.
