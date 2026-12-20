# İZGE · Cattle detection, tracking and posture on Gemstone O1

İZGE follows cattle in crowded barn footage and estimates whether each visible animal is standing or lying down. Two measurements answer different questions.

| Question | Input and model | Result on O1 CPU |
|---|---|---|
| Can the classifier distinguish the two postures when the animal has already been located? | 500 public crops · Conv4 | **81.758% balanced accuracy**, 0.8245 macro F1 |
| Can the board process a barn scene and send tracking updates to a display? | Recorded video · Student E22 + C5W, D3 profile | **280 processed frames**, 332.74 ms P95, 499 source frames skipped |

The [jury evaluation](#kurulum-ve-çalıştırma) is reproducible from this repository. The [demo](#demo-videosu) uses a separate, private video and model pair. Its timing includes detection and tracking. The crop score cannot establish the accuracy of that pipeline.

[System walkthrough](docs/system.md) · [Follow one track](docs/system.md#one-track-over-four-steps) · [Reproduce the jury score](docs/system.md#how-to-audit-the-score)

## Problem ve kullanım senaryosu

In a crowded pen, a detector can miss a lying animal before a posture classifier ever sees it. A tracker can also exchange identities when animals overlap. We therefore separate three observations in the viewer. A box indicates a detection, an ID links observations over time, and the posture label describes a crop. An uncertain or lost track is a reason to inspect the scene.

The main measured classifier failure is asymmetric. Of 222 lying crops, 77 were classified as standing. The reverse error occurred on 5 of 278 standing crops. For this reason we report recall by class alongside the aggregate score.

## Donanım düzeneği

The board runs ONNX Runtime on the T3 Gemstone O1 CPU (AM67A). Both the offline measurements and the recorded demonstration used `CPUExecutionProvider`. All reported timings are CPU measurements. The Mac rendered and recorded the remote display during the demo.

| Component | Execution boundary | Reproduction |
|---|---|---|
| Jury evaluator | One grayscale PNG through two posture logits and a class decision | Bundled weights, runtime wheels for ARM64 and public crops |
| A0 reference | Single-frame YOLOX and Merkez detections, box fusion and Conv4 | Separate detector artifacts required |
| D3 demo | Video read, Student E22 detection, tracking, C5W posture updates and experimental rules | Measured on O1 with private inputs and weights |

## Kurulum ve çalıştırma

Run from the repository root. The official runner prepares a disposable team copy. On Linux ARM64 with CPython 3.10, [kurulum.sh](kurulum.sh) verifies the SHA-256 digests of NumPy 1.26.4 and ONNX Runtime 1.18.1 wheels before unpacking them into the team copy. Other platforms require compatible NumPy and ONNX Runtime installations. The jury entry point does not require OpenCV.

```sh
python3 -B olcum/kontrol.py --takim izge
python3 -B olcum/calistir.py --takim izge
```

For a direct check on a host with those libraries available, run the same scoring entry point and keep the output in a fresh directory.

```sh
export TAKIM_DIZINI="$PWD/takimlar/izge"
export TEST_SETI="$TAKIM_DIZINI/test-seti"
export CIKTI_DIZINI="$(mktemp -d)"
"$TAKIM_DIZINI/degerlendir.sh"
cat "$CIKTI_DIZINI/sonuc.json"
cat "$CIKTI_DIZINI/denetim.json"
```

Check `ornek_sayisi = 500` and `metrik_degeri = 0.81758` in `sonuc.json`. Inspect the provider list and confusion matrix in `denetim.json`. Timing varies by host. A failed weight digest check stops evaluation before inference. Compare the file against the [model manifest](model/README.md) before running again.

The optional A0 path and its tests require OpenCV. Set `A0_MODELLER` to a directory with the authorized [detector files](model/README.md) and `KARE` to one permitted image before the last command.

```sh
python3 -B -m unittest discover -s takimlar/izge/src/tests -v
python3 -B takimlar/izge/src/a0.py --help
python3 -B takimlar/izge/src/a0.py --model-dir "$A0_MODELLER" "$KARE"
```

## Model

### Public posture classifier

![Conv4 training, frozen evaluation and confusion matrix](docs/jury-flow.svg)

The [jury set](test-seti/README.md) uses session-separated data from [Pusweli's dairy cow dataset](https://doi.org/10.5281/zenodo.20426189). We removed near duplicates and selected 500 of 979 held-out crops by a fixed hash ordering with seed 17 before scoring. Labels come from the source annotations. Individual human verification is unknown.

[Conv4](training/README.md) has 26,366 parameters, average pooling and a linear two-class head. Training used AdamW, batches of 64 and eight epochs. Validation balanced accuracy selected epoch four for ONNX export. The [decoder](src/gray_png.py) accepts the released non-interlaced, 8-bit grayscale PNGs. The evaluator expects 80 × 80 pixels, normalizes each value as `(pixel - 127.5) / 127.5` and uses the highest probability in the fixed order `ayakta`, `yatiyor`.

### From a frame to a posture prediction

![O1 processing, track updates and remote viewer for the D3 demonstration](docs/o1-flow.svg)

The diagram follows the recorded D3 run. The [A0 reference](src/README.md) keeps YOLOX detections and adds a Merkez proposal only when its IoU with every YOLOX box is below 0.50. It preserves the aspect ratio of each crop and pads the 80 × 80 canvas with gray level 127. This path provides a detector baseline. The jury evaluator starts at the crop boundary.

The D3 demo uses a different detector and posture head. Student E22 supplies detections to the tracker. C5W evaluates a newly confirmed track immediately and staggers subsequent updates across three processed frames by track ID. Below 0.85 confidence the display marks the posture as uncertain. The Mac displays the track ID, posture and age of the estimate in processed steps. A fresh frame can still carry an earlier posture prediction.

## Sonuçlar

### Offline evaluation on two boards

Both boards produced the same 418 correct predictions out of 500 crops (83.6% accuracy). Rows below are reference labels. Columns are predictions.

| Reference | Standing | Lying | Recall |
|---|---:|---:|---:|
| Standing | 273 | 5 | 98.20% |
| Lying | 77 | 145 | 65.32% |

Balanced accuracy gives both classes equal weight. The evaluator reports `(273/278 + 145/222) / 2` rounded to five decimal places. The [scoring loop](src/posture.py) measures each crop from PNG read through prediction. Session construction occurs before that timer.

| O1 CPU run | Crops | Balanced accuracy | P95 per crop |
|---|---:|---:|---:|
| First board | 500 | 81.758% | 14.62 ms |
| Second board | 500 | 81.758% | 14.68 ms |

Repeating the same inputs on another board checks reproducibility. The sample size remains 500. Neither run measures localization, tracking, new-farm generalization or event sensitivity.

### Detector experiments

The [grid](docs/fusion4-grid.md), [schedule](docs/fusion4-schedule.md), [feature](docs/fusion4-features.md) and [duration](docs/fusion4-duration.md) studies measure agreement with automatic training references. For example, extending LR48 from 32 to 48 epochs added 326 matched boxes and 121 unmatched predictions. Incomplete references leave the correctness of unmatched boxes unresolved. These experiments informed subsequent comparisons. The recorded demo still uses Student E22 and C5W.

## Demo videosu

**Recorded on 19 December 2026 · 77.8 seconds · 1920 × 1080.** The continuous display recording is held for footage clearance. No public video URL has been issued.

The board read a recorded 10 FPS barn stream and ran inference during the demonstration. O1 sent indexed results to the Mac. The viewer matched each index to a local copy of the video, drew the overlays and recorded the display at 10 FPS. When processing fell behind, the board advanced to the source frame at the current playback time. Through source index 778, it processed 280 frames and skipped 499. The panel captured 278 distinct updates over 778 display frames.

| Observation | Value |
|---|---:|
| Board throughput over 78.09 s | 3.59 processed frames/s |
| Board processing time, P50 / P95 / P99 | 271.56 / 332.74 / 378.48 ms |
| Slowest processed frame | 440.62 ms |
| Processed frames over 500 ms | 0 / 280 |

The board timer starts before advancing the video reader and ends when the frame decision is available. The reported percentiles use nearest ranks over the 280 processed frames. They exclude transmission and display time. A skipped source frame has no measured latency and can contain a short event.

Follow a numbered box as animals overlap. Check the selected track's posture and its age, then compare the processing time with the skipped-frame counter. The test signal was disabled and no alert fired. This clip has no verified positive emergency events. It cannot estimate emergency recall, false alarms per hour or time to intervention.

### Earlier O1 demonstration and failed jury run · 18 December 2026

The earlier development run processed **314 frames in 80.18 seconds** on the O1 CPU. The student detector fed a tracker. C5W classified each new confirmed track and refreshed its posture every third processing step. The student and C5W weights are not distributed here. One synthetic TEST signal exercised the alert path. No other alert fired. This run and the 19 December D3 replay above used separate recordings of the processing output.

| Timing summary on 18 December | Sample | P50 | P95 | P99 |
|---|---:|---:|---:|---:|
| Nearest rank, sorted index `ceil(p × n) − 1` | All 314 frame times | 251.1 ms | 297.0 ms | 324.6 ms |
| Board summary, linear interpolation | Final 200 frame times | 250.7 ms | 291.5 ms | 311.7 ms |

The original whole-millisecond report used sorted index `round(p × (n − 1))` with zero-based indexing and ties rounded to even. It gave P50 251 ms, P95 294 ms, P99 325 ms, maximum 445 ms. Its P95 sample was 294.5 ms. The board kept a rolling history of 200 measurements. Compare the two dates with the full-run nearest ranks and account for the different processing paths. The 500 ms line was the historical 2 Hz reference.

**Component costs.** In a separate four-thread CPU benchmark, detector medians over 20 frames were 113.4 ms for the student, 1,315.7 ms for YOLOX INT8 and 2,487.2 ms for YOLOX FP32. Posture medians were 16.71 ms per crop for C5W and 4.78 ms for B0. Crop and frame timings have different denominators.

**Reference quality.** Two AI labeling passes agreed on 90.01% of categories for 951 candidate boxes from 40 frames. On that AI reference, A0 precision and recall were 0.8830 and 0.5768. The student scored 0.7951 and 0.4275. On 559 reference crops, C5W and B0 achieved 0.7441 and 0.4742 balanced accuracy. No human-reviewed field accuracy follows from these comparisons.

**Failure and recovery.** The 18 December jury attempt failed with `calistirma_hatasi` because OpenCV was missing on the board. The later offline evaluator uses the bundled runtime and a separate Conv4 classifier. [Both boards reproduced the same score](#offline-evaluation-on-two-boards) on the 500 public crops. The optional A0 path still requires OpenCV.

## Bu yarışmadaki katkı

The team built the Merkez proposal path, the box fusion rule, the Conv4 classifier and the offline measurement package. The deployment work separates inference from the recording surface and keeps frame skips visible. See the [architecture history](docs/README.md) for earlier CPU designs and trade-offs.

## Kullanılan yapay zekâ araçları

OpenAI Codex assisted with implementation, tests, analysis and documentation. Automatic reference labels were used in detector experiments. The jury score above uses the source dataset's posture labels.

## Takım ve lisans

İZGE team code is available under the [MIT license](LICENSE). The [public dataset](test-seti/README.md) uses CC BY 4.0. The [weight manifest](model/README.md) identifies separately licensed artifacts. Private footage, Student E22 and C5W weights are excluded.

The bundled NumPy 1.26.4 wheel contains its BSD-3-Clause license and component notices in `numpy-1.26.4.dist-info/LICENSE.txt`. The ONNX Runtime 1.18.1 wheel contains `onnxruntime/LICENSE` and `onnxruntime/ThirdPartyNotices.txt`. The optional OpenCV 4.10 dependency is distributed separately under Apache-2.0.
