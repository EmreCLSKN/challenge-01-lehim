# İZGE · Cattle detection and posture classification

Development draft. Offline tests work without a model download. Distribution rights, jury data, a clean board run and an uncut demo are pending.

## Problem ve kullanım senaryosu

Detect cattle in barn video and distinguish standing from lying. Crop classification cannot measure missed animals under occlusion or low light.

## Donanım düzeneği

T3 Gemstone O1, AM67A, CPUExecutionProvider. The [recorded pipeline](docs/README.md) includes video acquisition and event logic. The single-frame command excludes both.

## Kurulum ve çalıştırma

Use Python 3.10 with NumPy, OpenCV and ONNX Runtime from the O1 environment. Run from the repository root.

```sh
python3 -B -m unittest discover -s takimlar/izge/src/tests -v
python3 -B takimlar/izge/src/a0.py --help
```

With authorized [weights](model/README.md) and one permitted image, set A0_MODELLER and KARE to their local paths.

```sh
python3 -B takimlar/izge/src/a0.py --model-dir "$A0_MODELLER" "$KARE"
```

The jury entry point `degerlendir.sh` checks the posture model digest before scoring the [jury set](test-seti/README.md) and writing `sonuc.json`.

## Model

```mermaid
flowchart LR
  Frame --> YOLOX --> Merge
  Frame --> Center --> Merge
  Merge --> Crop --> Conv4 --> Posture
```

[Preprocessing](src/README.md) · [Training and attribution](training/README.md)

## Sonuçlar

Historical public crop experiments reported 67.26% balanced accuracy for an aspect ratio rule and 83.00% for Conv4 on 979 crops. A fixed subset of 500 scored 81.76%. The original predictions and exact weight pairing are unavailable here. These figures cannot establish a current A0 confusion matrix or barn accuracy.

## Demo videosu

Pending a continuous 30–90 second recording showing the board, camera and live output.

## Bu yarışmadaki katkı

The fusion rule retains YOLOX detections and adds low-overlap center proposals. Fixed crop geometry keeps classifier inputs consistent.

## Kullanılan yapay zekâ araçları

OpenAI Codex assisted with implementation, testing, analysis and documentation. Automatic labels do not establish independent field accuracy.

## Takım ve lisans

İZGE · [MIT](LICENSE) for team code. Separate terms apply to [training data](training/README.md) and [weights](model/README.md).
