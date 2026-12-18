# İZGE · Cattle detection and posture classification

The offline jury package includes the posture model and 500 open test crops. A clean board run and an uncut demo remain pending.

## Problem ve kullanım senaryosu

Detect cattle in barn video and distinguish standing from lying. Crop classification cannot measure missed animals under occlusion or low light.

## Donanım düzeneği

T3 Gemstone O1, AM67A, CPUExecutionProvider. The [recorded pipeline](docs/README.md) includes video acquisition and event logic. The single-frame command excludes both.

## Kurulum ve çalıştırma

The offline jury entry point requires Python 3.10, NumPy and ONNX Runtime. On Linux aarch64 with CPython 3.10, kurulum.sh checks the packaged NumPy 1.26.4 and ONNX Runtime 1.18.1 wheel hashes and unpacks them inside the disposable team copy. Other hosts must supply these libraries. No system packages are changed. The bundled 80×80 grayscale PNG crops are decoded with the Python standard library and NumPy. This reader accepts only non-interlaced, 8-bit grayscale PNGs.

The separate full-frame detector and its tests also require OpenCV. Run from the repository root.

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

Historical public crop experiments reported 67.26% balanced accuracy for an aspect ratio rule and 83.00% for Conv4 on 979 crops. A fixed subset of 500 scored 81.76%. Local CPU replay of the bundled model on the 500 crops gave 81.758% balanced accuracy and 0.8245 macro F1. Of 278 standing crops, 5 were classified as lying. Of 222 lying crops, 77 were classified as standing. These results do not measure detection or field performance.

```sh
export TAKIM_DIZINI="$PWD/takimlar/izge"
export TEST_SETI="$TAKIM_DIZINI/test-seti"
export CIKTI_DIZINI="$(mktemp -d)"
"$TAKIM_DIZINI/degerlendir.sh"
```

## Demo videosu

Pending a continuous 30–90 second recording showing the board, camera and live output.

## Bu yarışmadaki katkı

The fusion rule retains YOLOX detections and adds low-overlap center proposals. Fixed crop geometry keeps classifier inputs consistent.

## Kullanılan yapay zekâ araçları

OpenAI Codex assisted with implementation, testing, analysis and documentation. Automatic labels do not establish independent field accuracy.

## Takım ve lisans

İZGE · [MIT](LICENSE) for team code. Separate terms apply to [training data](training/README.md) and [weights](model/README.md).

The offline runtime bundles unmodified NumPy 1.26.4 (BSD-3-Clause, see numpy-1.26.4.dist-info/LICENSE.txt including bundled component terms) and ONNX Runtime 1.18.1 (MIT, see onnxruntime/LICENSE and onnxruntime/ThirdPartyNotices.txt) in the corresponding wheel archives under runtime/. Optional full-frame tools use OpenCV 4.10 (Apache-2.0), which is not bundled here.
