# A0 weights

The jury entry point uses the included İZGE Conv4 model, trained on the [open dataset](../training/README.md). Only the posture weights are included. The optional full-frame pipeline requires separate detector files.

| File | Role | SHA-256 |
|---|---|---|
| `8220-embedded.onnx` | TI YOLOX-S Lite, COCO | `d7c93e93bc5f3849cf0c5ac6dd6181355072110919a194e5ac063c8d419d69ee` |
| `merkez.onnx` | İZGE Merkez | `9cf43181cb7c8fb42f175f0b57a297757a24d61566233e270bf781d65e0e0f7a` |
| `durus.onnx` | İZGE Conv4 | `9bb8fa83323036ec510107ee9874a69d0aa191cde109c111e1db42f1ed5dda37` |

Texas Instruments Edge AI Model Zoo ONR-OD-8220 weights have separate terms. Redistribution remains pending.
