"""Slice Ultralytics YOLOv8n ONNX at its 6 pure-Conv Detect heads for 100% TI TIDL C7x offload.

Ultralytics' merged [1, 4+nc, 3549] Detect output concatenates 0..416 box coordinates with 0..1 class
probabilities inside /model.22/Concat_3. Under TI TIDL INT8 calibration, that single concat tensor
forces a large scale factor (~416/255) that collapses small class probabilities to zero. Extracting
the 6 raw Conv feature maps prior to DFL/Concat preserves independent quantization scales per tensor
and enables single-subgraph 100% C7x offload without retraining.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import onnx

HEAD_OUTPUTS = [
    "/model.22/cv2.0/cv2.0.2/Conv_output_0",  # [1, 64, 52, 52] stride 8 DFL boxes
    "/model.22/cv3.0/cv3.0.2/Conv_output_0",  # [1, 12, 52, 52] stride 8 class logits
    "/model.22/cv2.1/cv2.1.2/Conv_output_0",  # [1, 64, 26, 26] stride 16 DFL boxes
    "/model.22/cv3.1/cv3.1.2/Conv_output_0",  # [1, 12, 26, 26] stride 16 class logits
    "/model.22/cv2.2/cv2.2.2/Conv_output_0",  # [1, 64, 13, 13] stride 32 DFL boxes
    "/model.22/cv3.2/cv3.2.2/Conv_output_0",  # [1, 12, 13, 13] stride 32 class logits
]


def slice_yolov8_heads(src_onnx: Path, dst_onnx: Path) -> None:
    src_model = onnx.load(str(src_onnx))
    input_names = [src_model.graph.input[0].name]

    dst_onnx.parent.mkdir(parents=True, exist_ok=True)
    onnx.utils.extract_model(str(src_onnx), str(dst_onnx), input_names, HEAD_OUTPUTS)

    m = onnx.load(str(dst_onnx))
    if m.ir_version > 8:
        m.ir_version = 8
    m = onnx.shape_inference.infer_shapes(m)
    onnx.checker.check_model(m)
    onnx.save(m, str(dst_onnx))

    shapes = {
        out.name: [d.dim_value for d in out.type.tensor_type.shape.dim]
        for out in m.graph.output
    }
    print(f"[SLICE] {src_onnx.name} -> {dst_onnx} | nodes={len(m.graph.node)} | ir={m.ir_version}", flush=True)
    for name, shp in shapes.items():
        print(f"  {name}: {shp}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", type=Path, required=True)
    parser.add_argument("--dst", type=Path, required=True)
    args = parser.parse_args()
    slice_yolov8_heads(args.src, args.dst)


if __name__ == "__main__":
    main()
