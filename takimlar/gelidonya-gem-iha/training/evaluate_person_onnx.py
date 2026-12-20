"""Run the exported YOLOX ONNX over the held-out COCO test images."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
import onnxruntime as ort


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--annotations", required=True, type=Path)
    parser.add_argument("--images", required=True, type=Path)
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--tidl-artifacts", type=Path)
    parser.add_argument("--prototxt", type=Path)
    args = parser.parse_args()
    data = json.loads(args.annotations.read_text())
    options = ort.SessionOptions()
    if not args.tidl_artifacts:
        options.intra_op_num_threads = 2
    else:
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    if args.tidl_artifacts:
        if not args.prototxt:
            raise ValueError("--prototxt is required with --tidl-artifacts")
        providers = ["TIDLExecutionProvider", "CPUExecutionProvider"]
        provider_options = [{"artifacts_folder": str(args.tidl_artifacts.resolve()),
                             "object_detection:meta_layers_names_list": str(args.prototxt.resolve()),
                             "object_detection:meta_arch_type": "6"}, {}]
    else:
        providers = ["CPUExecutionProvider"]
        provider_options = None
    session = ort.InferenceSession(str(args.model), sess_options=options,
                                   providers=providers, provider_options=provider_options)
    print("Providers:", session.get_providers(), flush=True)
    if [x.name for x in session.get_outputs()] != ["dets", "labels"]:
        raise ValueError("Unexpected output contract")
    input_name = session.get_inputs()[0].name
    predictions = []
    for index, item in enumerate(data["images"], 1):
        with Image.open(args.images / item["file_name"]) as source:
            rgb = source.convert("RGB").resize((640, 640), Image.Resampling.LANCZOS)
            array = np.asarray(rgb, dtype=np.float32)[:, :, ::-1]
        tensor = np.ascontiguousarray(array.transpose(2, 0, 1)[None])
        dets, labels = session.run(None, {input_name: tensor})
        sx, sy = item["width"] / 640, item["height"] / 640
        for box, label in zip(dets[0], labels[0]):
            if int(label) != 0 or box[4] <= 0:
                continue
            x1, y1, x2, y2 = map(float, box[:4])
            x1, x2 = max(0, min(item["width"], x1*sx)), max(0, min(item["width"], x2*sx))
            y1, y2 = max(0, min(item["height"], y1*sy)), max(0, min(item["height"], y2*sy))
            if x2 <= x1 or y2 <= y1:
                continue
            predictions.append({"image_id": item["id"], "category_id": 1,
                                "bbox": [x1, y1, x2-x1, y2-y1], "score": float(box[4])})
        if index % 25 == 0:
            print(f"ONNX images {index}/{len(data['images'])}", flush=True)
    args.predictions.write_text(json.dumps(predictions))
    print(f"Wrote {len(predictions)} predictions: {args.predictions}")


if __name__ == "__main__":
    main()
