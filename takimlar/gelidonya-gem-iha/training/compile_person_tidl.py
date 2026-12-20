"""Compile the selected TI YOLOX-S-Lite ONNX for Gemstone O1 SDK 11 on x86 WSL."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tarfile
from pathlib import Path

import numpy as np
from PIL import Image
import onnx
import onnxruntime as ort
import yaml


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def calibration_images(directory: Path, count: int) -> list[Path]:
    graz = sorted(directory.glob("graz_*.jpg"))
    mini = sorted(directory.glob("mini_*.jpg"))
    if len(graz) < count or not mini:
        raise ValueError("Incomplete curated training images for calibration")
    n_mini = min(5, len(mini), count // 10)
    n_graz = count - n_mini
    return ([graz[(i * len(graz)) // n_graz] for i in range(n_graz)] +
            [mini[(i * len(mini)) // n_mini] for i in range(n_mini)])


def input_tensor(image_path: Path) -> np.ndarray:
    # MMDetection LoadImageFromFile trains YOLOX with BGR, 0..255 float, NCHW.
    with Image.open(image_path) as image:
        image = image.convert("RGB").resize((640, 640), Image.Resampling.LANCZOS)
        array = np.asarray(image, dtype=np.float32)[:, :, ::-1]
    return np.ascontiguousarray(array.transpose(2, 0, 1)[None])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--onnx", required=True, type=Path)
    parser.add_argument("--prototxt", required=True, type=Path)
    parser.add_argument("--train-images", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--frames", type=int, default=50)
    parser.add_argument("--tensor-bits", type=int, choices=(8, 16), default=8)
    args = parser.parse_args()
    if args.frames < 10:
        raise ValueError("At least 10 distinct calibration frames are required")
    tools = Path(os.environ["TIDL_TOOLS_PATH"]).resolve()
    if not (tools / "tidl_model_import_onnx.so").is_file():
        raise FileNotFoundError("Expected AM67A SDK 11 TIDL compiler")
    if os.environ.get("SOC", "").lower() != "am67a":
        raise ValueError("Set SOC=am67a on the x86 compilation host")
    if args.output.exists():
        raise FileExistsError(f"Output exists, refusing to mix artifacts: {args.output}")
    onnx.checker.check_model(str(args.onnx), full_check=True)
    graph = onnx.load(str(args.onnx), load_external_data=False)
    if len(graph.graph.input) != 1 or len(graph.graph.output) != 2:
        raise ValueError("Expected one input and dets/labels outputs")
    if [item.name for item in graph.graph.output] != ["dets", "labels"]:
        raise ValueError("Unexpected YOLOX ONNX output names")
    if "num_classes: 1" not in args.prototxt.read_text():
        raise ValueError("Expected one-class TIDL YOLOX prototxt")

    output = args.output.resolve()
    model_dir = output / "model"
    artifacts = output / "artifacts"
    model_dir.mkdir(parents=True)
    artifacts.mkdir()
    onnx_path = model_dir / "person_yolox_s_lite.onnx"
    meta_path = model_dir / "person_yolox_s_lite.prototxt"
    shutil.copy2(args.onnx, onnx_path)
    shutil.copy2(args.prototxt, meta_path)

    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    options.intra_op_num_threads = 2
    params = {
        "tidl_tools_path": str(tools),
        "artifacts_folder": str(artifacts),
        "tensor_bits": str(args.tensor_bits), "accuracy_level": "1", "debug_level": "1",
        "advanced_options:calibration_frames": str(args.frames),
        "advanced_options:calibration_iterations": "5",
        "advanced_options:quantization_scale_type": "0",
        "advanced_options:c7x_firmware_version": "11_00_00_00",
        "object_detection:meta_layers_names_list": str(meta_path),
        "object_detection:meta_arch_type": "6",
    }
    session = ort.InferenceSession(
        str(onnx_path), sess_options=options,
        providers=["TIDLCompilationProvider", "CPUExecutionProvider"],
        provider_options=[params, {}],
    )
    if "TIDLExecutionProvider" not in session.get_providers() and "TIDLCompilationProvider" not in session.get_providers():
        raise RuntimeError("TIDL compilation provider did not initialize")
    inp = session.get_inputs()[0]
    if inp.shape != [1, 3, 640, 640] or inp.type != "tensor(float)":
        raise ValueError(f"Unexpected model input: {inp}")
    names = [item.name for item in session.get_outputs()]
    if names != ["dets", "labels"]:
        raise ValueError(f"Unexpected runtime outputs: {names}")
    selected = calibration_images(args.train_images, args.frames)
    for index, image_path in enumerate(selected, 1):
        result = session.run(None, {inp.name: input_tensor(image_path)})
        if not all(np.isfinite(value).all() for value in result):
            raise RuntimeError(f"Non-finite calibration result: {image_path}")
        print(f"Calibration {index}/{args.frames}: {image_path.name}", flush=True)
    del session

    metadata = artifacts / "onnxrtMetaData.txt"
    allowed = artifacts / "allowedNode.txt"
    if not metadata.is_file() or not allowed.is_file():
        raise RuntimeError("Missing TIDL compiler metadata")
    entries = [line.split("=", 1)[1] for line in metadata.read_text().splitlines()
               if ":subGraphName=" in line]
    if len(entries) != 1:
        raise RuntimeError(f"Expected one TIDL subgraph, found {entries}")
    name = entries[0]
    required = [onnx_path, meta_path, metadata, allowed,
                artifacts / f"{name}_tidl_net.bin"]
    required += list(artifacts.glob(f"{name}_tidl_io_*.bin"))
    if len(required) < 6 or any(not p.is_file() or not p.stat().st_size for p in required):
        raise RuntimeError("Incomplete compiled TIDL artifact set")

    param = {
        "task_type": "detection",
        "preprocess": {"resize": [640, 640], "crop": [640, 640],
                       "data_layout": "NCHW", "pad_color": [114, 114, 114],
                       "resize_with_pad": [True, "corner"], "reverse_channels": True,
                       "add_flip_image": False},
        "session": {"session_name": "onnxrt", "model_path": f"model/{onnx_path.name}",
                    "meta_layers_names_list": f"model/{meta_path.name}",
                    "meta_arch_type": 6, "input_mean": [0, 0, 0],
                    "input_scale": [1, 1, 1], "input_optimization": True,
                    "input_details": [{"name": inp.name, "shape": inp.shape, "type": inp.type}],
                    "output_details": [{"name": item.name, "shape": item.shape, "type": item.type}
                                       for item in ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"]).get_outputs()],
                    "artifacts_folder": "artifacts", "input_data_layout": "NCHW",
                    "target_device": "AM67A"},
        "runtime_options": {"tensor_bits": args.tensor_bits, "accuracy_level": 1,
                            "advanced_options:calibration_frames": args.frames,
                            "advanced_options:calibration_iterations": 5,
                            "advanced_options:quantization_scale_type": 0,
                            "advanced_options:c7x_firmware_version": "11_00_00_00"},
        "postprocess": {"formatter": {"src_indices": [5, 4], "dst_indices": [4, 5],
                                      "name": "DetectionBoxSL2BoxLS"},
                        "resize_with_pad": True, "keypoint": False,
                        "object6dpose": False, "normalized_detections": False,
                        "shuffle_indices": None, "squeeze_axis": None,
                        "reshape_list": [[-1, 5], [-1, 1]], "ignore_index": None,
                        "label_offset_pred": {-1: -1, 0: 1}},
    }
    (output / "param.yaml").write_text(yaml.safe_dump(param, sort_keys=False))
    dataset = {"info": {"description": "Aerial person detection"},
               "categories": [{"id": 1, "supercategory": "person", "name": "person"}],
               "color_map": [[0, 0, 0], [0, 255, 0]]}
    (output / "dataset.yaml").write_text(yaml.safe_dump(dataset, sort_keys=False))
    required += [output / "param.yaml", output / "dataset.yaml"]
    report = {"compiler": str(tools), "onnxruntime": ort.__version__,
              "tensor_bits": args.tensor_bits,
              "board_execution_tested": False, "calibration_frames": args.frames,
              "subgraphs": entries,
              "files": {str(p.relative_to(output)): {"bytes": p.stat().st_size, "sha256": digest(p)}
                        for p in required}}
    (output / "compile_manifest.json").write_text(json.dumps(report, indent=2))
    with tarfile.open(str(output) + ".tar.gz", "w:gz") as archive:
        for path in [*required, output / "compile_manifest.json"]:
            archive.add(path, arcname=f"{output.name}/{path.relative_to(output)}")
    print(json.dumps(report, indent=2), flush=True)
    print(f"Deployment archive: {output}.tar.gz", flush=True)


if __name__ == "__main__":
    main()
