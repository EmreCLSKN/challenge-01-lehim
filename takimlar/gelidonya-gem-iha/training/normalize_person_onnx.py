"""Write the TI-exported YOLOX graph with the IR supported by ONNX Runtime 1.15."""

import argparse
from pathlib import Path

import onnx


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    if args.destination.exists():
        raise FileExistsError(args.destination)
    model = onnx.load(str(args.source))
    if [(x.domain, x.version) for x in model.opset_import] != [("", 17)]:
        raise ValueError("Only the reviewed opset 17 YOLOX export is accepted")
    if [x.name for x in model.graph.output] != ["dets", "labels"]:
        raise ValueError("Unexpected detection outputs")
    model.ir_version = 9
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, str(args.destination))
    print(f"Validated ONNX IR {model.ir_version}, opset 17: {args.destination}")


if __name__ == "__main__":
    main()
