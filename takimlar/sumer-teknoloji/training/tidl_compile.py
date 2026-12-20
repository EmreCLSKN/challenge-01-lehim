#!/usr/bin/env python3
"""Compiles the ONNX model for TIDL (C7x/MMA accelerator) and optionally checks it in PC emulation.

Runs inside the edgeai-tidl-tools environment (Docker, SOC=am67a, TIDL_TOOLS_PATH set):

    python3 tidl_compile.py --model ../model/ids_cnn.onnx --preprocessing ../model/preprocessing.json \
        --data data.npz --output ../model/tidl_artifacts [--bits 8]

IMPORTANT: the board's TIDL firmware (t3-gem-o1-edgeai 11.0) expects network version 0x20250429; that version
is produced by edgeai-tidl-tools **11_00_06_00** (a network compiled with 11_00_08 is rejected on the C7x).
tidl_compile.sh sets this up.

Calibration: class-balanced samples from the training data (for the 8-bit quantisation scales).
After compiling, the same artifacts can be run in TIDL emulation on the PC and compared with the CPU (float)
result: this reports how much quantisation changes the decisions.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys

import numpy as np
import onnxruntime as ort


def preprocess(X, pp):
    z = (np.log1p(np.maximum(X, 0)) - np.array(pp["mean"], np.float32)) / np.array(pp["std"], np.float32)
    return np.ascontiguousarray(z.transpose(0, 2, 1)[:, :, None, :]).astype(np.float32)


def macro_f1(y, p, C):
    f = []
    for c in range(C):
        tp = np.sum((p == c) & (y == c)); fp = np.sum((p == c) & (y != c)); fn = np.sum((p != c) & (y == c))
        if tp + fp + fn:
            f.append(2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--preprocessing", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--bits", type=int, default=8, choices=[8, 16])
    ap.add_argument("--calibration", type=int, default=64)
    ap.add_argument("--batch", type=int, default=1,
                    help="batch size: if >1 the ONNX input becomes [B,F,1,T]; all IPs of a window in one call")
    ap.add_argument("--verify", type=int, default=0,
                    help="number of samples checked in PC emulation (0 = skip; the real check runs on the board)")
    a = ap.parse_args()

    pp = json.load(open(a.preprocessing, encoding="utf-8"))
    d = np.load(a.data)
    X, y = d["X"], d["y"]
    C = len(pp["classes"])
    rng = np.random.default_rng(0)
    cal = np.concatenate([rng.choice(np.where(y == c)[0], min(a.calibration // C, (y == c).sum()), replace=False)
                          for c in range(C) if (y == c).any()])
    Xc = preprocess(X[cal], pp)

    import onnx                       # add intermediate tensor shapes if missing (TIDL "Unknown input dimension")
    m = onnx.load(a.model)
    B = a.batch
    if m.graph.input[0].type.tensor_type.shape.dim[0].dim_value != B:
        m.graph.input[0].type.tensor_type.shape.dim[0].dim_value = B
        m.graph.output[0].type.tensor_type.shape.dim[0].dim_value = B
        del m.graph.value_info[:]
    if not m.graph.value_info:
        m = onnx.shape_inference.infer_shapes(m)
        onnx.save(m, a.model)
    if os.path.isdir(a.output):
        shutil.rmtree(a.output)
    os.makedirs(a.output)
    options = {
        "tidl_tools_path": os.environ["TIDL_TOOLS_PATH"],
        "artifacts_folder": a.output,
        "platform": "J7",
        "tensor_bits": a.bits,
        "debug_level": 0,
        "accuracy_level": 1,
        "advanced_options:calibration_frames": max(1, len(Xc) // B),
        "advanced_options:calibration_iterations": 5,
        "advanced_options:add_data_convert_ops": 3,     # float input/output conversion on the accelerator too
        "deny_list": "",
    }
    so = ort.SessionOptions()
    s = ort.InferenceSession(a.model, providers=["TIDLCompilationProvider", "CPUExecutionProvider"],
                             provider_options=[options, {}], sess_options=so)
    name = s.get_inputs()[0].name
    for i in range(0, len(Xc) - B + 1, B):
        s.run(None, {name: Xc[i:i + B]})
    del s
    print("compiled ->", a.output, sorted(os.listdir(a.output)))

    if not a.verify:
        return
    # check: TIDL emulation vs CPU float (some tidl_tools versions may crash in the same process)
    sel = rng.choice(len(X), min(a.verify, len(X)), replace=False)
    Xv, yv = preprocess(X[sel], pp), y[sel]
    cpu = ort.InferenceSession(a.model, providers=["CPUExecutionProvider"])
    tidl = ort.InferenceSession(a.model, providers=["TIDLExecutionProvider", "CPUExecutionProvider"],
                                provider_options=[{"artifacts_folder": a.output, "debug_level": 0}, {}],
                                sess_options=ort.SessionOptions())
    pc = np.array([cpu.run(None, {name: x[None]})[0][0] for x in Xv])
    pt = np.array([tidl.run(None, {name: x[None]})[0][0] for x in Xv])
    agreement = float(np.mean(pc.argmax(1) == pt.argmax(1)))
    print(f"CPU macro-F1 {macro_f1(yv, pc.argmax(1), C):.4f} | TIDL{a.bits} macro-F1 {macro_f1(yv, pt.argmax(1), C):.4f}"
          f" | decision agreement {agreement:.4f} | max logit diff {np.abs(pc - pt).max():.3f}")
    json.dump({"bits": a.bits, "decision_agreement": agreement}, open(os.path.join(a.output, "verify.json"), "w"))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
