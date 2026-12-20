"""Compile NOCTIS-O1 v8 ONNX pair on TI TIDL 11.0 (AM67A / J722S) with forum-verified flags.

Usage (on remote T3 Gemstone O1 or x86 edgeai-tidl-tools 11_00_06_00 after `sudo su`):
    python3 compile_v8_tidl_o1.py \
        --core0 karakulak_v8_core0_td_c7x.onnx \
        --core1 karakulak_v8_detector_212.onnx \
        --calib-dir /path/to/exdark_train_calib \
        --out-dir ./tidl_v8_out
"""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
from PIL import Image


def load_nchw(path: Path, h: int, w: int) -> np.ndarray:
    img = Image.open(path).convert("RGB").resize((w, h), Image.Resampling.BILINEAR)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return np.ascontiguousarray(arr.transpose(2, 0, 1)[None, ...])


def compile_one(
    onnx_path: Path, out_dir: Path, h: int, w: int, calib_files: list[Path], tensor_bits: int = 8
) -> None:
    import onnxruntime as ort

    out_dir.mkdir(parents=True, exist_ok=True)
    opts = {
        "tidl_tools_path": "/opt/t3-edgeai-env/tidl_tools",
        "artifacts_folder": str(out_dir),
        "tensor_bits": tensor_bits,
        "accuracy_level": 1,
        "advanced_options:calibration_frames": max(1, len(calib_files)),
        "advanced_options:calibration_iterations": 2,
        "advanced_options:c7x_firmware_version": "11_00_00_00",  # Forum verified for T3-GEM-O1!
        "deny_list": "",
    }
    sess = ort.InferenceSession(str(onnx_path), providers=["TIDLCompilationProvider", "CPUExecutionProvider"], provider_options=[opts, {}])
    inp_name = sess.get_inputs()[0].name
    for p in calib_files:
        sess.run(None, {inp_name: load_nchw(p, h, w)})
    print(f"[COMPILED] {onnx_path.name} -> {out_dir}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--core0", type=Path, required=True)
    ap.add_argument("--core1", type=Path, required=True)
    ap.add_argument("--calib-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=Path("tidl_v8_out"))
    ap.add_argument("--num-calib", type=int, default=6)
    args = ap.parse_args()

    files = sorted(p for p in args.calib_dir.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    idx = np.linspace(0, len(files) - 1, min(args.num_calib, len(files)), dtype=int)
    calib = [files[int(i)] for i in idx]
    # Core-0 Task-Driven MUST use INT16 (tensor_bits=16) to prevent dark-pixel collapse!
    compile_one(args.core0, args.out_dir / "tidl_core0" / "int16", 384, 512, calib, tensor_bits=16)
    compile_one(args.core1, args.out_dir / "tidl_core1_int8", 512, 512, calib, tensor_bits=8)


if __name__ == "__main__":
    main()
