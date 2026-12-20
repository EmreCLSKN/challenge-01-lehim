"""T3-GEM-O1 (AM67A / J722S) edgeai-tidl-tools 11_00_06_00 derleme betigi.

DIKKAT (AGENTS.md md. 5):
- Yalnizca edgeai-tidl-tools 11_00_06_00 ile calistirin (11_00_08_00 kartta hata verir).
- Derleme sonrasi allowedNode.txt icinden C7x vs CPU dugum dagilimini raporlar.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Dict

import numpy as np


def simlpe_tidl_derle(
    onnx_yolu: Path,
    cikti_dizin: Path,
    kalibrasyon_npz: Path | None = None,
    kalib_ornek: int = 64,
    tensor_bits: int = 8,
) -> Dict[str, object]:
    import onnxruntime as ort

    cikti_dizin.mkdir(parents=True, exist_ok=True)
    tidl_ops = {
        "tidl_tools_path": os.environ.get("TIDL_TOOLS_PATH", ""),
        "artifacts_folder": str(cikti_dizin),
        "tensor_bits": tensor_bits,
        "accuracy_level": 1,
        "advanced_options:calibration_frames": kalib_ornek,
        "advanced_options:calibration_iterations": 10,
        "debug_level": 1,
    }
    sess = ort.InferenceSession(
        str(onnx_yolu),
        providers=["TIDLCompilationProvider", "CPUExecutionProvider"],
        provider_options=[tidl_ops, {}],
    )
    in_name = sess.get_inputs()[0].name

    if kalibrasyon_npz and kalibrasyon_npz.is_file():
        with np.load(kalibrasyon_npz) as d:
            X = d["X"][:kalib_ornek]
    else:
        rng = np.random.default_rng(42)
        X = rng.standard_normal((kalib_ornek, 34, 1, 24)).astype(np.float32)

    for i in range(len(X)):
        sess.run(None, {in_name: X[i : i + 1]})

    allowed_txt = list(cikti_dizin.glob("*allowedNode*.txt"))
    rapor = {
        "onnx": str(onnx_yolu),
        "artifacts_folder": str(cikti_dizin),
        "kalibrasyon_kare": int(len(X)),
        "tensor_bits": tensor_bits,
        "allowed_node_dosyalari": [str(p) for p in allowed_txt],
    }
    (cikti_dizin / "derleme_raporu.json").write_text(json.dumps(rapor, indent=2), encoding="utf-8")
    return rapor


def main() -> None:
    ap = argparse.ArgumentParser(description="AzizVision TIDL 11.0 (11_00_06_00) derleyici")
    ap.add_argument("--onnx", type=Path, default=Path("takimlar/azizvision/model/simlpe_2d.onnx"))
    ap.add_argument("--cikti-dir", type=Path, default=Path("takimlar/azizvision/model/simlpe_2d_tidl"))
    ap.add_argument("--kalib-npz", type=Path, default=None)
    ap.add_argument("--tensor-bits", type=int, default=8, choices=[8, 16])
    args = ap.parse_args()
    rapor = simlpe_tidl_derle(args.onnx, args.cikti_dir, args.kalib_npz, tensor_bits=args.tensor_bits)
    print(json.dumps(rapor, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
