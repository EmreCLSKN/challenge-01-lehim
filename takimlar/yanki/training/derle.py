"""ONNX modeli TIDL için derler (model/artifacts/ üretir).

TI'nin edgeai-tidl-tools örneklerindeki derleme akışını izler. SDK 11.0 ile eşleşen
edgeai-tidl-tools sürümünün x86 PC'de (genelde Docker) kurulu olması ve TIDL_TOOLS_PATH
ortam değişkeninin ayarlı olması gerekir. Derlenen artifacts bu SDK sürümüne bağlıdır.

Kalibrasyon için eğitim setinden alınmış model/kalibrasyon.npy kullanılır (test seti değil).

Kartta 1x1x40x98 girişli bir CNN bu yolla (WSL2 + edgeai-tidl-tools 11_00_06_00) derlenip NPU'da
çalıştırıldı: derleme ve çalıştırma ayrı süreçlerde olmalı (bu betik yalnız derler).

Kullanım (x86, edgeai-tidl-tools ortamında):
  python3 training/derle.py --model model/kws_cnn.onnx --artifacts model/artifacts
"""
from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

import numpy as np
import onnxruntime as rt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--artifacts", required=True)
    ap.add_argument("--kalibrasyon", default="model/kalibrasyon.npy")
    ap.add_argument("--bit", type=int, default=8, choices=[8, 16])
    args = ap.parse_args()

    tools = os.environ.get("TIDL_TOOLS_PATH")
    if not tools:
        raise SystemExit("TIDL_TOOLS_PATH ayarlı değil (edgeai-tidl-tools kurulumuna bak).")
    art = Path(args.artifacts)
    if art.exists():
        shutil.rmtree(art)
    art.mkdir(parents=True)
    kal = np.load(args.kalibrasyon).astype(np.float32)
    secenekler = {
        "tidl_tools_path": tools,
        "artifacts_folder": str(art),
        "tensor_bits": args.bit,
        "accuracy_level": 1,
        "debug_level": 0,
        "advanced_options:calibration_frames": min(len(kal), 64),
        "advanced_options:calibration_iterations": 5,
    }
    sess = rt.InferenceSession(
        args.model,
        providers=["TIDLCompilationProvider", "CPUExecutionProvider"],
        provider_options=[secenekler, {}],
        sess_options=rt.SessionOptions(),
    )
    ad = sess.get_inputs()[0].name
    for i in range(secenekler["advanced_options:calibration_frames"]):
        sess.run(None, {ad: kal[i: i + 1]})
    print(f"Derlendi: {art} ({len(list(art.iterdir()))} dosya). Kartta degerlendir.sh 'TIDL: evet' demeli.")


if __name__ == "__main__":
    main()
