"""TI AM67A (J722S / T3 Gemstone O1) için ONNX -> TIDL derleme betiği.

Linux x86_64 ortamında TI edgeai-tidl-tools (11_00_06_00) ile çalıştırılır.
Hedef kart C7x firmware sürümü: 11_00_00_00 (t3-gem-o1-edgeai 11.0).

Kalibrasyon verisi yalnızca eğitim setinden üretilir (test-seti/ kullanılmaz).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description="VibraNet2D ONNX -> TI AM67A TIDL derleyici")
    parser.add_argument("--onnx", type=Path, default=Path("model/vibranet2d.onnx"))
    parser.add_argument("--kalibrasyon", type=Path, required=True, help="kalibrasyon_girdileri.npy yolu")
    parser.add_argument("--cikti-artifacts", type=Path, default=Path("model/artifacts"))
    parser.add_argument("--bit", type=int, choices=(8, 16), default=8)
    parser.add_argument("--firmware", type=str, default="11_00_00_00")
    args = parser.parse_args()

    import onnx
    from onnx import shape_inference
    import onnxruntime as ort

    # TI TIDL parser tüm ara tensör şekillerinin (value_info) dolu olmasını ister
    onnx_model = shape_inference.infer_shapes(onnx.load(str(args.onnx)))
    onnx.save(onnx_model, str(args.onnx))

    tidl_tools = os.environ.get("TIDL_TOOLS_PATH")
    if not tidl_tools:
        raise RuntimeError("TIDL_TOOLS_PATH ortam değişkeni tanımlı değil (edgeai-tidl-tools x86_64 kurulumu gerekir).")

    if args.cikti_artifacts.exists():
        shutil.rmtree(args.cikti_artifacts)
    args.cikti_artifacts.mkdir(parents=True, exist_ok=True)

    kalib = np.load(args.kalibrasyon).astype(np.float32)
    print(f"Kalibrasyon tensörü yüklendi: {kalib.shape} ({kalib.dtype})")

    derleme_secenekleri = {
        "tidl_tools_path": tidl_tools,
        "artifacts_folder": str(args.cikti_artifacts),
        "tensor_bits": args.bit,
        "accuracy_level": 1,
        "debug_level": 1,
        "advanced_options:calibration_frames": int(min(len(kalib), 48)),
        "advanced_options:calibration_iterations": 10,
        "advanced_options:c7x_firmware_version": args.firmware,
    }

    oturum = ort.InferenceSession(
        str(args.onnx),
        providers=["TIDLCompilationProvider", "CPUExecutionProvider"],
        provider_options=[derleme_secenekleri, {}],
        sess_options=ort.SessionOptions(),
    )
    giris_adi = oturum.get_inputs()[0].name
    cikis_adi = oturum.get_outputs()[0].name

    for i in range(min(len(kalib), 48)):
        oturum.run([cikis_adi], {giris_adi: kalib[i : i + 1]})

    dosyalar = sorted(p.name for p in args.cikti_artifacts.rglob("*") if p.is_file())
    ozet = {
        "hedef_soc": "AM67A (J722S)",
        "c7x_firmware_version": args.firmware,
        "tensor_bits": args.bit,
        "kalibrasyon_ornek_sayisi": int(min(len(kalib), 48)),
        "artifact_dosya_sayisi": len(dosyalar),
        "artifact_dosyalari": dosyalar,
    }
    ozet_yolu = args.cikti_artifacts.parent / "derleme_ozeti.json"
    ozet_yolu.write_text(json.dumps(ozet, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"TIDL derleme tamamlandı: {len(dosyalar)} dosya -> {args.cikti_artifacts}")


if __name__ == "__main__":
    main()
