#!/usr/bin/env python3
"""ONNX modelini T3 Gemstone O1 (AM67A / J722S) için TIDL ile derler.

x86-64 Ubuntu 22.04'te (WSL olur) çalışır; TI derleme araçları kartta ya da Windows'ta çalışmaz.
Kurulum: training/README.md ("TIDL derleme ortamı"). Araç sürümü 11_00_06_00 olmalı: 11_00_08_00 ile
derlenen artefakt kartın 11.0 paketinde açılmıyor (forum #928, #984).

    export TIDL_TOOLS_PATH=~/edgeai-tidl-tools/tools/AM67A/tidl_tools
    export LD_LIBRARY_PATH=$TIDL_TOOLS_PATH:$LD_LIBRARY_PATH
    python3 tidl_derle.py --model-dizini ../model --kalibrasyon <goruntu_klasoru> [--bit 8]

Çıktı: model/artifacts/ (kartın yüklediği TIDL ağı) ve model/derleme.json (C7x/CPU düğüm sayıları).
Kalibrasyon görüntüleri eğitim verisinden seçilir; test seti görüntüleri KULLANILMAZ.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

KALIBRASYON = 24


def tensor(yol: Path, g: int, y: int) -> np.ndarray:
    bgr = cv2.imread(str(yol), cv2.IMREAD_COLOR)
    rgb = cv2.cvtColor(cv2.resize(bgr, (g, y), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    return np.ascontiguousarray(rgb.transpose(2, 0, 1)[None], dtype=np.float32)


def derle(a, bilgi) -> None:
    import onnxruntime
    yollar = sorted(p for p in a.kalibrasyon.iterdir() if p.suffix.lower() in (".jpg", ".png"))
    if len(yollar) > KALIBRASYON:
        yollar = [yollar[int(i * len(yollar) / KALIBRASYON)] for i in range(KALIBRASYON)]
    g, y = bilgi["girdi"]["genislik"], bilgi["girdi"]["yukseklik"]
    girdiler = [tensor(p, g, y) for p in yollar]
    artifacts = a.model_dizini / "artifacts"
    shutil.rmtree(artifacts, ignore_errors=True)
    artifacts.mkdir(parents=True)
    secenekler = {
        "tidl_tools_path": os.environ["TIDL_TOOLS_PATH"],
        "artifacts_folder": str(artifacts),
        "tensor_bits": a.bit,
        "accuracy_level": 1,
        "debug_level": 0,
        "advanced_options:calibration_frames": len(girdiler),
        "advanced_options:calibration_iterations": 5,
        "advanced_options:c7x_firmware_version": "11_00_00_00",
        "advanced_options:quantization_scale_type": 4,
        "advanced_options:activation_clipping": 1,
        "advanced_options:weight_clipping": 1,
        "advanced_options:bias_calibration": 1,
        "advanced_options:add_data_convert_ops": 3,
        "ti_internal_nc_flag": 83886080,
    }
    oturum = onnxruntime.InferenceSession(str(a.model_dizini / bilgi["onnx"]),
                                          providers=["TIDLCompilationProvider", "CPUExecutionProvider"],
                                          provider_options=[secenekler, {}])
    for t in girdiler:
        oturum.run(None, {bilgi["girdi"]["ad"]: t})
    del oturum
    print("DERLEME_TAMAM", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model-dizini", type=Path, required=True)
    ap.add_argument("--kalibrasyon", type=Path, required=True)
    ap.add_argument("--bit", type=int, choices=[8, 16], default=8)
    ap.add_argument("--asama", choices=["ana", "derle"], default="ana", help=argparse.SUPPRESS)
    a = ap.parse_args()
    a.model_dizini, a.kalibrasyon = a.model_dizini.resolve(), a.kalibrasyon.resolve()
    if "TIDL_TOOLS_PATH" not in os.environ:
        print("HATA: TIDL_TOOLS_PATH tanımlı değil", file=sys.stderr)
        return 2
    bilgi = json.loads((a.model_dizini / "model_bilgisi.json").read_text(encoding="utf-8"))
    if a.asama == "derle":
        derle(a, bilgi)
        return 0
    # TIDL hata verirse Python'u çökertebilir: derleme ayrı süreçte, günlük dosyaya
    gunluk_yolu = a.model_dizini / "derleme_gunlugu.txt"
    t0 = time.time()
    with open(gunluk_yolu, "w", encoding="utf-8") as f:
        kod = subprocess.call([sys.executable, __file__, "--model-dizini", str(a.model_dizini), "--kalibrasyon",
                               str(a.kalibrasyon), "--bit", str(a.bit), "--asama", "derle"],
                              stdout=f, stderr=subprocess.STDOUT)
    gunluk = gunluk_yolu.read_text(encoding="utf-8", errors="replace")
    artifacts = a.model_dizini / "artifacts"
    surum = Path(os.environ["TIDL_TOOLS_PATH"]) / "version.txt"
    rapor = {"tidl_araclari": surum.read_text().strip().splitlines() if surum.exists() else None,
             "bit": a.bit, "sure_sn": round(time.time() - t0), "cikis_kodu": kod}
    if m := re.search(r"\|\s*C7x\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|", gunluk):
        rapor["c7x_dugum"], rapor["alt_grafik"] = int(m.group(1)), int(m.group(2))
    if m := re.search(r"\|\s*CPU\s*\|\s*(\d+)\s*\|", gunluk):
        rapor["cpu_dugum"] = int(m.group(1))
    net = artifacts / "subgraph_0_tidl_net.bin"
    if net.exists():
        rapor["tidl_net_baslik"] = hex(struct.unpack("<I", net.read_bytes()[:4])[0])  # 0x20250429 beklenir
    rapor["basarili"] = kod == 0 and "DERLEME_TAMAM" in gunluk and net.exists()
    if rapor["basarili"]:
        shutil.rmtree(artifacts / "tempDir", ignore_errors=True)
    else:
        rapor["hata"] = " | ".join(gunluk.strip().splitlines()[-6:])[-800:]
    (a.model_dizini / "derleme.json").write_text(json.dumps(rapor, ensure_ascii=False, indent=1) + "\n",
                                                 encoding="utf-8")
    print(json.dumps(rapor, ensure_ascii=False, indent=1))
    return 0 if rapor["basarili"] else 1


if __name__ == "__main__":
    sys.exit(main())
