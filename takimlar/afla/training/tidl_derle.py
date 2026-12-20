#!/usr/bin/env python3
"""model/afla_yolo26n.onnx'i T3 Gemstone O1'in hızlandırıcısı (C7x + MMA) için TIDL ile derler (yalnız x86_64, training/Dockerfile).

    python3 training/tidl_derle.py <kalibrasyon klasörü> <çıktı adı, ör. artifacts> <8 | 16>

Çıktı: model/<ad>/ ve derleme özeti model/tidl_derleme.json.
Doğrulama: aynı kapsayıcıda src/degerlendir.py, TIDL'i x86 üzerinde öykünerek çalıştırır.
"""
import json
import os
import random
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime as ort

KARE, YINELEME = 20, 3
kalibrasyon, ad, bit = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3])
onnx_yolu = "model/afla_yolo26n.onnx"
artifacts = Path("model") / ad
onnx.shape_inference.infer_shapes_path(onnx_yolu, onnx_yolu)  # TIDL sabit şekil ister
shutil.rmtree(artifacts, ignore_errors=True)
artifacts.mkdir()


def hazirla(yol):
    bgr = cv2.resize(cv2.imread(str(yol)), (640, 480))
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)[None].astype(np.float32) / 255


yollar = sorted(kalibrasyon.rglob("*.jpg"))
random.Random(0).shuffle(yollar)
oturum = ort.InferenceSession(onnx_yolu, providers=["TIDLCompilationProvider", "CPUExecutionProvider"], provider_options=[{
    "tidl_tools_path": os.environ["TIDL_TOOLS_PATH"], "artifacts_folder": str(artifacts), "platform": "J7",
    "version": "7.2", "tensor_bits": bit, "debug_level": 0, "max_num_subgraphs": 16, "accuracy_level": 1,
    "advanced_options:calibration_frames": KARE, "advanced_options:calibration_iterations": YINELEME,
    "advanced_options:add_data_convert_ops": 3, "deny_list": ""}, {}])
for yol in yollar[:KARE]:
    oturum.run(None, {"girdi": hazirla(yol)})
del oturum
shutil.rmtree(artifacts / "tempDir", ignore_errors=True)

sayilar = (artifacts / "allowedNode.txt").read_text().split()
meta = dict(s.split("=", 1) for s in (artifacts / "onnxrtMetaData.txt").read_text().splitlines() if "=" in s)
alt_graf, dugum, i = int(sayilar[0]), 0, 1
for _ in range(alt_graf):
    dugum += int(sayilar[i])
    i += int(sayilar[i]) + 1
toplam = int(meta["numGraphNodes"])
ozet = {"alt_graf_sayisi": alt_graf, "ort_toplam_dugum": toplam, "tidl_dugum": dugum, "cpu_dugum": toplam - dugum,
        "bit": bit, "edgeai_tidl_tools": "11_00_06_00", "kalibrasyon_kare": KARE, "kalibrasyon_yineleme": YINELEME}
Path("model", "tidl_derleme" + ad.removeprefix("artifacts") + ".json").write_text(json.dumps(ozet, indent=2))
print(ozet, flush=True)
os._exit(0)  # TIDL'in kapanıştaki çökmesini atla; dosyalar yazıldı
