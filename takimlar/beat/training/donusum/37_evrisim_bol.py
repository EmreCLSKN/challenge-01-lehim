# dosya: 37_evrisim_bol.py — v1: büyük SAM3 katmanlarındaki 1024x1024 evrişimleri dörde böler (hesap aynı, kartta katman başına 57 -> 48 ms)
# Çalıştırma: python 37_evrisim_bol.py     sonra WSL'de: bash tidl_kart.sh bolunmus_672i 12 k00 k01 ...  (dizi adları aşağıda)
import os
import shutil

import numpy as np
import onnx
import onnxruntime as ort

from evrisim_bol import split_convs

DATA = r"D:\sam3-gemstone-veri"
GLOBALS = ("k05", "k13", "k19")
JOBS = (("parca_672i", "bolunmus_672i", "sinama_v", [f"k{number:02d}" for number in range(22) if f"k{number:02d}" not in GLOBALS]),
        ("canli_24x24", "bolunmus_24x24", "sinama_canli_24x24", GLOBALS), ("canli_24x48", "bolunmus_24x48", "sinama_canli_24x48", GLOBALS))

for source, target, samples, names in JOBS if len(__import__("sys").argv) < 2 else [job for job in JOBS if job[1] == __import__("sys").argv[1]]:
    os.makedirs(os.path.join(DATA, target), exist_ok=True)
    worst = 0.0
    for name in names:
        before, after = os.path.join(DATA, source, name), os.path.join(DATA, target, name)
        model = onnx.load(before + ".onnx")
        count = split_convs(model, lambda inputs, outputs: 4 if (inputs, outputs) == (1024, 1024) else 1)
        onnx.checker.check_model(model)
        onnx.save(model, after + ".onnx")
        for extension in (".npz", ".onalti"):
            shutil.copyfile(before + extension, after + extension)
        data = {key: value for key, value in np.load(os.path.join(DATA, samples, name + ".npz")).items() if key != "beklenen"}
        one, two = (ort.InferenceSession(path + ".onnx", providers=["CPUExecutionProvider"]).run(None, data)[0] for path in (before, after))
        worst = max(worst, float(np.abs(one - two).max()))
        if count != 4:
            raise SystemExit(f"{name}: 4 evrişim beklenirken {count} bölündü")
    print(f"{target}: {len(names)} parça, en büyük fark {worst:.1e}", flush=True)
