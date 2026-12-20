# dosya: 8_tidl_parcalari.py — v1: küçültülmüş SAM3 kodlayıcısını C7x hızlandırıcısı için katman katman parçalara ayırır
#
# Çıktı (D:\sam3-gemstone-veri\parca_672): her katman için kNN.onnx, 16 bit ad listesi ve kalibrasyon girdileri (kNN.npz).
# Ayrıca bas.onnx (yama + konum) ve son.onnx (256 kanala iniş): hafif oldukları için kartın ARM işlemcisinde çalışır.
# Çalıştırma:  python 8_tidl_parcalari.py        sonra WSL'de: bash tidl_hepsi.sh
import importlib
import json
import os

import cv2
import numpy as np
import onnx
import torch
import torch.nn as nn

import olc
from kart_bloklari import CardBlock, GlobalPart, stream_names
from kodlayici import window_order
from sam3_hafif import DROP_DETR_ENCODER, DROP_VISION, LightSam3, preprocess

GRID = (48, 48)
OUT = r"D:\sam3-gemstone-veri\parca_672"
CALIBRATION_FRAMES = 2       # TIDL'in kalibrasyonu yavaş (katman başına dakikalar); ölçekler 13 kareyle GPU'da hesaplanıyor

export = importlib.import_module("5_aktar")
simulation = importlib.import_module("niceleme_benzetim")


class Head(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.e = encoder
        self.register_buffer("position", encoder.position.repeat(1, encoder.windows, 1))

    def forward(self, pixels):
        e = self.e
        return e.norm(e.to_windows(e.patch(pixels)).reshape(1, -1, 1024) + self.position)


class Tail(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.e = encoder

    def forward(self, x):
        return self.e.proj2(self.e.proj1(self.e.to_map(x)))


def save(module, inputs, path, names):
    torch.onnx.export(module, inputs, path, opset_version=17, input_names=names, output_names=["cikti"], dynamo=False)
    export.clean(path, False)


def check(path, module, inputs, names):
    import onnxruntime as ort
    got = ort.InferenceSession(path, providers=["CPUExecutionProvider"]).run(None, {n: t.numpy() for n, t in zip(names, inputs)})[0]
    with torch.no_grad():
        return float(np.abs(got - module(*inputs).numpy()).max())


def main():
    os.makedirs(OUT, exist_ok=True)
    light = LightSam3(*GRID, DROP_VISION, DROP_DETR_ENCODER, dtype=torch.float32, device="cpu").eval()
    sim = simulation.SimEncoder(light)
    tokens = GRID[0] * GRID[1]
    names = olc.split_lists()["secim"]
    load = lambda n: torch.from_numpy(preprocess(cv2.imread(os.path.join(olc.DATA_DIR, "kareler", n + ".jpg")), *GRID))
    sim.calibrate([load(n).to("cuda") for n in names[::12]], 0.5, 8)
    encoder = sim.e.to("cpu")
    frames = [load(n) for n in names[5::len(names) // CALIBRATION_FRAMES][:CALIBRATION_FRAMES]]
    head, tail = Head(encoder).eval(), Tail(encoder).eval()
    with torch.no_grad():
        states = [head(f) for f in frames]
    save(head, frames[0], os.path.join(OUT, "bas.onnx"), ["girdi"])
    steps = []
    for number, block in enumerate(sim.blocks):
        source, ready = block.b, block.ready
        scales = (1 / ready["s1"].cpu(), 1 / ready["s2"].cpu())
        name = f"k{number:02d}"
        path = os.path.join(OUT, name + ".onnx")
        with torch.no_grad():
            following = [source(s if source.is_global else s.reshape(-1, 576, 1024)).reshape(1, tokens, 1024) for s in states]
        if source.is_global:
            module = GlobalPart(source, tokens, scales=scales).eval()
            input_names = ["sorgu", "girdi", "kosinus", "sinus"]
            cut = lambda t, w, axis: t.narrow(axis, w * 576, 576)
            samples = [(cut(s, w, 1), s, cut(module.cos, w, 2), cut(module.sin, w, 2)) for s, w in zip(states, (0, 3))]
            targets = [cut(f, w, 1) for f, w in zip(following, (0, 3))]
            np.savez(os.path.join(OUT, name + "_konum.npz"), kosinus=module.cos.numpy(), sinus=module.sin.numpy())
        else:
            module = CardBlock(source, tokens, scales=scales).eval()
            input_names, samples, targets = ["girdi"], [(s,) for s in states], following
        save(module, samples[0], path, input_names)
        graph_model = onnx.load(path)
        with open(os.path.join(OUT, name + ".onalti"), "w") as file:
            file.write(",".join(stream_names(graph_model.graph, ("girdi", "sorgu"))))
        np.savez(os.path.join(OUT, name + ".npz"), **{n: np.stack([s[i].numpy() for s in samples]) for i, n in enumerate(input_names)})
        with torch.no_grad():
            true_error = max(float((module(*s) - t).abs().max()) for s, t in zip(samples, targets))
        print(f"{name} {'genel   ' if source.is_global else 'pencereli'} ONNX farkı {check(path, module, samples[0], input_names):.1e}, "
              f"orijinal SAM3 katmanına fark {true_error:.1e}", flush=True)
        steps.append({"ad": name, "tur": "genel" if source.is_global else "pencereli"})
        states = following
    save(tail, states[0], os.path.join(OUT, "son.onnx"), ["girdi"])
    with open(os.path.join(OUT, "zincir.json"), "w", encoding="utf-8") as file:
        json.dump({"izgara": GRID, "parca_sayisi": tokens, "adimlar": steps}, file, indent=1)


if __name__ == "__main__":
    main()
