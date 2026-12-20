# dosya: 8d_kart_parcalari.py — v5 (dikey softmax, HardSwish, 8 bit çıkışlı evrişimler; genel katman iki parça): küçültülmüş SAM3 kodlayıcısını GERÇEK KARTTA çalışan boyda parçalara ayırır (TIDL 11_00_00_00)
#
# 8_tidl_parcalari.py'nin parçaları bilgisayardaki benzetimde çalışıp gerçek kartta çalışmadı (18 Aralık 2026'da ölçüldü):
#   - yatay eksenli softmax C7x'i donduruyor (aynı ya da sonraki turda) -> softmax dikey eksende, pencereli katman tek pencere (576), kare başına 4 kez
#   - 576 sorgulu genel katman 64 MB'lık C7x belleğine sığmıyor      -> dikkat kısmı (kNN) 288 sorgu, kare başına 8 kez
#   - 2368 kanallı evrişim 288 parçalık ızgarada donuyor             -> ileri besleme kısmı ayrı parça (kNNi), 576'yla, kare başına 4 kez
#   - 8 bit GELU "algInit failed with status = 6" ile kurulmuyor, 16 bit GELU'lu parçalar çalışırken donuyor
#                                                                     -> GELU'ya uydurulmuş 8 bit HardSwish (CardFeedForward)
# SAM3'ün ağırlıkları eğitilmez. HardSwish dışında hesap da aynıdır; uydurmanın dB'si her katman için yazılır.
#
# Çalıştırma: python 8d_kart_parcalari.py     sonra WSL'de: bash tidl_kart.sh parca_672i 12 k00 k01 ... k21 k05i k13i k19i
import importlib
import json
import os
import sys

import cv2
import numpy as np
import onnx
import torch

import olc
from giris_tamponu import add_buffer
from kart_bloklari import HEADS, FeedForwardPart, GlobalAttentionPart, WindowPart, stream_names, widened_names
from sam3_hafif import DROP_DETR_ENCODER, DROP_VISION, LightSam3, preprocess

# ==== AYARLAR (buradan değiştir) ====
GRID = (48, 48)
OUT = os.path.join(r"D:\sam3-gemstone-veri", sys.argv[1] if len(sys.argv) > 1 else "parca_672i")
SAMPLES = r"D:\sam3-gemstone-veri\sinama_v"      # doğruluk sınaması: kalibrasyonda kullanılmayan bir kare
WINDOW, QUERY = 576, 288
CALIBRATION_FRAMES = 2
CALIBRATION_WINDOWS = ((0, 0), (0, 3), (1, 1), (1, 2))      # (kare, pencere): her pencere konumu bir kez

old = importlib.import_module("8_tidl_parcalari")
simulation = importlib.import_module("niceleme_benzetim")


def main():
    os.makedirs(OUT, exist_ok=True), os.makedirs(SAMPLES, exist_ok=True)
    light = LightSam3(*GRID, DROP_VISION, DROP_DETR_ENCODER, dtype=torch.float32, device="cpu").eval()
    sim = simulation.SimEncoder(light)
    tokens = GRID[0] * GRID[1]
    names = olc.split_lists()["secim"]

    def load(name):
        return torch.from_numpy(preprocess(cv2.imread(os.path.join(olc.DATA_DIR, "kareler", name + ".jpg")), *GRID))

    sim.calibrate([load(name).to("cuda") for name in names[::12]], 0.5, 8)
    encoder = sim.e.to("cpu")
    chosen = names[5::len(names) // CALIBRATION_FRAMES][:CALIBRATION_FRAMES]
    unseen = next(name for name in names[7:] if name not in chosen)
    head, tail = old.Head(encoder).eval(), old.Tail(encoder).eval()
    with torch.no_grad():
        states = [head(load(name)) for name in chosen + [unseen]]      # son sıradaki yalnız sınama içindir
    old.save(head, load(chosen[0]), os.path.join(OUT, "bas.onnx"), ["girdi"])
    steps = []

    def write(name, kind, module, input_names, samples, targets, test, expected, note=""):
        """Parçayı ONNX'e yazar, 16 bit listesini ve kalibrasyon/sınama girdilerini kaydeder, SAM3 katmanıyla farkını denetler."""
        path = os.path.join(OUT, name + ".onnx")
        raw = path + ".ham"
        old.save(module, samples[0], raw, input_names)
        buffers = add_buffer(raw, path)
        os.remove(raw)
        graph = onnx.load(path).graph
        listed = buffers + stream_names(graph, ("girdi", "sorgu", "girdi_tampon", "sorgu_tampon")) + widened_names(graph)
        if any(node.op_type == "Erf" for node in graph.node):
            raise SystemExit("Parçada GELU kaldı: gerçek kartta yüklenmez.")
        with open(os.path.join(OUT, name + ".onalti"), "w", encoding="utf-8") as file:
            file.write(",".join(dict.fromkeys(listed)))
        np.savez(os.path.join(OUT, name + ".npz"), **{key: np.stack([s[i].numpy() for s in samples]) for i, key in enumerate(input_names)})
        np.savez(os.path.join(SAMPLES, name + ".npz"), beklenen=expected.numpy(), **{key: value.numpy() for key, value in zip(input_names, test)})
        with torch.no_grad():
            signal = sum(float(((t - s[0]) ** 2).sum()) for s, t in zip(samples, targets))
            noise = sum(float(((module(*s) - t) ** 2).sum()) for s, t in zip(samples, targets))
        axes = [attribute.i for node in graph.node if node.op_type == "Softmax" for attribute in node.attribute if attribute.name == "axis"]
        if any(axis != 2 for axis in axes):
            raise SystemExit("Softmax dikey (eksen 2) olmalı: yatay olanı gerçek kartta donuyor.")
        print(f"{name:5s} {kind:9s} ONNX farkı {old.check(path, module, samples[0], input_names):.1e}, SAM3 katmanıyla uyum {10 * np.log10(signal / max(noise, 1e-12)):.1f} dB{note}", flush=True)
        steps.append({"ad": name, "tur": kind})

    def window(tensors, frame, place, size=WINDOW):
        return tensors[frame].narrow(1, place * size, size).contiguous()

    for number, block in enumerate(sim.blocks):
        source, ready = block.b, block.ready
        scales = (1 / ready["s1"].cpu(), 1 / ready["s2"].cpu())
        name, unseen_frame = f"k{number:02d}", CALIBRATION_FRAMES
        with torch.no_grad():
            following = [source(s if source.is_global else s.reshape(-1, WINDOW, 1024)).reshape(1, tokens, 1024) for s in states]
        if source.is_global:
            attention = GlobalAttentionPart(source, tokens, scales=scales).eval()
            attention.query = QUERY
            angles = [table.transpose(2, 3).repeat(1, HEADS, 1, 1) for table in (attention.cos, attention.sin)]      # [1,16,64,T]
            np.savez(os.path.join(OUT, name + "_konum.npz"), kosinus=angles[0].numpy(), sinus=angles[1].numpy())

            def question(frame, place):
                return (window(states, frame, place, QUERY), states[frame], *(table.narrow(3, place * QUERY, QUERY).contiguous() for table in angles))
            with torch.no_grad():
                middle = [torch.cat([attention(*question(frame, place)) for place in range(tokens // QUERY)], 1) for frame in range(len(states))]
            picks = [(frame, 2 * place + frame) for frame, place in CALIBRATION_WINDOWS]
            write(name, "genel", attention, ["sorgu", "girdi", "kosinus", "sinus"], [question(*pick) for pick in picks],
                  [window(middle, *pick, QUERY) for pick in picks], question(unseen_frame, 3), window(middle, unseen_frame, 3, QUERY))
            module, tensors = FeedForwardPart(source, WINDOW, scales=scales).eval(), middle
            part, kind = name + "i", "ileri"
        else:
            module, tensors = WindowPart(source, WINDOW, scales=scales).eval(), states
            part, kind = name, "pencereli"
        fitted = module.use_hardswish([(window(tensors, frame, place),) for frame in range(CALIBRATION_FRAMES) for place in range(tokens // WINDOW)])
        write(part, kind, module, ["girdi"], [(window(tensors, *pick),) for pick in CALIBRATION_WINDOWS], [window(following, *pick) for pick in CALIBRATION_WINDOWS],
              (window(tensors, unseen_frame, 2),), window(following, unseen_frame, 2), f", HardSwish uydurması {fitted} dB")
        states = following
    old.save(tail, states[0], os.path.join(OUT, "son.onnx"), ["girdi"])
    with open(os.path.join(OUT, "zincir.json"), "w", encoding="utf-8") as file:
        json.dump({"izgara": GRID, "parca_sayisi": tokens, "pencere": WINDOW, "sorgu": QUERY, "adimlar": steps}, file, indent=1)


if __name__ == "__main__":
    main()
