# dosya: 22_canli_parcalar.py — v1: canlı kamera için küçük girişli SAM3'ün kart parçaları (eğitim yok)
#
# Pencereli katmanlar (kNN), genel katmanların ileri beslemesi (kNNi), bas ve dNi parçaları 576'lık pencerelerle çalışır ve girişin
# boyuna bağlı değildir: model_672 için derlenenler aynen kullanılır. Burada yalnız girişe bağlı olanlar üretilir:
#   genel dikkat (k05, k13, k19), son, DETR öz dikkati (d0..d4), ARM'daki çözücü sonu, sabitler.
# Çalıştırma: python 22_canli_parcalar.py 24 48        (dikey, yatay ızgara; 24 24 -> 336x336, 24 48 -> 672x336)
#   sonra WSL'de: bash tidl_kart.sh canli_24x48 9 k05 k13 k19 son d0 d1 d2 d3 d4
import importlib
import json
import os
import sys

import cv2
import numpy as np
import onnx
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic

import olc
from giris_tamponu import add_buffer
from kart_bloklari import HEADS, WIDTH, DetrCrossPart, DetrPart, DetrSelfPart, GlobalAttentionRepaired, WindowPart, repaired_names, stream_names, widened_names
from sam3_hafif import DROP_DETR_ENCODER, DROP_VISION, LightSam3, preprocess

# ==== AYARLAR (buradan değiştir) ====
GRID = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 else (24, 48)
DATA = r"D:\sam3-gemstone-veri"
SET = "canli_%dx%d" % GRID
OUT, SAMPLES = os.path.join(DATA, SET), os.path.join(DATA, "sinama_" + SET)
WINDOW = 576
QUERY = 288                       # 576 sorguyla derlenince TIDL verimsiz bir düzen seçti (benzetimde 1958 ms); 288 kartta çalıştığı bilinen boy
ONLY_GLOBAL = "--yalniz-genel" in sys.argv      # yalnız k05, k13, k19'u yeniden yazar
DECODER_LAYERS = 4

old = importlib.import_module("8_tidl_parcalari")
detr = importlib.import_module("15_detr_parcalari")
edges = importlib.import_module("16_bas_son")
simulation = importlib.import_module("niceleme_benzetim")
detr.GRID = edges.GRID = GRID     # DecoderTail ve TailPart ızgarayı modül sabitinden okur


def load(name):
    return torch.from_numpy(preprocess(cv2.imread(os.path.join(olc.DATA_DIR, "kareler", name + ".jpg")), *GRID))


def write(name, module, inputs, samples, targets, test, expected, names16):
    """Parçayı ONNX'e yazar; 16 bit listesini, kalibrasyon ve sınama girdilerini kaydeder, SAM3 ile uyumunu yazar."""
    path = os.path.join(OUT, name + ".onnx")
    old.save(module, samples[0], path + ".ham", inputs)
    buffers = add_buffer(path + ".ham", path)
    os.remove(path + ".ham")
    graph = onnx.load(path).graph
    axes = [attribute.i for node in graph.node if node.op_type == "Softmax" for attribute in node.attribute if attribute.name == "axis"]
    if axes not in ([], [2]) or any(node.op_type == "Erf" for node in graph.node):
        raise SystemExit(f"{name}: softmax {axes} ya da GELU kartta çalışmaz (tek ve dikey softmax, HardSwish olmalı).")
    with open(os.path.join(OUT, name + ".onalti"), "w", encoding="utf-8") as file:
        file.write(",".join(dict.fromkeys(names16(graph, buffers))))
    np.savez(os.path.join(OUT, name + ".npz"), **{key: np.stack([s[i].numpy() for s in samples]) for i, key in enumerate(inputs)})
    np.savez(os.path.join(SAMPLES, name + ".npz"), beklenen=expected.numpy(), **{key: value.numpy() for key, value in zip(inputs, test)})
    signal = sum(float((t ** 2).sum()) for t in targets)
    noise = sum(float(((module(*s) - t) ** 2).sum()) for s, t in zip(samples, targets))
    print(f"{name:4s} SAM3 ile uyum {10 * np.log10(signal / max(noise, 1e-12)):.0f} dB, ONNX farkı {old.check(path, module, samples[0], inputs):.1e}", flush=True)


@torch.no_grad()
def main():
    os.makedirs(OUT, exist_ok=True), os.makedirs(SAMPLES, exist_ok=True)
    light = LightSam3(*GRID, DROP_VISION, DROP_DETR_ENCODER, dtype=torch.float32, device="cpu").eval()
    tokens = GRID[0] * GRID[1]
    windows = tokens // WINDOW
    names = olc.split_lists()["secim"]
    sim = simulation.SimEncoder(light)
    sim.calibrate([load(name).to("cuda") for name in names[::12]], 0.5, 8)
    encoder = sim.e.to("cpu")
    chosen = names[5::len(names) // 4][:4]
    chosen.append(next(name for name in names[7:] if name not in chosen))      # sonuncu yalnız sınama
    frames, last = range(4), 4
    picks = [(frame, frame % (tokens // QUERY)) for frame in frames]
    cut = lambda x, place, size=WINDOW: x.narrow(1, place * size, size).contiguous()

    def wide(graph, buffers):
        return buffers + stream_names(graph, ("girdi", "sorgu", "girdi_tampon", "sorgu_tampon")) + widened_names(graph)

    head = old.Head(encoder).eval()
    states = [head(load(name)) for name in chosen]
    for number, block in enumerate(sim.blocks):
        source, ready = block.b, block.ready
        following = [source(s if source.is_global else s.reshape(-1, WINDOW, WIDTH)).reshape(1, tokens, WIDTH) for s in states]
        if source.is_global:
            name, scales = f"k{number:02d}", (1 / ready["s1"].cpu(), 1 / ready["s2"].cpu())
            if windows == 1:                                  # tek pencere: genel katman da pencereli katman gibi tek parça olur
                part = WindowPart(source, WINDOW, scales=scales).eval()
                part.use_hardswish([(states[frame],) for frame in frames])
                write(name, part, ["girdi"], [(states[frame],) for frame in frames], [following[frame] for frame in frames],
                      (states[last],), following[last], wide)
            else:
                part = GlobalAttentionRepaired(source, tokens, scales=scales).eval()
                part.query = QUERY
                part.prepare()
                angles = [table.transpose(2, 3).repeat(1, HEADS, 1, 1) for table in (part.cos, part.sin)]
                np.savez(os.path.join(OUT, name + "_konum.npz"), kosinus=angles[0].numpy(), sinus=angles[1].numpy())
                low = 258 / tokens
                factors = dict(zip(picks, (1.0, low, 1.0, (1 + low) / 2)))      # nedeni GlobalAttentionRepaired'de
                ask = lambda frame, place, factor=1.0: (cut(states[frame], place, QUERY), states[frame], *(table.narrow(3, place * QUERY, QUERY).contiguous() for table in angles), torch.full((1, HEADS, 64, 576), factor))

                def attended(frame, place):                    # SAM3 katmanının yalnız dikkat kısmı, o pencere için
                    x = states[frame].reshape(1, tokens, WIDTH)
                    y = source.norm1(x)
                    q, k = source.rotate(source.heads(source.q(y), tokens)), source.rotate(source.heads(source.k(y), tokens))
                    table = torch.softmax(torch.matmul(q * source.scale, k.transpose(2, 3)), -1)
                    z = torch.matmul(table, source.heads(source.v(y), tokens)).transpose(1, 2).reshape(1, tokens, WIDTH)
                    return cut(x + source.o(z), place, QUERY)
                write(name, part, ["sorgu", "girdi", "kosinus", "sinus", "bir"], [ask(*pick, factors[pick]) for pick in picks], [attended(*pick) for pick in picks],
                      ask(last, 1), attended(last, 1), lambda graph, buffers: wide(graph, buffers) + repaired_names(graph))
        states = following

    if ONLY_GLOBAL:
        return
    # Son: pencere sırası -> satır sırası kartta numpy ile yapılır; 1024 -> 256 kanala iniş C7x'te
    tail = edges.TailPart(encoder).eval()
    raster = [torch.from_numpy(edges.to_raster(x.numpy())) for x in states]
    features = [tail(x) for x in raster]
    write("son", tail, ["girdi"], [(raster[frame],) for frame in frames], [features[frame] for frame in frames], (raster[last],), features[last],
          lambda graph, buffers: ["girdi"] + [node.output[0] for node in graph.node])

    position, text = light.position_map.float().flatten(2).transpose(1, 2), light.text_features
    states = [[f, f] for f in features]                        # [kare][istem]
    slices = [(frame, frame % 2, (frame // 2) % windows) for frame in frames]
    steps = []
    for number, layer in enumerate(light.detr_encoder.layers):
        seen, hooks = {"konumlu": [], "n1": [], "n2": [], "n3": []}, []
        for key, module in (("n1", layer.layer_norm1), ("n2", layer.layer_norm2), ("n3", layer.layer_norm3)):
            def watch(module, _, output, key=key):
                seen[key].append(((output - module.bias) / module.weight).abs().amax((0, 1)))
                if key == "n1":
                    seen["konumlu"].append((output + position).abs().amax((0, 1)))
            hooks.append(module.register_forward_hook(watch))
        following = [[layer(states[frame][prompt], text[prompt:prompt + 1], position) for prompt in range(2)] for frame in range(5)]
        for hook in hooks:
            hook.remove()
        peaks = {key: torch.stack(values).amax(0) for key, values in seen.items()}
        first, second = DetrSelfPart(layer, position, peaks).eval(), DetrCrossPart(layer, position, peaks).eval()
        ask = lambda frame, prompt, place: (cut(states[frame][prompt], place), states[frame][prompt], first.position_input(place * DetrPart.query))
        middle = lambda frame, prompt, place: cut(states[frame][prompt] + layer.dropout(layer.self_attn(*[layer.layer_norm1(states[frame][prompt]) + position] * 2, layer.layer_norm1(states[frame][prompt]))[0]), place)
        write(f"d{number}", first, ["sorgu", "girdi", "konum"], [ask(*pick) for pick in slices], [middle(*pick) for pick in slices],
              ask(last, 1, windows - 1), middle(last, 1, windows - 1), lambda graph, buffers: buffers + detr.wide_names(graph, buffers) + detr.fine_softmax(graph))
        words = [second.text_inputs(text[prompt:prompt + 1]) for prompt in range(2)]
        np.savez(os.path.join(OUT, f"d{number}_sabit.npz"), konum=first.place.numpy())
        np.savez(os.path.join(OUT, f"d{number}i_sabit.npz"), metin_k=torch.cat([w[0] for w in words]).numpy(), metin_v=torch.cat([w[1] for w in words]).numpy())
        steps += [{"ad": f"d{number}", "tur": "detr_oz", "ortak": number == 0}, {"ad": f"d{number}i", "tur": "detr_capraz"}]
        states = following

    for depth in (DECODER_LAYERS, 3, 2):                       # çözücü derinliği: canlıda hangisinin yeteceği ölçülecek
        full = light.detr_decoder.layers
        light.detr_decoder.layers = torch.nn.ModuleList(list(full)[:depth])
        decoder, encoded = detr.DecoderTail(light).eval(), torch.cat(states[0])
        path = os.path.join(OUT, f"cozucu_son_{depth}.onnx")
        torch.onnx.export(decoder, encoded, path, opset_version=17, input_names=["girdi"], output_names=["skor", "kutu"], dynamo=False, do_constant_folding=True)
        export = importlib.import_module("5_aktar")
        export.clean(path, False)
        print(f"çözücü sonu {depth} katman: ONNX farkı {export.compare(path, decoder, encoded):.1e}", flush=True)
        quantize_dynamic(path, path.replace(".onnx", "_int8.onnx"), weight_type=QuantType.QInt8, per_channel=True, op_types_to_quantize=["MatMul", "Gemm"], extra_options={"MatMulConstBOnly": True})
        light.detr_decoder.layers = full
    with open(os.path.join(OUT, "zincir_detr.json"), "w", encoding="utf-8") as file:
        json.dump({"izgara": GRID, "parca_sayisi": tokens, "pencere": WINDOW, "sorgu": QUERY, "dilim": DetrPart.query, "adimlar": steps}, file, indent=1)


if __name__ == "__main__":
    main()
