# dosya: 34_cozucu_parcalari.py — v1: sorgu çözücüyü C7x parçalarına ayırır (120 sorgu, 4 katman; eğitim yok)
#
# İlk katmanın öz ve metin dikkati görüntüye bağlı değildir: önceden hesaplanıp sabit yazılır. Geriye 10 parça kalır.
# Çalıştırma: python 34_cozucu_parcalari.py 24 24      sonra WSL'de: bash tidl_kart.sh cozucu_24x24 10 c0g c1o c1m c1g c2o c2m c2g c3o c3m c3g
import importlib
import json
import os
import sys

import cv2
import numpy as np
import onnx
import torch

import cozucu_bloklari as blocks
import olc
from kodlayici import Encoder
from sam3_hafif import DROP_DETR_ENCODER, DROP_VISION, LightSam3, preprocess

# ==== AYARLAR (buradan değiştir) ====
GRID = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 else (24, 24)
DATA = r"D:\sam3-gemstone-veri"
SET = "cozucu_%dx%d" % GRID
OUT, SAMPLES, LAYERS, COUNT = os.path.join(DATA, SET), os.path.join(DATA, "sinama_" + SET), 4, "120"
PICKS, TEST = ((0, 0), (1, 1), (2, 0), (3, 1)), (4, 0)          # (kare, istem): kalibrasyon ve sınama

old = importlib.import_module("8_tidl_parcalari")


def write(name, module, inputs, samples, test):
    path = os.path.join(OUT, name + ".onnx")
    old.save(module, samples[0], path, inputs)
    graph = onnx.load(path).graph
    axes = [attribute.i for node in graph.node if node.op_type == "Softmax" for attribute in node.attribute if attribute.name == "axis"]
    if axes != [2]:
        raise SystemExit(f"{name}: parçada tek ve dikey softmax olmalı, {axes} var")
    with open(os.path.join(OUT, name + ".bit"), "w", encoding="utf-8") as file:
        file.write("16")                                      # tamamı 16 bit: kartta 15 -> 52 dB, süre aynı (parçalar küçük)
    np.savez(os.path.join(OUT, name + ".npz"), **{key: np.stack([sample[i].numpy() for sample in samples]) for i, key in enumerate(inputs)})
    np.savez(os.path.join(SAMPLES, name + ".npz"), beklenen=module(*test).numpy(), **{key: value.numpy() for key, value in zip(inputs, test)})
    print(f"{name}: ONNX farkı {old.check(path, module, samples[0], inputs):.1e}, girdi aralıkları {[round(float(max(sample[i].abs().max() for sample in samples)), 1) for i in range(len(inputs))]}", flush=True)


@torch.no_grad()
def main():
    os.makedirs(OUT, exist_ok=True), os.makedirs(SAMPLES, exist_ok=True)
    detr = importlib.import_module("15_detr_parcalari")
    detr.GRID = GRID
    light = LightSam3(*GRID, DROP_VISION, DROP_DETR_ENCODER, dtype=torch.float32, device="cpu").eval()
    decoder = light.detr_decoder
    decoder.layers = torch.nn.ModuleList(list(decoder.layers)[:LAYERS])
    index = torch.tensor(json.load(open(os.path.join(DATA, "canli", "sorgular_%dx%d.json" % GRID)))[COUNT])
    decoder.query_embed.weight.data, decoder.reference_points.weight.data = decoder.query_embed.weight.data[index], decoder.reference_points.weight.data[index]
    names = olc.split_lists()["secim"]
    chosen = names[5::len(names) // 4][:4]
    chosen.append(next(name for name in names[7:] if name not in chosen))
    encoder, text = Encoder(light).eval(), light.text_features
    position = light.position_map.float().flatten(2).transpose(1, 2)
    vision = []                                                # [kare] -> [2,T,256]: DETR kodlayıcısından çıkan görüntü
    for name in chosen:
        state = encoder(torch.from_numpy(preprocess(cv2.imread(os.path.join(olc.DATA_DIR, "kareler", name + ".jpg")), *GRID))).flatten(2).transpose(1, 2).expand(2, -1, -1)
        for layer in light.detr_encoder.layers:
            state = layer(state, text, position.expand(2, -1, -1))
        vision.append(state)
    reference = [detr.DecoderTail(light).eval()(state) for state in vision]      # özgün çözücünün skorları ve kutuları

    glue, finals = blocks.glue_constants(decoder, GRID), blocks.final_constants(light)
    start = decoder.reference_points.weight.data.sigmoid().numpy()
    code, slope = torch.from_numpy(blocks.glue_code(start)), torch.from_numpy(blocks.glue_slope(start, glue))
    hidden = torch.cat([decoder.presence_token.weight, decoder.query_embed.weight])[None]
    every = [(frame, prompt) for frame in range(len(vision)) for prompt in range(2)]
    boxes, states = {key: start for key in every}, {key: hidden for key in every}
    codes, slopes = {key: code for key in every}, {key: slope for key in every}
    peak = lambda tensors: torch.stack([tensor.abs().amax((0, 1)) for tensor in tensors]).amax(0)
    for number, layer in enumerate(decoder.layers):
        places = {key: torch.nn.functional.pad(decoder.ref_point_head(codes[key][:, 1:]), (0, 0, 1, 0)) for key in every}
        first = blocks.SelfPart(layer, decoder, {"soru": peak([states[key] + places[key] for key in every]), "girdi": peak(states.values())}).eval()
        both = {key: first(states[key], codes[key]) for key in every}
        second = blocks.TextPart(layer, decoder, {"soru": peak([both[key][:, :121] + both[key][:, 121:] for key in every])}).eval()
        words = [second.text_inputs(text[prompt:prompt + 1]) for prompt in range(2)]
        after = {key: second(both[key], *words[key[1]]) for key in every}
        if number:
            write(f"c{number}o", first, ["girdi", "kod"], [(states[key], codes[key]) for key in PICKS], (states[TEST], codes[TEST]))
            write(f"c{number}m", second, ["girdi", "metin_k", "metin_v"], [(both[key], *words[key[1]]) for key in PICKS], (both[TEST], *words[TEST[1]]))
            np.savez(os.path.join(OUT, f"c{number}m_sabit.npz"), metin_k=torch.cat([word[0] for word in words]).numpy(), metin_v=torch.cat([word[1] for word in words]).numpy())
        else:
            np.savez(os.path.join(OUT, "cozucu_sabit.npz"), kutu=start, sorgu=torch.cat([after[0, prompt] for prompt in range(2)]).numpy(), egim=slope.numpy(), **glue, **{"son_" + key: value for key, value in finals.items()})
        # Görüntü dikkatinden sonraki ileri beslemenin girdisi ölçek için gerekir: özgün katmandan okunur
        seen, hook = [], layer.vision_cross_attn_layer_norm.register_forward_hook(lambda _, __, output: seen.append(output))
        for key in every:
            layer(states[key], places[key][:, 1:], text[key[1]:key[1] + 1], vision[key[0]][key[1]:key[1] + 1], position, None, slopes[key].transpose(2, 3))
        hook.remove()
        view = lambda key: vision[key[0]][key[1]:key[1] + 1]
        third = blocks.VisionPart(layer, decoder, position, {"soru": peak([after[key][:, :121] + after[key][:, 121:] for key in every]), "anahtar": peak([view(key) + position for key in every]),
                                                             "goruntu": peak([view(key) for key in every]), "ara": peak(seen)}).eval()
        # Kayan noktalı modelde sütun toplamı hep 1'dir; kartta kesilince 'low'a kadar iner. Kalibrasyon bunu görmezse 1/toplam'ın aralığı
        # 1'de kalır ve düzeltme işlemez. Bu yüzden iki örnekte birler girdisi küçültülür.
        low = min(1.0, 258 / (GRID[0] * GRID[1]))
        factors = dict(zip(PICKS, (1.0, low, 1.0, (1 + low) / 2)))
        ask = lambda key, factor=1.0: (after[key], view(key).contiguous(), slopes[key], torch.full((1, 8, 32, min(576, GRID[0] * GRID[1] // 2)), factor))
        write(f"c{number}g", third, ["girdi", "goruntu", "egim", "bir"], [ask(key, factors[key]) for key in PICKS], ask(TEST))
        for key in every:
            result = third(*ask(key))
            states[key], boxes[key] = result[:, :, :256].contiguous(), blocks.glue_box(boxes[key], result[0, 1:, 256:].numpy())
            codes[key], slopes[key] = torch.from_numpy(blocks.glue_code(boxes[key])), torch.from_numpy(blocks.glue_slope(boxes[key], glue))
    worst = [0.0, 0.0]
    for frame, (scores, found) in enumerate(reference):
        got = blocks.final_scores(np.concatenate([states[frame, prompt].numpy() for prompt in range(2)]), finals)
        corner = np.stack([np.concatenate([boxes[frame, prompt][:, :2] - boxes[frame, prompt][:, 2:] / 2, boxes[frame, prompt][:, :2] + boxes[frame, prompt][:, 2:] / 2], 1) for prompt in range(2)])
        worst = [max(worst[0], float(np.abs(got - scores.numpy()).max())), max(worst[1], float(np.abs(corner - found.numpy()).max()))]
    print(f"uçtan uca, özgün çözücüyle en büyük fark: skor {worst[0]:.1e}, kutu {worst[1]:.1e}")


if __name__ == "__main__":
    main()
