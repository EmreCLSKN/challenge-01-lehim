# dosya: 15_detr_parcalari.py — v4 (öz dikkatin softmax'ı 16 bit): çözücünün DETR kodlayıcısını (5 katman) C7x parçalarına, geri kalanını ARM için ONNX'e ayırır
#
# Çözücü kartın işlemcisinde 12,8 sn sürüyordu ve bunun ~11 sn'si bu 5 katmandı. Ağırlıklar ve hesap değişmez.
# Çalıştırma: python 15_detr_parcalari.py        sonra WSL'de: bash tidl_kart.sh parca_detr 10 d0 d1 d2 d3 d4 d0i d1i d2i d3i d4i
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
from kart_bloklari import DetrCrossPart, DetrPart, DetrSelfPart
from sam3_hafif import DROP_DETR_ENCODER, DROP_VISION, LightSam3, box_cxcywh_to_xyxy, inverse_sigmoid, preprocess

# ==== AYARLAR (buradan değiştir) ====
GRID = (48, 48)
OUT = r"D:\sam3-gemstone-veri\parca_detr"
SAMPLES = r"D:\sam3-gemstone-veri\sinama_v"
PICKS = ((0, 0, 0), (0, 1, 3), (1, 0, 2), (1, 1, 1))            # kalibrasyon: (kare, istem, dilim)
TEST = (2, 1, 2)                                                # sınama: kalibrasyonda olmayan kare
DECODER_LAYERS = 4                                              # 6 katmanın ilk 4'ü: insan 88,0 -> 86,4, araç 78,7 -> 78,7 (17_cozucu_katman.py)

old = importlib.import_module("8_tidl_parcalari")


class DecoderTail(torch.nn.Module):
    """DETR kodlayıcısından sonrası: sorgu çözücü, kutu ve skor. ARM işlemcisinde çalışır. Her katman kendi kutusunu ürettiği için
    son katmanlar eğitimsiz atılabilir."""

    def __init__(self, light):
        super().__init__()
        self.light = light
        self.register_buffer("position", light.position_map.float().flatten(2).transpose(1, 2).expand(2, -1, -1).clone())

    def forward(self, encoded):
        light = self.light
        decoded = light.detr_decoder(vision_features=encoded, text_features=light.text_features, vision_pos_encoding=self.position, text_mask=None,
                                     spatial_shapes=torch.tensor([GRID], dtype=torch.long))
        last = decoded.intermediate_hidden_states[-1:]
        boxes = box_cxcywh_to_xyxy((inverse_sigmoid(decoded.reference_boxes[-1:]) + light.detr_decoder.box_head(last)).sigmoid())[0]
        logits = light.dot_product_scoring(decoder_hidden_states=last, text_features=light.text_features, text_mask=None)
        return logits.squeeze(-1)[0].sigmoid() * decoded.presence_logits[-1].sigmoid(), boxes


def fine_softmax(graph):
    """Öz dikkatin softmax'ı ve dilimleri 16 bit olmalı: olasılıklar 2304 parçaya dağıldığı için 1/255 adımlı 8 bit çoğunu sıfırlıyor.
    Kartta d1 8,4 -> 20,2 dB; 150 görüntüde araç AP50 66 -> 77 (20_softmax_secimi.py). Dilim başına ~25 ms yavaşlatıyor."""
    softmax = next(node.output[0] for node in graph.node if node.op_type == "Softmax")
    return [softmax] + [node.output[0] for node in graph.node if node.op_type == "Slice" and softmax in node.input]


def wide_names(graph, inputs):
    """16 bit tutulacaklar: ana akışın toplamları ve norm çıkışları."""
    stream, names = set(inputs), []
    for node in graph.node:
        if node.op_type == "Add" and any(name in stream for name in node.input):
            stream.add(node.output[0])
            names.append(node.output[0])
        elif node.op_type == "Div":
            names.append(node.output[0])
    return names


@torch.no_grad()
def main():
    only_tail = "--yalniz-son" in sys.argv           # parçalar derliyken yalnız ARM'daki çözücü sonunu yeniden üretir
    os.makedirs(OUT, exist_ok=True)
    light = LightSam3(*GRID, DROP_VISION, DROP_DETR_ENCODER, dtype=torch.float32, device="cpu").eval()
    encoder = importlib.import_module("kodlayici").Encoder(light).eval()
    names = olc.split_lists()["secim"]
    chosen = names[5::len(names) // 2][:2]
    chosen.append(next(name for name in names[7:] if name not in chosen))
    position, text = light.position_map.float().flatten(2).transpose(1, 2), light.text_features
    tokens, query = position.shape[1], DetrPart.query
    features = [encoder(torch.from_numpy(preprocess(cv2.imread(os.path.join(olc.DATA_DIR, "kareler", name + ".jpg")), *GRID))) for name in chosen]
    states = [[f.flatten(2).transpose(1, 2).contiguous() for _ in range(2)] for f in features]          # [kare][istem]
    steps = []

    def write(name, part, inputs, sample, targets):
        """Parçayı ONNX'e yazar; 16 bit listesini, kalibrasyon ve sınama girdilerini kaydeder, SAM3 ile uyumunu denetler."""
        if only_tail:
            return
        samples = [sample(*pick) for pick in PICKS]
        want = [targets[frame][prompt].narrow(1, place * query, query) for frame, prompt, place in PICKS]
        signal = sum(float(((t - s[0]) ** 2).sum()) for s, t in zip(samples, want))
        noise = sum(float(((part(*s) - t) ** 2).sum()) for s, t in zip(samples, want))
        path = os.path.join(OUT, name + ".onnx")
        old.save(part, samples[0], path + ".ham", inputs)
        buffers = add_buffer(path + ".ham", path)
        os.remove(path + ".ham")
        graph = onnx.load(path).graph
        axes = [attribute.i for node in graph.node if node.op_type == "Softmax" for attribute in node.attribute if attribute.name == "axis"]
        if axes != [2]:
            raise SystemExit(f"{name}: parçada tek ve dikey softmax olmalı, {axes} var; kart donar.")
        with open(os.path.join(OUT, name + ".onalti"), "w", encoding="utf-8") as file:
            file.write(",".join(dict.fromkeys(buffers + wide_names(graph, buffers) + ([] if name.endswith("i") else fine_softmax(graph)))))
        np.savez(os.path.join(OUT, name + ".npz"), **{key: np.stack([s[i].numpy() for s in samples]) for i, key in enumerate(inputs)})
        frame, prompt, place = TEST
        np.savez(os.path.join(SAMPLES, name + ".npz"), beklenen=targets[frame][prompt].narrow(1, place * query, query).numpy(),
                 **{key: value.numpy() for key, value in zip(inputs, sample(*TEST))})
        print(f"{name:4s} SAM3 katmanıyla uyum {10 * np.log10(signal / max(noise, 1e-12)):.0f} dB, ONNX farkı {old.check(path, part, samples[0], inputs):.1e}", flush=True)

    for number, layer in enumerate(light.detr_encoder.layers):
        # Normların ölçeksiz çıkışlarının kanal başına tepe değerleri (kalibrasyon kareleri, iki istem)
        seen, hooks = {"konumlu": [], "n1": [], "n2": [], "n3": []}, []
        for key, module in (("n1", layer.layer_norm1), ("n2", layer.layer_norm2), ("n3", layer.layer_norm3)):
            def watch(module, _, output, key=key):
                seen[key].append(((output - module.bias) / module.weight).abs().amax((0, 1)))
                if key == "n1":
                    seen["konumlu"].append((output + position).abs().amax((0, 1)))
            hooks.append(module.register_forward_hook(watch))
        following = [[layer(states[frame][prompt], text[prompt:prompt + 1], position) for prompt in range(2)] for frame in range(3)]
        for hook in hooks:
            hook.remove()
        peaks = {key: torch.stack(values).amax(0) for key, values in seen.items()}
        first, second = DetrSelfPart(layer, position, peaks).eval(), DetrCrossPart(layer, position, peaks).eval()
        words = [second.text_inputs(text[prompt:prompt + 1]) for prompt in range(2)]

        def cut(x, place):
            return x.narrow(1, place * query, query).contiguous()

        def question(frame, prompt, place):
            return cut(states[frame][prompt], place), states[frame][prompt], first.position_input(place * query)
        middle = [[torch.cat([first(*question(frame, prompt, place)) for place in range(tokens // query)], 1) for prompt in range(2)] for frame in range(3)]
        write(f"d{number}", first, ["sorgu", "girdi", "konum"], question, middle)
        write(f"d{number}i", second, ["girdi", "metin_k", "metin_v"], lambda frame, prompt, place: (cut(middle[frame][prompt], place), *words[prompt]), following)
        np.savez(os.path.join(OUT, f"d{number}_sabit.npz"), konum=first.place.numpy())
        np.savez(os.path.join(OUT, f"d{number}i_sabit.npz"), metin_k=torch.cat([w[0] for w in words]).numpy(), metin_v=torch.cat([w[1] for w in words]).numpy())
        # İlk katmanın öz dikkati metinden önce gelir: iki istem için sonuç aynıdır, bir kez hesaplanır
        steps += [{"ad": f"d{number}", "tur": "detr_oz", "ortak": number == 0}, {"ad": f"d{number}i", "tur": "detr_capraz"}]
        states = following
    with open(os.path.join(OUT, "zincir_detr.json"), "w", encoding="utf-8") as file:
        json.dump({"dilim": query, "adimlar": steps}, file, indent=1)
    light.detr_decoder.layers = torch.nn.ModuleList(list(light.detr_decoder.layers)[:DECODER_LAYERS])
    tail, encoded = DecoderTail(light).eval(), torch.cat(states[0])
    path = os.path.join(OUT, "cozucu_son.onnx")
    torch.onnx.export(tail, encoded, path, opset_version=17, input_names=["girdi"], output_names=["skor", "kutu"], dynamo=False, do_constant_folding=True)
    export = importlib.import_module("5_aktar")
    export.clean(path, False)
    reference = export.Decoder(light).eval()(features[0])       # aynı katman sayısıyla, bütün çözücü
    got = tail(encoded)
    print(f"çözücü sonu: ONNX farkı {export.compare(path, tail, encoded):.1e}, bütün çözücüyle fark {max(float((g - r).abs().max()) for g, r in zip(got, reference)):.1e}")
    quantize_dynamic(path, os.path.join(OUT, "cozucu_son_int8.onnx"), weight_type=QuantType.QInt8, per_channel=True, op_types_to_quantize=["MatMul", "Gemm"],
                     extra_options={"MatMulConstBOnly": True})


if __name__ == "__main__":
    main()
