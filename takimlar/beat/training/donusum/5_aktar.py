# dosya: 5_aktar.py — v1: küçültülmüş SAM3'ü kart için iki ONNX dosyasına ayırır ve INT8'e indirir
#
#   kodlayici: görüntü [1,3,H,W]  -> öznitelik [1,256,gh,gw]     (işin ~%95'i; hızlandırıcıya gidecek parça)
#   cozucu:    öznitelik          -> skor [2,200], kutu [2,200,4] (kartın ARM işlemcisinde)
# Metin gömülümleri (person, vehicle) ve konum kodları sabit olarak dosyaların içindedir; kartta metin kodlayıcısı yok.
#
# Çalıştırma:  python 5_aktar.py --izgara 48x48 --ad sam3_hafif_672
import argparse
import os

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic

from kodlayici import Encoder
from sam3_hafif import DROP_DETR_ENCODER, DROP_VISION, PATCH, LightSam3

OUT_ROOT = r"D:\sam3-gemstone-veri\paket"


class Decoder(torch.nn.Module):
    def __init__(self, light):
        super().__init__()
        self.light = light
        self.register_buffer("position", light.position_map.float().cpu())     # yarım hücre düzeltmeli konum haritası

    def forward(self, features):
        light, count = self.light, self.light.text_features.shape[0]
        from sam3_hafif import box_cxcywh_to_xyxy, inverse_sigmoid
        encoded = light.detr_encoder(vision_features=[features.expand(count, -1, -1, -1)], text_features=light.text_features,
                                     vision_pos_embeds=[self.position.expand(count, -1, -1, -1)], text_mask=None)
        decoded = light.detr_decoder(vision_features=encoded.last_hidden_state, text_features=encoded.text_features,
                                     vision_pos_encoding=encoded.pos_embeds_flattened, text_mask=None,
                                     spatial_shapes=encoded.spatial_shapes)
        last = decoded.intermediate_hidden_states[-1:]
        boxes = box_cxcywh_to_xyxy((inverse_sigmoid(decoded.reference_boxes[-1:]) + light.detr_decoder.box_head(last)).sigmoid())[0]
        logits = light.dot_product_scoring(decoder_hidden_states=last, text_features=encoded.text_features, text_mask=None)
        return logits.squeeze(-1)[0].sigmoid() * decoded.presence_logits[-1].sigmoid(), boxes


def clean(path, external):
    """Constant/Identity düğümlerini sabite çevirir, şekilleri yazar (TIDL ayrıştırıcısı bunları ister)."""
    graph_model = onnx.load(path)
    graph, kept, alias = graph_model.graph, [], {}
    for node in graph.node:
        if node.op_type == "Constant":
            tensor = node.attribute[0].t
            tensor.name = node.output[0]
            graph.initializer.append(tensor)
        elif node.op_type == "Identity":
            alias[node.output[0]] = node.input[0]
        else:
            kept.append(node)
    for node in kept:
        for position, name in enumerate(node.input):
            while name in alias:
                name = alias[name]
            node.input[position] = name
    del graph.node[:]
    graph.node.extend(kept)
    graph_model = onnx.shape_inference.infer_shapes(graph_model)
    onnx.save(graph_model, path, save_as_external_data=external, location=os.path.basename(path) + ".veri" if external else None)


def compare(path, torch_model, sample):
    got = ort.InferenceSession(path, providers=["CPUExecutionProvider"]).run(None, {"girdi": sample.numpy()})
    with torch.no_grad():
        expected = torch_model(sample)
    expected = expected if isinstance(expected, tuple) else (expected,)
    return max(float(np.abs(g - e.numpy()).max()) for g, e in zip(got, expected))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--izgara", default="48x48")
    parser.add_argument("--ad", required=True)
    args = parser.parse_args()
    grid_h, grid_w = (int(v) for v in args.izgara.split("x"))
    out = os.path.join(OUT_ROOT, args.ad)
    os.makedirs(out, exist_ok=True)
    light = LightSam3(grid_h, grid_w, DROP_VISION, DROP_DETR_ENCODER, dtype=torch.float32, device="cpu").eval()
    encoder, decoder = Encoder(light).eval(), Decoder(light).eval()
    sample = torch.rand(1, 3, grid_h * PATCH, grid_w * PATCH) * 2 - 1
    with torch.no_grad():
        features = encoder(sample)
    for name, module, example, outputs in (("kodlayici", encoder, sample, ["ozellik"]), ("cozucu", decoder, features, ["skor", "kutu"])):
        path = os.path.join(out, name + ".onnx")
        # 2 GB'ı aşan ONNX tek dosyaya yazılamaz; ağırlıklar yanındaki .veri dosyasına çıkar
        external = name == "kodlayici"
        torch.onnx.export(module, example, path, opset_version=17, input_names=["girdi"], output_names=outputs,
                          dynamo=False, do_constant_folding=True)
        clean(path, external)
        print(f"{name}: ONNX-PyTorch farkı {compare(path, module, example):.1e}", flush=True)
        small = os.path.join(out, name + "_int8.onnx")
        quantize_dynamic(path, small, weight_type=QuantType.QInt8, per_channel=True, op_types_to_quantize=["MatMul", "Gemm"],
                         extra_options={"MatMulConstBOnly": True})
        print(f"{name}: INT8 {os.path.getsize(small) / 1e6:.0f} MB", flush=True)


if __name__ == "__main__":
    main()
