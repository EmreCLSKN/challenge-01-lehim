# dosya: 42_kucuk_izgara.py — v1: 336'dan küçük girişler (280, 308) canlıda daha iyi olur mu? (eğitim yok, GPU)
#
# Pencere 24x24 olduğu için HF kodu küçük ızgarayı sıfırla 24'e doldurur: süre kazanılmaz. Burada pencere ızgaranın kendisi kadar küçültülür,
# konum kodlaması (RoPE) aynı hücre aralığıyla kalır. Sonra canlı düzen, o boyun beklenen süresiyle oynatılır.
# SONUÇ (2026-12-19): DEĞMEZ. Yakın insan tek resimde 92,2 (336), 85,9 (308), 75,7 (280); canlı benzetimde 53,7 / 53,1 / 45,5. 336 en iyi nokta.
# Çalıştırma: python 42_kucuk_izgara.py
import json
import os
import sys

import cv2
import numpy as np
import torch
import torch.nn as nn

import olc
from sam3_hafif import DROP_DETR_ENCODER, DROP_VISION, LightSam3, preprocess

sys.path.insert(0, r"D:\sam3-gemstone-veri\canli")
make, study, live = __import__("25_canli_klipler"), __import__("21_canli_izgara"), __import__("27_canli_benzetim")
TIMES = {24: (1.45, 1.75), 22: (1.2, 1.48), 20: (1.05, 1.28)}      # ızgara: (SAM3 kaç sn'de bir, sonucun yaşı). 24 ölçüldü, ötekiler tahmin


def shrink_window(model, side):
    """Pencereli katmanların penceresini side x side yapar (24'ün sol üst köşesi: hücre aralığı değişmez)."""
    for layer in model.vision_encoder.backbone.layers:
        if layer.window_size:
            for name in ("rope_embeddings_cos", "rope_embeddings_sin"):
                table = getattr(layer.rotary_emb, name)
                setattr(layer.rotary_emb, name, table.reshape(24, 24, -1)[:side, :side].reshape(side * side, -1).clone())
            layer.window_size = side


@torch.no_grad()
def main():
    lists = olc.split_lists()
    load = lambda name: cv2.imread(os.path.join(olc.DATA_DIR, "kareler", name + ".jpg"))
    images = {kind: {name: load(name) for name in lists[kind]} for kind in ("secim", "test")}
    reference = {name: olc.load_reference(name) for kind in images.values() for name in kind}
    queries = torch.tensor(json.load(open(os.path.join(olc.DATA_DIR, "canli", "sorgular_24x24.json")))["120"], device="cuda")
    clips, results = {name: live.frames_of(name) for name in json.load(open(os.path.join(live.CLIPS, "tespitler.json")))}, {}
    for side in (24, 22, 20):
        model = LightSam3(side, side, DROP_VISION, DROP_DETR_ENCODER).eval()
        decoder = model.detr_decoder
        decoder.layers = nn.ModuleList(list(decoder.layers)[:4])
        decoder.query_embed.weight.data, decoder.reference_points.weight.data = decoder.query_embed.weight.data[queries], decoder.reference_points.weight.data[queries]
        if side != 24:
            shrink_window(model, side)

        def rows_of(image):
            scores, boxes = model(torch.from_numpy(preprocess(image, side, side)).to("cuda", torch.bfloat16))[:2]
            return olc.to_rows(scores.float().cpu().numpy(), boxes.float().cpu().numpy(), 0.3)

        errors = []                                             # kutu payı: eşleşen kutuların ortanca kayması, yalnız "secim" listesinde
        for name, image in images["secim"].items():
            rows, truth = rows_of(image), reference[name]
            truth = truth[truth[:, 1] >= 0.5]
            for row in rows[rows[:, 1] >= 0.5]:
                same = truth[truth[:, 0] == row[0]]
                if len(same):
                    overlaps = olc.iou_matrix(row[None, 2:], same[:, 2:])[0]
                    if overlaps.max() > 0.3:
                        errors.append(row[2:] - same[overlaps.argmax(), 2:])
        margin = np.median(errors, 0).astype(np.float32)
        text = []
        for limit in (0.0, 0.10):
            pairs = []
            for name, image in images["test"].items():
                rows = rows_of(image)
                rows[:, 2:] = np.clip(rows[:, 2:] - margin, 0, 1)
                pairs.append((study.keep_big(rows, limit * 0.8), study.mark_small(reference[name], limit)))
            text.append(f"{'yakın' if limit else 'hepsi'}: insan {100 * olc.average_precision(pairs, 0)[0]:.1f} araç {100 * olc.average_precision(pairs, 1)[0]:.1f}")
        print(f"{side * 14}x{side * 14} tek resim  " + "   ".join(text), " pay", np.round(margin, 5).tolist(), flush=True)
        results[side] = {name: {str(key): value for key, value in make.detect(model, frames, (side, side), margin).items()} for name, frames in clips.items()}
        del model
        torch.cuda.empty_cache()
    json.dump(results, open(os.path.join(live.CLIPS, "kucuk.json"), "w"))
    import gercek_olc as base
    for side, found in results.items():
        base.PERIOD, base.DELAY, base.size = *TIMES[side], "deneme"
        for name in clips:
            base.data[name]["deneme"] = found[name]
        base.measure(f"{side * 14} canlı ({TIMES[side][0]} sn'de bir)")


if __name__ == "__main__":
    main()
