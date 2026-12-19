# dosya: 29_sorgu_at.py — v1: çözücünün 200 öğrenilmiş sorgusundan kaçı yeter? (eğitim yok; ARM'daki çözücü süresini düşürmek için, GPU)
#
# Her sorgu "secim" listesinde kaç gerçek nesneyi bulduğuna göre sıralanır; en işe yarayanlar tutulur. Sonuç "test" listesinde bildirilir.
# Çalıştırma: python 29_sorgu_at.py 24 24
import json
import os
import sys

import cv2
import numpy as np
import torch
import torch.nn as nn

import olc
from sam3_hafif import DROP_DETR_ENCODER, DROP_VISION, LightSam3, preprocess

study = __import__("21_canli_izgara")
GRID, LIMIT = (int(sys.argv[1]), int(sys.argv[2])), 0.10


@torch.no_grad()
def main():
    model = LightSam3(*GRID, DROP_VISION, DROP_DETR_ENCODER, dtype=torch.bfloat16).eval()
    decoder = model.detr_decoder
    layers, queries, references = list(decoder.layers), decoder.query_embed.weight.data.clone(), decoder.reference_points.weight.data.clone()
    margin = np.array(json.load(open(os.path.join(olc.DATA_DIR, "canli_paylar.json")))["%dx%d" % (GRID[1] * 14, GRID[0] * 14)], np.float32)
    lists = olc.split_lists()
    pixels = {name: torch.from_numpy(preprocess(cv2.imread(os.path.join(olc.DATA_DIR, "kareler", name + ".jpg")), *GRID)).to("cuda", torch.bfloat16) for part in lists.values() for name in part}
    reference = {name: olc.load_reference(name) for name in pixels}

    def run(name):
        scores, boxes = model(pixels[name])[:2]
        return scores.float().cpu().numpy(), np.clip(boxes.float().cpu().numpy() - margin, 0, 1)

    def keep(chosen, depth):
        index = torch.as_tensor(sorted(chosen), device=queries.device)
        decoder.query_embed.weight.data, decoder.reference_points.weight.data = queries[index], references[index]
        decoder.layers = nn.ModuleList(layers[:depth])

    def show(title):
        pairs = {limit: [] for limit in (0.0, LIMIT)}
        for name in lists["test"]:
            rows = olc.to_rows(*run(name))
            for limit in pairs:
                pairs[limit].append((study.keep_big(rows, limit * 0.8), study.mark_small(reference[name], limit)))
        text = []
        for limit, items in pairs.items():
            person, vehicle = olc.average_precision(items, 0), olc.average_precision(items, 1)
            text.append(f"{'hepsi' if not limit else 'büyükler'}: insan {person[0] * 100:5.1f} araç {vehicle[0] * 100:5.1f}")
        print(f"{title:28s} " + "   ".join(text), flush=True)

    depth = 4
    keep(range(200), depth)
    show("200 sorgu, 4 katman")
    worth = np.zeros((2, 200))
    for name in lists["secim"]:
        scores, boxes = run(name)
        for label in (0, 1):
            truth = reference[name][(reference[name][:, 0] == label) & (reference[name][:, 1] >= 0.5)] if len(reference[name]) else np.zeros((0, 6))
            if len(truth):
                overlaps = olc.iou_matrix(boxes[label], truth[:, 2:])
                value = scores[label][:, None] * (overlaps >= 0.5)
                for column in range(len(truth)):              # nesneyi en iyi bulan sorgu tam puan, yedekleri azalan puan alır
                    for rank, query in enumerate(np.argsort(-value[:, column])[:3]):
                        if value[query, column] > 0.1:
                            worth[label, query] += value[query, column] / (1 + 2 * rank)
    worth = worth / worth.sum(1, keepdims=True)
    order = np.argsort(-worth.sum(0))
    print("puanın %90'ı ilk", int((np.cumsum(np.sort(worth.sum(0))[::-1]) < 1.8).sum()) + 1, "sorguda")
    picks = {}
    for count in (120, 80, 60, 40, 30):
        picks[count] = sorted(int(query) for query in order[:count])
        keep(picks[count], depth)
        show(f"{count} sorgu, {depth} katman")
    for count, depth in ((60, 3), (40, 3)):
        keep(picks[count], depth)
        show(f"{count} sorgu, {depth} katman")
    json.dump(picks, open(os.path.join(olc.DATA_DIR, "canli", "sorgular_%dx%d.json" % GRID), "w"))


if __name__ == "__main__":
    main()
