# dosya: 21_canli_izgara.py — v1: canlı kullanım için küçük girişlerin orijinal SAM3 ile uyumu (eğitim yok, GPU)
#
# Kamerada nesneler drone görüntüsündekinden büyüktür. Bu yüzden uyum ayrıca yalnız BÜYÜK nesnelerde de ölçülür: küçük nesneler
# ne ödüllendirilir ne cezalandırılır. Kutu payı "secim" listesinde bulunur, sonuç "test" listesinde bildirilir.
# Çalıştırma: python 21_canli_izgara.py
import json
import os

import cv2
import numpy as np
import torch
import torch.nn as nn

import olc
from sam3_hafif import DROP_DETR_ENCODER, DROP_VISION, LightSam3, preprocess

GRIDS = [(48, 48), (24, 48), (48, 24), (24, 24)]      # (dikey, yatay); pencere 24x24 olduğu için 24'ün katları
BIG = (0.0, 0.10, 0.20)                               # nesnenin kısa kenarı değil, YÜKSEKLİĞİ görüntünün en az bu kadarı
DECODER_LAYERS = 4


def keep_big(rows, limit):
    return rows[(rows[:, 5] - rows[:, 3]) >= limit] if len(rows) else rows


def mark_small(reference, limit):
    """Küçük referanslar 'kararsız' sayılır (skor 0,4): bulunması da bulunmaması da puanı değiştirmez."""
    reference = reference.copy()
    reference[(reference[:, 5] - reference[:, 3]) < limit, 1] = 0.4
    return reference


@torch.no_grad()
def main():
    model = LightSam3(48, 48, DROP_VISION, DROP_DETR_ENCODER, dtype=torch.bfloat16).eval()
    model.detr_decoder.layers = nn.ModuleList(list(model.detr_decoder.layers)[:DECODER_LAYERS])
    lists = olc.split_lists()
    images = {name: cv2.imread(os.path.join(olc.DATA_DIR, "kareler", name + ".jpg")) for names in lists.values() for name in names}
    reference = {name: olc.load_reference(name) for name in images}
    margins = {}
    for grid in GRIDS:
        model.set_grid(*grid)

        def predict(name, margin):
            scores, boxes = model(torch.from_numpy(preprocess(images[name], *grid)).to("cuda", torch.bfloat16))[:2]
            return olc.to_rows(scores.float().cpu().numpy(), np.clip(boxes.float().cpu().numpy() - margin, 0, 1))

        gaps = []
        for name in lists["secim"]:
            rows, truth = predict(name, 0), reference[name]
            if len(rows) and len(truth):
                overlap = olc.iou_matrix(rows[:, 2:], truth[:, 2:]) * (rows[:, None, 0] == truth[None, :, 0])
                for row, column in enumerate(overlap.argmax(1)):
                    if rows[row, 1] > 0.5 and overlap[row, column] > 0.3:
                        gaps.append(rows[row, 2:] - truth[column, 2:])
        margin = np.median(gaps, 0).astype(np.float32)
        margins["%dx%d" % (grid[1] * 14, grid[0] * 14)] = [round(float(value), 5) for value in margin]
        found = {name: predict(name, margin) for name in lists["test"]}
        line = []
        for limit in BIG:
            pairs = [(keep_big(found[name], limit * 0.8), mark_small(reference[name], limit)) for name in lists["test"]]
            person, vehicle = olc.average_precision(pairs, 0), olc.average_precision(pairs, 1)
            line.append(f"yükseklik>%{limit * 100:.0f}: insan {person[0] * 100:.1f} ({person[3]}) araç {vehicle[0] * 100:.1f} ({vehicle[3]})")
        print(f"{grid[1] * 14}x{grid[0] * 14}  pay {margins['%dx%d' % (grid[1] * 14, grid[0] * 14)]}\n    " + " | ".join(line), flush=True)
    json.dump(margins, open(os.path.join(olc.DATA_DIR, "canli_paylar.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
