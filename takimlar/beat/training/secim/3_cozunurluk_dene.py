# dosya: 3_cozunurluk_dene.py — v1: giriş boyunun orijinal SAM3 ile uyuma ve hıza etkisi (eğitim yok)
import os
import sys
import time

import cv2
import torch

import olc
from sam3_hafif import LightSam3, preprocess

GRIDS = [(72, 72), (48, 72), (48, 48), (24, 48), (36, 48), (24, 24)]   # (dikey, yatay) parça sayısı; x14 piksel


def make_predict(model):
    @torch.no_grad()
    def predict(image):
        pixels = torch.from_numpy(preprocess(image, model.grid_h, model.grid_w)).to("cuda", torch.bfloat16)
        scores, boxes = model(pixels)[:2]
        return olc.to_rows(scores.float().cpu().numpy(), boxes.float().cpu().numpy())
    return predict


def report(title, result, seconds, count):
    person, vehicle = result
    print(f"{title:34s} insan AP50 {person[0]*100:5.1f} (K {person[1]*100:3.0f} A {person[2]*100:3.0f})  "
          f"araç AP50 {vehicle[0]*100:5.1f} (K {vehicle[1]*100:3.0f} A {vehicle[2]*100:3.0f})  {seconds/count*1000:4.0f} ms", flush=True)


if __name__ == "__main__":
    names = olc.split_lists()["secim"]
    images = {n: cv2.imread(os.path.join(olc.DATA_DIR, "kareler", n + ".jpg")) for n in names}
    model = LightSam3()
    print(f"parametre: {sum(p.numel() for p in model.parameters())/1e6:.1f} M, {len(names)} görüntü", flush=True)
    for grid_h, grid_w in GRIDS:
        model.set_grid(grid_h, grid_w)
        started = time.time()
        result = olc.evaluate(make_predict(model), names, images)
        report(f"{grid_w*14}x{grid_h*14} ({grid_h*grid_w} parça)", result, time.time() - started, len(names))
    print("adet:", result[0][3], result[1][3])
