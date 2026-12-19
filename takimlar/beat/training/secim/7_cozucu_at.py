# dosya: 7_cozucu_at.py — v1: DETR kodlayıcı/çözücü katmanlarından hangileri eğitimsiz çıkarılabilir?
import importlib
import json
import os
import time

import cv2
import torch
import torch.nn as nn

import olc
from sam3_hafif import LightSam3

trial = importlib.import_module("3_cozunurluk_dene")

if __name__ == "__main__":
    dropped = json.load(open(os.path.join(olc.DATA_DIR, "katman_48x48.json")))[9]["atilan"]
    light = LightSam3(48, 48, dropped)
    lists = olc.split_lists()
    images = {n: cv2.imread(os.path.join(olc.DATA_DIR, "kareler", n + ".jpg")) for n in lists["secim"] + lists["test"]}
    encoder_layers, decoder_layers = list(light.detr_encoder.layers), list(light.detr_decoder.layers)
    predict = trial.make_predict(light)

    def measure(title, names, drop_encoder, drop_decoder):
        light.detr_encoder.layers = nn.ModuleList(l for i, l in enumerate(encoder_layers) if i not in drop_encoder)
        light.detr_decoder.layers = nn.ModuleList(l for i, l in enumerate(decoder_layers) if i not in drop_decoder)
        started = time.time()
        result = olc.evaluate(predict, names, images)
        trial.report(title, result, time.time() - started, len(names))
        return (result[0][0] + result[1][0]) / 2

    secim = lists["secim"]
    measure("SECIM tam 6+6", secim, [], [])
    single = {("e", i): measure(f"  kodlayıcı -{i}", secim, [i], []) for i in range(6)}
    single.update({("d", i): measure(f"  çözücü -{i}", secim, [], [i]) for i in range(6)})
    order_e = sorted(range(6), key=lambda i: -single[("e", i)])
    order_d = sorted(range(6), key=lambda i: -single[("d", i)])
    for count in (1, 2, 3, 4):
        measure(f"SECIM kodlayıcı -{order_e[:count]}", secim, order_e[:count], [])
    for count in (2, 3):
        measure(f"SECIM çözücü -{order_d[:count]}", secim, [], order_d[:count])
    test = lists["test"]
    measure("TEST tam 6+6", test, [], [])
    for count in (1, 2, 3):
        measure(f"TEST kodlayıcı -{order_e[:count]}", test, order_e[:count], [])
