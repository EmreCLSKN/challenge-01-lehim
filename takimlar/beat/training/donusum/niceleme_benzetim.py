# dosya: niceleme_benzetim.py — v1: hızlandırıcının 8/16 bit hesabını GPU'da taklit eder, orijinal SAM3 ile uyumu ölçer
#
# TI'ın simülatörü tek katmanı dakikalarca hesaplıyor; burada aynı yuvarlamalar (ağırlık: kanal başına 8 bit, ara değer:
# tensör başına 8 ya da 16 bit) GPU'da uygulanır ve 150 görüntülük sonuç saniyeler içinde görülür. Kesin doğrulama yine TIDL'dedir.
import argparse
import importlib
import json
import os
import time

import cv2
import torch
import torch.nn as nn

import olc
from kodlayici import Encoder
from sam3_hafif import LightSam3, preprocess

WIDTH, HEADS, HEAD_DIM = 1024, 16, 64
POINTS = ["akis", "norm", "olcekli", "qk", "v", "konum", "dikkat", "softmax", "dikkat_cikti", "o", "ara", "gelu", "alt"]


def fake_quant(x, peak, bits):
    if bits >= 32:
        return x
    step = peak / (2 ** (bits - 1) - 1)
    return torch.clamp(torch.round(x / step), -(2 ** (bits - 1) - 1), 2 ** (bits - 1) - 1) * step


def quant_weight(weight, bits):
    peak = weight.abs().amax(1, keepdim=True).clamp(min=1e-9)
    return fake_quant(weight, peak, bits)


class SimBlock(nn.Module):
    """kodlayici.Block ile aynı hesap; her ara noktada yuvarlama yapılabilir."""

    def __init__(self, block, index):
        super().__init__()
        self.b, self.index = block, index
        self.peaks, self.mode, self.bits, self.weight_bits = {}, "olc", {}, 32
        self.channel_peaks = {}
        self.alpha = 0.5
        self.ready = None

    def point(self, name, x):
        if self.mode == "olc":
            self.peaks[name] = max(self.peaks.get(name, 0.0), float(x.abs().max()))
            return x
        return fake_quant(x, self.peaks[name], self.bits.get(name.split(".")[0], 8))

    def scale_for(self, key, weights):
        """Kanal ölçeği: büyük kanallar küçültülür, karşılığı ağırlığa çarpılır (SmoothQuant; sonuç değişmez)."""
        activation = self.channel_peaks[key].clamp(min=1e-4)
        weight = torch.cat(weights).abs().amax(0).clamp(min=1e-5)
        scale = (activation ** self.alpha) / (weight ** (1 - self.alpha))
        return scale / scale.mean()

    def prepare(self):
        b = self.b
        w = {"q": b.q.weight * b.norm1.weight * b.scale, "k": b.k.weight * b.norm1.weight, "v": b.v.weight * b.norm1.weight,
             "up": b.fc1.weight * b.norm2.weight}
        bias = {"q": (b.q.bias + b.q.weight @ b.norm1.bias) * b.scale, "k": b.k.bias + b.k.weight @ b.norm1.bias,
                "v": b.v.bias + b.v.weight @ b.norm1.bias, "up": b.fc1.bias + b.fc1.weight @ b.norm2.bias}
        s1, s2 = self.scale_for("n1", [w["q"], w["k"], w["v"]]), self.scale_for("n2", [w["up"]])
        bits = self.weight_bits
        self.ready = {"s1": 1 / s1, "s2": 1 / s2, "bias": bias,
                      **{n: quant_weight(w[n] * (s2 if n == "up" else s1), bits) for n in w},
                      "o": quant_weight(b.o.weight, bits), "down": quant_weight(b.fc2.weight, bits)}

    def norm(self, x, tag):
        centered = x - x.mean(-1, keepdim=True)
        y = centered / torch.sqrt((centered ** 2).mean(-1, keepdim=True) + 1e-6)
        if self.mode == "olc":
            peak = y.abs().flatten(0, -2).amax(0)
            self.channel_peaks[tag] = torch.maximum(self.channel_peaks.get(tag, torch.zeros_like(peak)), peak)
        return y

    def forward(self, x):
        b, linear, p = self.b, nn.functional.linear, self.point
        if self.mode == "olc" and self.ready is None:
            return self.measure(x)
        r = self.ready
        x = p("akis.0", x)
        y = p("olcekli.1", p("norm.1", self.norm(x, "n1")) * r["s1"])
        length = x.shape[0] * x.shape[1] // b.windows
        qk_in = [p("qk.q", linear(y, r["q"], r["bias"]["q"])), p("qk.k", linear(y, r["k"], r["bias"]["k"]))]
        q, k = (p("konum." + n, b.rotate(b.heads(t, length))) for n, t in zip("qk", qk_in))
        v = p("v", linear(y, r["v"], r["bias"]["v"]))
        attention = p("softmax", torch.softmax(p("dikkat", q @ k.transpose(2, 3)), -1))
        z = p("dikkat_cikti", attention @ b.heads(v, length)).transpose(1, 2).reshape(x.shape)
        x = p("akis.1", x + p("o", linear(z, r["o"], b.o.bias)))
        y = p("olcekli.2", p("norm.2", self.norm(x, "n2")) * r["s2"])
        y = p("gelu", nn.functional.gelu(p("ara", linear(y, r["up"], r["bias"]["up"]))))
        return p("akis.2", x + p("alt", linear(y, r["down"], b.fc2.bias)))

    def measure(self, x):
        b = self.b
        self.norm(x, "n1")
        length = x.shape[0] * x.shape[1] // b.windows
        y = b.norm1(x)
        q, k, v = b.rotate(b.heads(b.q(y), length)), b.rotate(b.heads(b.k(y), length)), b.heads(b.v(y), length)
        x = x + b.o((torch.softmax(q * b.scale @ k.transpose(2, 3), -1) @ v).transpose(1, 2).reshape(x.shape))
        self.norm(x, "n2")
        return x + b.fc2(nn.functional.gelu(b.fc1(b.norm2(x))))


class SimEncoder(nn.Module):
    def __init__(self, light):
        super().__init__()
        self.e = Encoder(light).eval().to("cuda")
        self.blocks = nn.ModuleList(SimBlock(b, i) for i, b in enumerate(self.e.blocks))

    @torch.no_grad()
    def calibrate(self, frames, alpha=0.5, weight_bits=8):
        for block in self.blocks:
            block.mode, block.ready, block.alpha, block.weight_bits = "olc", None, alpha, weight_bits
        for frame in frames:
            self(frame)
        for block in self.blocks:
            block.prepare()
            block.peaks = {}
        for frame in frames:
            self(frame)
        for block in self.blocks:
            block.mode = "nicele"

    def set_bits(self, bits):
        for block in self.blocks:
            block.bits = bits

    def forward(self, pixels):
        e = self.e
        x = e.norm(e.to_windows(e.patch(pixels)) + e.position)
        for block in self.blocks:
            x = block(x)
        return e.proj2(e.proj1(e.to_map(x)))


def make_predict(light, encoder, decode):
    @torch.no_grad()
    def predict(image):
        features = encoder(torch.from_numpy(preprocess(image, light.grid_h, light.grid_w)).to("cuda"))
        scores, boxes = decode(features)
        return olc.to_rows(scores.cpu().numpy(), boxes.cpu().numpy())
    return predict


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--izgara", default="48x48"), parser.add_argument("--kalan", type=int, default=10)
    parser.add_argument("--her", type=int, default=2)
    args = parser.parse_args()
    trial, export = importlib.import_module("3_cozunurluk_dene"), importlib.import_module("5_aktar")
    grid = tuple(int(v) for v in args.izgara.split("x"))
    dropped = json.load(open(os.path.join(olc.DATA_DIR, "katman_48x48.json")))[args.kalan - 1]["atilan"]
    light = LightSam3(*grid, dropped, dtype=torch.float32, device="cpu").eval()
    encoder, decoder = SimEncoder(light), export.Decoder(light).eval().to("cuda")
    lists = olc.split_lists()
    names = lists["test"][::args.her]
    images = {n: cv2.imread(os.path.join(olc.DATA_DIR, "kareler", n + ".jpg")) for n in names + lists["secim"][::12]}
    frames = [torch.from_numpy(preprocess(images[n], *grid)).to("cuda") for n in lists["secim"][::12]]
    predict = make_predict(light, encoder, decoder)
    wide = {p: 16 for p in POINTS}
    cases = [("32 bit (kayan nokta)", 0.5, 32, {p: 32 for p in POINTS}),
             ("hepsi 8 bit, ölçeksiz", 0.0, 8, {}), ("hepsi 8 bit, kanal ölçekli", 0.5, 8, {}),
             ("ağırlık 8, hepsi 16", 0.5, 8, wide),
             ("akış+norm 16, kalanı 8", 0.5, 8, {"akis": 16, "norm": 16}),
             ("akış+norm+softmax 16", 0.5, 8, {"akis": 16, "norm": 16, "softmax": 16}),
             ("akış+norm+softmax+o+alt 16", 0.5, 8, {"akis": 16, "norm": 16, "softmax": 16, "o": 16, "alt": 16}),
             ("ayni, olcek 0.8", 0.8, 8, {"akis": 16, "norm": 16, "softmax": 16, "o": 16, "alt": 16}),
             ("yukarıdaki + dikkat 16", 0.5, 8, {"akis": 16, "norm": 16, "softmax": 16, "o": 16, "alt": 16, "dikkat": 16, "dikkat_cikti": 16})]
    last = None
    for title, alpha, weight_bits, bits in cases:
        if (alpha, weight_bits) != last:
            encoder.calibrate(frames, alpha, weight_bits)
            last = (alpha, weight_bits)
        encoder.set_bits(bits)
        started = time.time()
        trial.report(title, olc.evaluate(predict, names, images), time.time() - started, len(names))
