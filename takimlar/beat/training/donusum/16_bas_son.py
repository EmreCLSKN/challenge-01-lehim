# dosya: 16_bas_son.py — v2 (son: dizilim değişimi de C7x'te): kodlayıcının başını (yama + konum) ve sonunu (256 kanala iniş) C7x parçası yapar
#
# İkisi ARM işlemcisinde 0,7 + 0,8 sn sürüyordu. 14x14 adımlı yama evrişimi, piksel dizilimi değiştirilince 1x1 evrişimle aynıdır.
# Çalıştırma: python 16_bas_son.py     sonra WSL'de: bash tidl_kart.sh parca_bas_son 2 bas son
import importlib
import os

import cv2
import numpy as np
import onnx
import torch
import torch.nn as nn

import olc
from kodlayici import Encoder
from sam3_hafif import DROP_DETR_ENCODER, DROP_VISION, PATCH, LightSam3, preprocess

# ==== AYARLAR (buradan değiştir) ====
GRID = (48, 48)
OUT = r"D:\sam3-gemstone-veri\parca_bas_son"
SAMPLES = r"D:\sam3-gemstone-veri\sinama_v"

old = importlib.import_module("8_tidl_parcalari")


def to_patches(pixels):
    """[1,3,672,672] -> [4,588,24,24]: her 14x14 yama 588 kanala açılır, pencereler (2x2) sırayla dizilir. Kart programıyla aynı."""
    rows, columns = GRID
    x = pixels.reshape(3, rows, PATCH, columns, PATCH).transpose(0, 2, 4, 1, 3).reshape(3 * PATCH * PATCH, rows, columns)
    return np.ascontiguousarray(x.reshape(588, rows // 24, 24, columns // 24, 24).transpose(1, 3, 0, 2, 4).reshape(-1, 588, 24, 24))


def to_raster(tokens):
    """[1,2304,1024]: pencere sırası -> satır sırası. Belirteç satırları bütün hâlde kopyalandığı için kartta hızlıdır."""
    rows, columns = GRID
    x = tokens.reshape(rows // 24, columns // 24, 24, 24, 1024).transpose(0, 2, 1, 3, 4)
    return np.ascontiguousarray(x.reshape(1, rows * columns, 1024))


class HeadPart(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        patch = encoder.patch
        self.conv = nn.Conv2d(588, 1024, 1, bias=patch.bias is not None)
        self.conv.weight = nn.Parameter(patch.weight.data.reshape(1024, 588, 1, 1).clone())
        if patch.bias is not None:
            self.conv.bias = nn.Parameter(patch.bias.data.clone())
        self.register_buffer("position", encoder.position.data.clone())
        self.register_buffer("gain", encoder.norm.weight.data[None, None].clone())
        self.register_buffer("shift", encoder.norm.bias.data[None, None].clone())
        self.eps = encoder.norm.eps

    def forward(self, patches):
        x = self.conv(patches).reshape(1, 1024, 576).transpose(1, 2) + self.position
        centered = x - x.mean(-1, keepdim=True)
        return centered / torch.sqrt(centered.pow(2).mean(-1, keepdim=True) + self.eps) * self.gain + self.shift


class TailPart(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.proj1, self.proj2 = encoder.proj1, encoder.proj2

    def forward(self, x):
        """[1,2304,1024] (satır sırası) -> [1,2304,256]. Devrikler C7x'te: ARM'da 0,5 sn sürüyordu, C7x'te birkaç ms."""
        x = self.proj2(self.proj1(x.transpose(1, 2).reshape(1, 1024, *GRID)))
        return x.reshape(1, 256, GRID[0] * GRID[1]).transpose(1, 2)


@torch.no_grad()
def main():
    os.makedirs(OUT, exist_ok=True)
    light = LightSam3(*GRID, DROP_VISION, DROP_DETR_ENCODER, dtype=torch.float32, device="cpu").eval()
    encoder = Encoder(light).eval()
    names = olc.split_lists()["secim"]
    chosen = names[5::len(names) // 4][:4] + [names[7]]
    frames = [preprocess(cv2.imread(os.path.join(olc.DATA_DIR, "kareler", name + ".jpg")), *GRID) for name in chosen]
    head, tail = HeadPart(encoder).eval(), TailPart(encoder).eval()
    full_head = old.Head(encoder).eval()
    started = [full_head(torch.from_numpy(frame)).numpy() for frame in frames]
    finished = []
    for frame in frames:                                         # bütün bloklardan geçmiş belirteçler (son parçanın girdisi)
        x = encoder.norm(encoder.to_windows(encoder.patch(torch.from_numpy(frame))) + encoder.position)
        for block in encoder.blocks:
            x = block(x)
        finished.append(x.reshape(1, -1, 1024).numpy())
    patches = [to_patches(frame) for frame in frames]
    first = torch.cat([head(torch.from_numpy(patches[-1][w:w + 1])) for w in range(4)], 1).numpy()
    last = tail(torch.from_numpy(to_raster(finished[-1]))).numpy()
    reference = old.Tail(encoder).eval()(torch.from_numpy(finished[-1].reshape(4, 576, 1024))).flatten(2).transpose(1, 2).numpy()
    print(f"baş farkı {np.abs(first - started[-1]).max():.1e}, son farkı {np.abs(last - reference).max():.1e}")
    jobs = (("bas", head, [patches[f][w:w + 1] for f, w in ((0, 0), (1, 1), (2, 2), (3, 3))], patches[-1][2:3], started[-1][:, 1152:1728]),
            ("son", tail, [to_raster(finished[f]) for f in range(4)], to_raster(finished[-1]), reference))
    for name, module, samples, test, expected in jobs:
        path = os.path.join(OUT, name + ".onnx")
        old.save(module, torch.from_numpy(samples[0]), path, ["girdi"])
        graph = onnx.load(path).graph
        if name == "bas":            # karışık bitle derlenince TIDL çöküyor ya da 9 dB veriyor; tamamı 16 bit: 49 dB, pencere başına 11 ms
            with open(os.path.join(OUT, name + ".bit"), "w", encoding="utf-8") as file:
                file.write("16")
        else:
            with open(os.path.join(OUT, name + ".onalti"), "w", encoding="utf-8") as file:
                file.write(",".join(["girdi"] + [node.output[0] for node in graph.node]))
        np.savez(os.path.join(OUT, name + ".npz"), girdi=np.stack(samples))
        np.savez(os.path.join(SAMPLES, name + ".npz"), girdi=test, beklenen=expected)
        print(name, [node.op_type for node in graph.node], "girdi", f"{np.stack(samples).min():.1f}..{np.stack(samples).max():.1f}", flush=True)


if __name__ == "__main__":
    main()
