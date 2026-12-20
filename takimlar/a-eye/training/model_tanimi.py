"""Wasteye segmentasyon modeli: MobileNetV2 kodlayıcı + hafif FPN çözücü.

Yalnızca TIDL'in C7x'te çalıştırdığı işlemler kullanılır: Conv, BatchNorm (katlanır), ReLU6/ReLU, Add,
Resize (nearest). Çıkış: 3 sınıf logit, girişin 1/4 çözünürlüğünde (512x288 girişte 128x72).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

SINIFLAR = ["arka_plan", "tepsi", "yemek"]
GIRIS_G, GIRIS_Y = 512, 288
ORT = (0.485 * 255, 0.456 * 255, 0.406 * 255)
STD = (0.229 * 255, 0.224 * 255, 0.225 * 255)


def cbr(cin: int, cout: int, k: int = 3) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(cin, cout, k, padding=k // 2, bias=False), nn.BatchNorm2d(cout),
                         nn.ReLU(inplace=True))


class WasteyeSeg(nn.Module):
    def __init__(self, sinif: int = 3, kanal: int = 64, onegitimli: bool = True):
        super().__init__()
        agirlik = torchvision.models.MobileNet_V2_Weights.IMAGENET1K_V1 if onegitimli else None
        f = torchvision.models.mobilenet_v2(weights=agirlik).features
        self.s4 = f[:4]     # 24 kanal, 1/4
        self.s8 = f[4:7]    # 32 kanal, 1/8
        self.s16 = f[7:14]  # 96 kanal, 1/16
        self.s32 = f[14:18]  # 320 kanal, 1/32
        self.l4, self.l8 = cbr(24, kanal, 1), cbr(32, kanal, 1)
        self.l16, self.l32 = cbr(96, kanal, 1), cbr(320, kanal, 1)
        self.d16, self.d8, self.d4 = cbr(kanal, kanal), cbr(kanal, kanal), cbr(kanal, kanal)
        self.bas = nn.Sequential(cbr(kanal, kanal), nn.Conv2d(kanal, sinif, 1))
        # Girdi: 0-255 RGB. Normalizasyon burada; dışa aktarımda ilk conv'a katlanır.
        self.register_buffer("ort", torch.tensor(ORT).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1))
        self.normalize_et = True

    @staticmethod
    def _yukari(x: torch.Tensor) -> torch.Tensor:
        return F.interpolate(x, scale_factor=2.0, mode="nearest")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.normalize_et:
            x = (x - self.ort) / self.std
        c4 = self.s4(x)
        c8 = self.s8(c4)
        c16 = self.s16(c8)
        c32 = self.s32(c16)
        p = self.l32(c32)
        p = self.d16(self._yukari(p) + self.l16(c16))
        p = self.d8(self._yukari(p) + self.l8(c8))
        p = self.d4(self._yukari(p) + self.l4(c4))
        return self.bas(p)


def normalizasyonu_katla(model: WasteyeSeg) -> WasteyeSeg:
    """(x - ort) / std işlemini ilk conv'un ağırlık ve sapmasına katlar; model 0-255 girdi alır.

    Not: Kenar dolgusu ham uzayda 0 olur (normalize uzayda -ort/std); kenar piksellerinde çok küçük fark doğar.
    """
    conv: nn.Conv2d = model.s4[0][0]
    w = conv.weight.data.clone()
    std = model.std.view(1, 3, 1, 1)
    ort = model.ort.view(1, 3, 1, 1)
    yeni_w = w / std
    sapma = -(w * (ort / std)).sum(dim=(1, 2, 3))
    yeni = nn.Conv2d(conv.in_channels, conv.out_channels, conv.kernel_size, conv.stride, conv.padding,
                     bias=True)
    yeni.weight.data = yeni_w
    yeni.bias.data = sapma if conv.bias is None else conv.bias.data + sapma
    model.s4[0][0] = yeni
    model.normalize_et = False
    return model
