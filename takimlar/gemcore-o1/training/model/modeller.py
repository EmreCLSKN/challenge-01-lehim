"""MEB Otonom serit segmentasyonu icin iki aday model.

Giris : 1x3x180x320 (RGB, 0-1 araliginda, ImageNet ortalama/sapma ile normalize)
Cikis : 1xSINIF_SAYISIx45x80 -> orijinal 640x360 karede her 8x8 blok icin bir sinif
"""
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

# MINI_640=1 -> C secenegi (2026-11-24): giris 640x360, cikis 160x90 (4x4 piksel blok)
if os.environ.get("MINI_640") == "1":
    GIRIS_HW, CIKIS_HW = (360, 640), (90, 160)
else:
    GIRIS_HW, CIKIS_HW = (180, 320), (45, 80)
SINIF_SAYISI = 7  # 0 arka plan, 1 yol, 2 duz cizgi, 3 kesikli, 4 yaya, 5 hemzemin, 6 tumsek
ORTALAMA = (0.485, 0.456, 0.406)
SAPMA = (0.229, 0.224, 0.225)


def ds_blok(giris, cikis, adim=1):
    """Derinlemesine ayrilabilir 3x3 konvolusyon: az islem, CPU'da hizli."""
    return nn.Sequential(
        nn.Conv2d(giris, giris, 3, adim, 1, groups=giris, bias=False),
        nn.BatchNorm2d(giris), nn.ReLU(inplace=True),
        nn.Conv2d(giris, cikis, 1, bias=False),
        nn.BatchNorm2d(cikis), nn.ReLU(inplace=True),
    )


class MiniUNet(nn.Module):
    """Sifirdan, cok kucuk kodlayici-cozucu. Cikis girisin 1/4'u."""

    def __init__(self, siniflar=SINIF_SAYISI, g=16):
        super().__init__()
        self.giris = nn.Sequential(nn.Conv2d(3, g, 3, 2, 1, bias=False),
                                   nn.BatchNorm2d(g), nn.ReLU(inplace=True))      # 1/2
        self.e2 = nn.Sequential(ds_blok(g, 2 * g, 2), ds_blok(2 * g, 2 * g))     # 1/4
        self.e3 = nn.Sequential(ds_blok(2 * g, 4 * g, 2), ds_blok(4 * g, 4 * g))  # 1/8
        self.e4 = nn.Sequential(ds_blok(4 * g, 6 * g, 2), ds_blok(6 * g, 6 * g),
                                ds_blok(6 * g, 6 * g))                           # 1/16
        self.d3 = ds_blok(6 * g + 4 * g, 4 * g)
        self.d2 = ds_blok(4 * g + 2 * g, 2 * g)
        self.bas = nn.Conv2d(2 * g, siniflar, 1)

    def forward(self, x):
        x1 = self.giris(x)
        x2 = self.e2(x1)
        x3 = self.e3(x2)
        x4 = self.e4(x3)
        y = F.interpolate(x4, size=x3.shape[-2:], mode="bilinear", align_corners=False)
        y = self.d3(torch.cat([y, x3], 1))
        y = F.interpolate(y, size=x2.shape[-2:], mode="bilinear", align_corners=False)
        y = self.d2(torch.cat([y, x2], 1))
        return self.bas(y)


class LRASPPHizli(nn.Module):
    """torchvision LR-ASPP MobileNetV3-Large; son buyutme tam boyuta degil 1/4'e."""

    def __init__(self, siniflar=SINIF_SAYISI, onceden_egitilmis=True):
        super().__init__()
        from torchvision.models import MobileNet_V3_Large_Weights
        from torchvision.models.segmentation import lraspp_mobilenet_v3_large
        w = MobileNet_V3_Large_Weights.IMAGENET1K_V1 if onceden_egitilmis else None
        m = lraspp_mobilenet_v3_large(weights=None, weights_backbone=w, num_classes=siniflar)
        self.backbone, self.classifier = m.backbone, m.classifier

    def forward(self, x):
        cikis = self.classifier(self.backbone(x))
        return F.interpolate(cikis, size=(x.shape[-2] // 4, x.shape[-1] // 4),
                             mode="bilinear", align_corners=False)


def model_yap(ad, onceden_egitilmis=True):
    if ad == "mini":
        # 2026-12-09 v8 genislik deneyi (takım): MINI_G=16/24/32; varsayilan 16 (v4-v7 ile ayni)
        return MiniUNet(g=int(os.environ.get("MINI_G", "16")))
    if ad == "lraspp":
        return LRASPPHizli(onceden_egitilmis=onceden_egitilmis)
    raise ValueError(ad)
