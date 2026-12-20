"""TIDL 11.0 (C7x/MMA) uyumlu 2B siMLPe / DCT-MLP poz ongorucu modeli.

Yalnizca 4B NCHW operatorleri kullanilir: Conv2d, BatchNorm2d, ReLU, Add.
RNN/LSTM/GRU/Attention/Transpose icermez -> tek %100 C7x alt grafigi.
Girdi/cikti sekli: (B, 34, 1, 24) float32 kesilmis DCT tensoru.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class SiMLPeBlok(nn.Module):
    """Frekans (DCT K=24) ve kanal (34 eklem ekseni) karistiran 4B artik blok."""

    def __init__(self, kanal: int = 64, frekans_cekirdek: int = 3) -> None:
        super().__init__()
        pad = frekans_cekirdek // 2
        # TIDL 11.0 (11_00_06_00) depthwise 1x7 desteklemedigi icin standart groups=1 (1x3) Conv2d -> %100 C7x tek alt-graf
        self.frekans_dw = nn.Conv2d(
            kanal,
            kanal,
            kernel_size=(1, frekans_cekirdek),
            padding=(0, pad),
            groups=1,
            bias=False,
        )
        self.frekans_bn1 = nn.BatchNorm2d(kanal)
        self.frekans_pw = nn.Conv2d(kanal, kanal, kernel_size=1, bias=False)
        self.frekans_bn2 = nn.BatchNorm2d(kanal)

        self.kanal_fc1 = nn.Conv2d(kanal, kanal, kernel_size=1, bias=False)
        self.kanal_bn1 = nn.BatchNorm2d(kanal)
        self.kanal_fc2 = nn.Conv2d(kanal, kanal, kernel_size=1, bias=False)
        self.kanal_bn2 = nn.BatchNorm2d(kanal)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.relu(self.frekans_bn1(self.frekans_dw(x)))
        h = self.frekans_bn2(self.frekans_pw(h))
        x = self.relu(x + h)

        h2 = self.relu(self.kanal_bn1(self.kanal_fc1(x)))
        h2 = self.kanal_bn2(self.kanal_fc2(h2))
        return self.relu(x + h2)


class SiMLPe2D(nn.Module):
    """2B COCO-17 DCT artik poz ongorucusu.

    Girdi:  (B, 34, 1, 24) -> son kareyle doldurulmus gecmis DCT katsayilari
    Cikti:  (B, 34, 1, 24) -> artik gelecek DCT katsayilari (delta_p_hat)
    """

    def __init__(
        self,
        girdi_kanal: int = 34,
        gizli_kanal: int = 64,
        blok_sayisi: int = 4,
        frekans_cekirdek: int = 3,
    ) -> None:
        super().__init__()
        self.giris = nn.Sequential(
            nn.Conv2d(girdi_kanal, gizli_kanal, kernel_size=1, bias=False),
            nn.BatchNorm2d(gizli_kanal),
            nn.ReLU(inplace=True),
        )
        self.bloklar = nn.Sequential(
            *[SiMLPeBlok(gizli_kanal, frekans_cekirdek=frekans_cekirdek) for _ in range(blok_sayisi)]
        )
        self.cikis = nn.Conv2d(gizli_kanal, girdi_kanal, kernel_size=1, bias=True)
        nn.init.zeros_(self.cikis.weight)
        nn.init.zeros_(self.cikis.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.giris(x)
        h = self.bloklar(h)
        return self.cikis(h)


def parametre_sayisi(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
