"""Connectome-constrained Drosophila optic-lobe water bottle detector (FlyBottleConnectomeNet).

Architecture:
  1. Retina (R1-6, R7, R8): 128x72 RGB -> 64x36 compound eye with ON/OFF local
     contrast + chromatic RGB pathways.
  2. Lamina (L1-L5): ConnectomeConv2d (strict FlyWire adjacency mask + Dale's Law)
     + biophysical gain normalization (BatchNorm2d).
  3. Medulla (Mi1..Tm5b, 11 types): ConnectomeConv2d stride 2 -> 32x18 retinotopic map.
  4. Lobula (T4a-d, T5a-d, LC11, LC4): ConnectomeConv2d on 32x18 + wide-field LPTC
     context branch (16x9 -> 32x18) for full-silhouette bottle recognition.
  5. Retinotopic Visual Projection Head: predicts per-cell bottle center logit
     (1, 18, 32) and normalized (w, h) bounding-box size (2, 18, 32).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from fly_connectome import (
    ConnectomeConv2d,
    LAMINA_TO_MEDULLA_EDGES,
    LAMINA_TYPES,
    LOBULA_TYPES,
    MEDULLA_TO_LOBULA_EDGES,
    MEDULLA_TYPES,
    RETINA_TO_LAMINA_EDGES,
    RETINA_TYPES,
)

IN_H, IN_W = 72, 128
MAP_H, MAP_W = 18, 32


class BottlePhotoreceptorFrontend(nn.Module):
    """128x72 RGB -> 64x36 compound-eye photoreceptors (ON/OFF contrast + color)."""

    def __init__(self, channels_per_type: int = 4):
        super().__init__()
        self.c = channels_per_type
        self.ommatidia_pool = nn.AvgPool2d(kernel_size=2, stride=2)  # 72x128 -> 36x64
        self.local_pool = nn.AvgPool2d(kernel_size=5, stride=1, padding=2)

        # 9 inputs: [ON contrast (3), OFF contrast (3), raw RGB (3)]
        self.spectral_conv = nn.Conv2d(9, 3 * channels_per_type, kernel_size=1, bias=True)
        self.bn = nn.BatchNorm2d(3 * channels_per_type)
        spectral_init = torch.tensor(
            [
                [0.30, 0.59, 0.11],  # R1-6 luminance
                [0.05, 0.15, 0.85],  # R7 blue
                [0.55, 0.45, 0.05],  # R8 yellow/red
            ],
            dtype=torch.float32,
        )
        with torch.no_grad():
            self.spectral_conv.weight.zero_()
            self.spectral_conv.bias.zero_()
            for t_idx in range(3):
                for c_idx in range(channels_per_type):
                    out_ch = t_idx * channels_per_type + c_idx
                    if c_idx == 0:
                        self.spectral_conv.weight[out_ch, :3, 0, 0].copy_(spectral_init[t_idx] * 2.0)
                    elif c_idx == 1:
                        self.spectral_conv.weight[out_ch, 3:6, 0, 0].copy_(spectral_init[t_idx] * 2.0)
                    else:
                        self.spectral_conv.weight[out_ch, 6:9, 0, 0].copy_(spectral_init[t_idx] * 1.2)
                        self.spectral_conv.weight[out_ch, :3, 0, 0].copy_(spectral_init[t_idx] * 0.6)

    def forward(self, rgb: torch.Tensor) -> torch.Tensor:
        omm = self.ommatidia_pool(rgb)
        delta = omm - self.local_pool(omm)
        inp = torch.cat([F.relu(delta), F.relu(-delta), omm], dim=1)
        return F.relu(self.bn(self.spectral_conv(inp)))


class FlyBottleConnectomeNet(nn.Module):
    """Connectome-constrained retinotopic water-bottle detector."""

    def __init__(self, channels_per_type: int = 4):
        super().__init__()
        self.c = channels_per_type
        self.retina = BottlePhotoreceptorFrontend(channels_per_type=channels_per_type)

        self.retina_to_lamina = ConnectomeConv2d(
            RETINA_TYPES,
            LAMINA_TYPES,
            RETINA_TO_LAMINA_EDGES,
            kernel_size=3,
            stride=1,
            channels_per_type=channels_per_type,
        )
        self.bn_lam = nn.BatchNorm2d(len(LAMINA_TYPES) * channels_per_type)

        self.lamina_to_medulla = ConnectomeConv2d(
            LAMINA_TYPES + RETINA_TYPES,
            MEDULLA_TYPES,
            LAMINA_TO_MEDULLA_EDGES,
            kernel_size=3,
            stride=2,  # 36x64 -> 18x32
            channels_per_type=channels_per_type,
        )
        self.bn_med = nn.BatchNorm2d(len(MEDULLA_TYPES) * channels_per_type)

        self.medulla_to_lobula = ConnectomeConv2d(
            MEDULLA_TYPES,
            LOBULA_TYPES,
            MEDULLA_TO_LOBULA_EDGES,
            kernel_size=3,
            stride=1,
            channels_per_type=channels_per_type,
        )
        self.bn_lob = nn.BatchNorm2d(len(LOBULA_TYPES) * channels_per_type)

        lob_ch = len(LOBULA_TYPES) * channels_per_type  # 40
        med_color_ch = 3 * channels_per_type  # Dm8, Tm5a, Tm5b = 12
        self.lptc_wide = nn.Sequential(
            nn.AvgPool2d(kernel_size=2, stride=2),  # 18x32 -> 9x16
            nn.Conv2d(lob_ch + med_color_ch, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.lptc_fuse = nn.Sequential(
            nn.Conv2d(lob_ch + med_color_ch + 32, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.head_obj = nn.Conv2d(32, 1, kernel_size=1)
        self.head_wh = nn.Conv2d(32, 2, kernel_size=1)
        with torch.no_grad():
            self.head_obj.bias.fill_(-3.0)

    def forward(self, rgb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        ret = self.retina(rgb)
        lam = F.relu(self.bn_lam(self.retina_to_lamina(ret)))
        med = F.relu(self.bn_med(self.lamina_to_medulla(torch.cat([lam, ret], dim=1))))
        lob = F.relu(self.bn_lob(self.medulla_to_lobula(med)))

        color = med[:, -3 * self.c :, :, :]
        lob_c = torch.cat([lob, color], dim=1)
        wide = self.lptc_wide(lob_c)
        wide_up = F.interpolate(wide, size=(MAP_H, MAP_W), mode="nearest")
        fused = self.lptc_fuse(torch.cat([lob_c, wide_up], dim=1))

        obj_logits = self.head_obj(fused)
        box_wh = torch.sigmoid(self.head_wh(fused))
        return obj_logits, box_wh


class FoldedFlyBottleEdge(nn.Module):
    """ONNX/NPU deployment wrapper with connectome & Dale weights folded into plain Conv2d."""

    def __init__(self, trained: FlyBottleConnectomeNet):
        super().__init__()
        self.c = trained.c
        self.retina = trained.retina
        self.r2l = self._fold(trained.retina_to_lamina)
        self.bn_lam = trained.bn_lam
        self.l2m = self._fold(trained.lamina_to_medulla)
        self.bn_med = trained.bn_med
        self.m2lob = self._fold(trained.medulla_to_lobula)
        self.bn_lob = trained.bn_lob
        self.lptc_wide = trained.lptc_wide
        self.lptc_fuse = trained.lptc_fuse
        self.head_obj = trained.head_obj
        self.head_wh = trained.head_wh

    @staticmethod
    def _fold(conn_conv: ConnectomeConv2d) -> nn.Conv2d:
        w = conn_conv.effective_weight().detach().clone()
        b = conn_conv.bias.detach().clone()
        out_c, in_c, kh, kw = w.shape
        conv = nn.Conv2d(in_c, out_c, kernel_size=(kh, kw), stride=conn_conv.stride, padding=conn_conv.padding)
        with torch.no_grad():
            conv.weight.copy_(w)
            conv.bias.copy_(b)
        return conv

    def forward(self, rgb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        ret = self.retina(rgb)
        lam = F.relu(self.bn_lam(self.r2l(ret)))
        med = F.relu(self.bn_med(self.l2m(torch.cat([lam, ret], dim=1))))
        lob = F.relu(self.bn_lob(self.m2lob(med)))

        color = med[:, -3 * self.c :, :, :]
        lob_c = torch.cat([lob, color], dim=1)
        wide = self.lptc_wide(lob_c)
        wide_up = F.interpolate(wide, size=(MAP_H, MAP_W), mode="nearest")
        fused = self.lptc_fuse(torch.cat([lob_c, wide_up], dim=1))
        return self.head_obj(fused), torch.sigmoid(self.head_wh(fused))
