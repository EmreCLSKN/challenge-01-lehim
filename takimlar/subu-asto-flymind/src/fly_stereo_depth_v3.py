"""Connectome-constrained binocular fly stereo depth network (v3).

Biologically grounded architecture for 0.45 m - 7.5 m stereo depth:
  1. 128x72 stereo input -> 36x128 high-horizontal-acuity compound-eye array
     (preserving full 128-column epipolar disparity resolution for far targets).
  2. Dual ON / OFF horizontal center-surround photoreceptors (1x5 lateral
     inhibition) feeding strict ConnectomeConv2d Retina -> Lamina -> Medulla
     layers (0% zero-mask leakage, 0% Dale's Law violation during training).
  3. Zero-mean spatial Normalized Cross-Correlation (NCC) across three nested
     fixed center ROIs (12x6 exact SGBM box, 20x10 mid, 32x16 wide context)
     for shifts 2..42 columns (0.51 m - 10.75 m, zero window shrinkage).
  4. Shift-equivariant disparity cost filter + population-vector soft-argmax
     readout directly mapped via calibrated stereo geometry (Z = f*B / shift).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from fly_connectome import (
    ConnectomeConv2d,
    FlyConnectomeNet,
    LAMINA_TO_MEDULLA_EDGES,
    LAMINA_TYPES,
    MEDULLA_TYPES,
    RETINA_TO_LAMINA_EDGES,
    RETINA_TYPES,
)

IN_H, IN_W = 72, 128
GRID_H, GRID_W = 36, 128
MIN_SHIFT = 2
MAX_SHIFT = 42  # 41 shifts: 2..42 cols (0.51 m .. 10.75 m for FB_PX=21.4975)
NUM_SHIFTS = MAX_SHIFT - MIN_SHIFT + 1
FB_PX = 21.4975132  # f * B / 6 at 128px width


class PhotoreceptorFrontendV3(nn.Module):
    """128x72 RGB -> 36x128 ON/OFF horizontal-contrast compound-eye photoreceptors."""

    def __init__(self, channels_per_type: int = 2):
        super().__init__()
        self.c = channels_per_type
        # Vertical 2x1 pooling preserves full 128-column horizontal disparity acuity
        self.ommatidia_pool = nn.AvgPool2d(kernel_size=(2, 1), stride=(2, 1))
        # Horizontal 1x5 lateral inhibition extracts vertical edges along epipolar lines
        self.horiz_surround = nn.AvgPool2d(kernel_size=(1, 5), stride=1, padding=(0, 2))

        spectral_init = torch.tensor(
            [
                [0.30, 0.59, 0.11],  # R1-6 luminance
                [0.05, 0.15, 0.85],  # R7 blue
                [0.55, 0.45, 0.05],  # R8 yellow/red
            ],
            dtype=torch.float32,
        )
        self.spectral_conv = nn.Conv2d(6, 3 * channels_per_type, kernel_size=1, bias=True)
        with torch.no_grad():
            self.spectral_conv.weight.zero_()
            self.spectral_conv.bias.zero_()
            for t_idx in range(3):
                for c_idx in range(channels_per_type):
                    out_ch = t_idx * channels_per_type + c_idx
                    if c_idx % 2 == 0:
                        self.spectral_conv.weight[out_ch, :3, 0, 0].copy_(spectral_init[t_idx] * 2.5)
                    else:
                        self.spectral_conv.weight[out_ch, 3:, 0, 0].copy_(spectral_init[t_idx] * 2.5)

    def forward(self, rgb: torch.Tensor) -> torch.Tensor:
        omm = self.ommatidia_pool(rgb)
        delta = omm - self.horiz_surround(omm)
        on_off = torch.cat([F.relu(delta), F.relu(-delta)], dim=1)
        return F.relu(self.spectral_conv(on_off))


def _patch_ncc(l_patch: torch.Tensor, r_patch: torch.Tensor) -> torch.Tensor:
    """Zero-mean normalized cross-correlation over (C, H, W) per batch item."""
    lc = l_patch - l_patch.mean(dim=(2, 3), keepdim=True)
    rc = r_patch - r_patch.mean(dim=(2, 3), keepdim=True)
    num = (lc * rc).sum(dim=(1, 2, 3))
    den_l = (lc * lc).sum(dim=(1, 2, 3)).add(1e-6).sqrt()
    den_r = (rc * rc).sum(dim=(1, 2, 3)).add(1e-6).sqrt()
    return num / (den_l * den_r)


def _standardize(c: torch.Tensor) -> torch.Tensor:
    return (c - c.mean(dim=1, keepdim=True)) / (c.std(dim=1, keepdim=True, unbiased=False) + 1e-4)


def _stereo_ncc_volume(l_feat: torch.Tensor, r_feat: torch.Tensor) -> torch.Tensor:
    """Compute multi-scale fixed-window NCC curves across shifts 2..42."""
    # Exact SGBM center ROI [186:246, 354:414] at 768x432 -> [15:21, 58:70] at 36x128
    # Max right col: 70 + 42 = 112 <= 128
    l_ctr = l_feat[:, :, 15:21, 58:70]
    # Mid ROI [13:23, 54:74]; max right col: 74 + 42 = 116 <= 128
    l_mid = l_feat[:, :, 13:23, 54:74]
    # Wide ROI [10:26, 48:80]; max right col: 80 + 42 = 122 <= 128
    l_wid = l_feat[:, :, 10:26, 48:80]

    ctr_costs, mid_costs, wid_costs = [], [], []
    for shift in range(MIN_SHIFT, MAX_SHIFT + 1):
        ctr_costs.append(_patch_ncc(l_ctr, r_feat[:, :, 15:21, 58 + shift : 70 + shift]).unsqueeze(1))
        mid_costs.append(_patch_ncc(l_mid, r_feat[:, :, 13:23, 54 + shift : 74 + shift]).unsqueeze(1))
        wid_costs.append(_patch_ncc(l_wid, r_feat[:, :, 10:26, 48 + shift : 80 + shift]).unsqueeze(1))

    c_ctr = torch.cat(ctr_costs, dim=1)
    c_mid = torch.cat(mid_costs, dim=1)
    c_wid = torch.cat(wid_costs, dim=1)
    # Shape (B, 6, 1, 41)
    return torch.stack(
        [c_ctr, _standardize(c_ctr), c_mid, _standardize(c_mid), c_wid, _standardize(c_wid)],
        dim=1,
    ).unsqueeze(2)


class DisparityPopulationReadout(nn.Module):
    """Shift-equivariant 1D disparity filter + soft-argmax geometric depth readout."""

    def __init__(self, min_shift: int = MIN_SHIFT, max_shift: int = MAX_SHIFT, fb_px: float = FB_PX):
        super().__init__()
        self.fb_px = float(fb_px)
        self.cost_filter = nn.Sequential(
            nn.Conv2d(6, 16, kernel_size=(1, 5), padding=(0, 2)),
            nn.ReLU(),
            nn.Conv2d(16, 1, kernel_size=(1, 5), padding=(0, 2)),
        )
        self.log_temp = nn.Parameter(torch.tensor(1.4))
        self.log_scale = nn.Parameter(torch.tensor(0.0))
        shifts = torch.arange(min_shift, max_shift + 1, dtype=torch.float32).view(1, -1)
        self.register_buffer("shift_grid", shifts)

    def forward(self, cost_vol: torch.Tensor) -> torch.Tensor:
        logits = self.cost_filter(cost_vol).squeeze(2).squeeze(1)  # (B, 41)
        probs = F.softmax(logits * self.log_temp.exp(), dim=1)
        expected_shift = (probs * self.shift_grid).sum(dim=1).clamp(min=2.6)
        depth_m = (self.fb_px * self.log_scale.exp()) / expected_shift
        return depth_m.log()


class FlyStereoDepthV3(nn.Module):
    """Connectome-constrained Retina -> Lamina -> Medulla stereo depth network."""

    def __init__(self, pretrained: str | None = None, channels_per_type: int = 2):
        super().__init__()
        self.c = channels_per_type
        self.retina = PhotoreceptorFrontendV3(channels_per_type=channels_per_type)
        self.retina_to_lamina = ConnectomeConv2d(
            RETINA_TYPES,
            LAMINA_TYPES,
            RETINA_TO_LAMINA_EDGES,
            kernel_size=3,
            channels_per_type=channels_per_type,
        )
        self.lamina_to_medulla = ConnectomeConv2d(
            LAMINA_TYPES + RETINA_TYPES,
            MEDULLA_TYPES,
            LAMINA_TO_MEDULLA_EDGES,
            kernel_size=3,
            channels_per_type=channels_per_type,
        )

        if pretrained is not None:
            fly = FlyConnectomeNet(channels_per_type=channels_per_type, seq_len=6)
            fly.load_state_dict(torch.load(pretrained, map_location="cpu", weights_only=True))
            with torch.no_grad():
                self.retina_to_lamina.raw_weight.copy_(fly.retina_to_lamina.raw_weight)
                self.retina_to_lamina.bias.copy_(fly.retina_to_lamina.bias)
                self.lamina_to_medulla.raw_weight.copy_(fly.lamina_to_medulla.raw_weight)
                self.lamina_to_medulla.bias.copy_(fly.lamina_to_medulla.bias)

        self.readout = DisparityPopulationReadout()

    def encode_eye(self, rgb: torch.Tensor) -> torch.Tensor:
        ret = self.retina(rgb)
        lam = F.relu(self.retina_to_lamina(ret))
        med = F.relu(self.lamina_to_medulla(torch.cat([lam, ret], dim=1)))
        return torch.cat([ret, med], dim=1)

    def forward(self, left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        l_feat = self.encode_eye(left)
        r_feat = self.encode_eye(right)
        cost_vol = _stereo_ncc_volume(l_feat, r_feat)
        return self.readout(cost_vol)


class FoldedFlyStereoDepthV3Edge(nn.Module):
    """ONNX/NPU deployment wrapper with connectome & Dale weights folded into plain Conv2d."""

    def __init__(self, trained: FlyStereoDepthV3):
        super().__init__()
        self.retina = trained.retina
        self.r2l = self._fold(trained.retina_to_lamina)
        self.l2m = self._fold(trained.lamina_to_medulla)
        self.readout = trained.readout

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

    def encode_eye(self, rgb: torch.Tensor) -> torch.Tensor:
        ret = self.retina(rgb)
        lam = F.relu(self.r2l(ret))
        med = F.relu(self.l2m(torch.cat([lam, ret], dim=1)))
        return torch.cat([ret, med], dim=1)

    def forward(self, left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        l_feat = self.encode_eye(left)
        r_feat = self.encode_eye(right)
        cost_vol = _stereo_ncc_volume(l_feat, r_feat)
        return self.readout(cost_vol)
