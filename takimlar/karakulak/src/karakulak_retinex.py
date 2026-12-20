"""NOCTIS-O1 Core 0: Physics-Unfolded Wavelet-Retinex + Star/SimpleGate Network.

Designed specifically for TI AM67A / J722S (C7x DSP + MMA) TIDL 11.0 compilation:
- Odd-kernel (1x1, 3x3) convolutions and multiplier-1 depthwise convolutions only
- Activation-free Star/SimpleGate (parallel 1x1 Conv2d + Mul, avoiding Split/Slice)
- No Div, GELU, LayerNorm, Softmax, or even-sized kernels (2x2/4x4)
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class StarSimpleGateBlock(nn.Module):
    """Activation-free Star / SimpleGate block using parallel 1x1 convs + Mul."""

    def __init__(self, channels: int, expand_ratio: int = 2) -> None:
        super().__init__()
        hidden = channels * expand_ratio
        self.dwconv = nn.Conv2d(
            channels, channels, kernel_size=3, stride=1, padding=1, groups=channels, bias=True
        )
        self.gate_a = nn.Conv2d(channels, hidden, kernel_size=1, stride=1, padding=0, bias=True)
        self.gate_b = nn.Conv2d(channels, hidden, kernel_size=1, stride=1, padding=0, bias=True)
        self.proj = nn.Conv2d(hidden, channels, kernel_size=1, stride=1, padding=0, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.dwconv(x)
        gated = self.gate_a(h) * self.gate_b(h)
        return x + self.proj(gated)


class UnfoldedGainStage(nn.Module):
    """Single weight-shared HQS / Self-Calibrated Retinex illumination-gain stage.

    Computes a bounded physical gain map G_k in [0.5, g_max] via
    G_k = 0.5 + (g_max - 0.5) * sigmoid(...) so highlights can compress gently while
    shadows boost cleanly, and updates R_k = I * G_k + delta_R_k without Div.
    """

    def __init__(self, hidden_channels: int = 32, g_max: float = 8.5) -> None:
        super().__init__()
        self.g_scale = float(g_max - 0.5)
        self.stem = nn.Sequential(
            nn.Conv2d(6, hidden_channels, kernel_size=3, stride=1, padding=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(
                hidden_channels,
                hidden_channels,
                kernel_size=3,
                stride=1,
                padding=1,
                groups=hidden_channels,
                bias=True,
            ),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=1, stride=1, padding=0, bias=True),
            nn.ReLU(inplace=True),
        )
        self.star = StarSimpleGateBlock(hidden_channels, expand_ratio=2)
        self.gain_head = nn.Conv2d(hidden_channels, 3, kernel_size=3, stride=1, padding=1, bias=True)
        self.res_head = nn.Conv2d(hidden_channels, 3, kernel_size=3, stride=1, padding=1, bias=True)

    def forward(self, img: torch.Tensor, prev_r: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feat = self.star(self.stem(torch.cat([img, prev_r], dim=1)))
        gain = 0.5 + self.g_scale * torch.sigmoid(self.gain_head(feat))
        r_next = img * gain + self.res_head(feat)
        return r_next, gain


class BurtAdelsonWavelet3x3(nn.Module):
    """Fixed odd-kernel (3x3, stride=2) separable Burt-Adelson sub-band decomposition.

    Produces LL, LH, HL, HH bands using multiplier-1 depthwise convolutions (no 2x2 kernels).
    """

    def __init__(self, channels: int = 3) -> None:
        super().__init__()
        lp = torch.tensor([1.0, 2.0, 1.0], dtype=torch.float32) / 4.0
        hp = torch.tensor([-1.0, 0.0, 1.0], dtype=torch.float32) / 2.0

        kernels = {
            "ll": torch.outer(lp, lp),
            "lh": torch.outer(lp, hp),
            "hl": torch.outer(hp, lp),
            "hh": torch.outer(hp, hp),
        }

        self.conv_ll = nn.Conv2d(channels, channels, 3, stride=2, padding=1, groups=channels, bias=False)
        self.conv_lh = nn.Conv2d(channels, channels, 3, stride=2, padding=1, groups=channels, bias=False)
        self.conv_hl = nn.Conv2d(channels, channels, 3, stride=2, padding=1, groups=channels, bias=False)
        self.conv_hh = nn.Conv2d(channels, channels, 3, stride=2, padding=1, groups=channels, bias=False)

        for conv, name in (
            (self.conv_ll, "ll"),
            (self.conv_lh, "lh"),
            (self.conv_hl, "hl"),
            (self.conv_hh, "hh"),
        ):
            w = kernels[name].view(1, 1, 3, 3).repeat(channels, 1, 1, 1)
            conv.weight.data.copy_(w)
            conv.weight.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        ll = self.conv_ll(x)
        hf = torch.cat([self.conv_lh(x), self.conv_hl(x), self.conv_hh(x)], dim=1)
        return ll, hf


class LLContextNet(nn.Module):
    """Multi-scale low-frequency structural color and global exposure branch (100% MMA ops)."""

    def __init__(self, channels: int = 24) -> None:
        super().__init__()
        self.in_conv = nn.Sequential(
            nn.Conv2d(3, channels, kernel_size=3, stride=1, padding=1, bias=True),
            nn.ReLU(inplace=True),
        )
        self.local_block = StarSimpleGateBlock(channels, expand_ratio=2)
        self.down = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, stride=2, padding=1, bias=True),
            nn.ReLU(inplace=True),
            StarSimpleGateBlock(channels, expand_ratio=2),
        )
        self.out_conv = nn.Sequential(
            StarSimpleGateBlock(channels, expand_ratio=2),
            nn.Conv2d(channels, 3, kernel_size=3, stride=1, padding=1, bias=True),
        )

    def forward(self, ll: torch.Tensor) -> torch.Tensor:
        h = self.local_block(self.in_conv(ll))
        ctx = F.interpolate(self.down(h), scale_factor=2.0, mode="nearest")
        return self.out_conv(h + ctx)


class KarakulakRetinexNet(nn.Module):
    """NOCTIS-O1 Core 0 low-light physics-unfolded restoration network."""

    def __init__(
        self,
        num_stages: int = 3,
        stage_channels: int = 32,
        wavelet_channels: int = 40,
        fuse_channels: int = 32,
        g_max: float = 8.5,
    ) -> None:
        super().__init__()
        self.num_stages = num_stages
        self.stage = UnfoldedGainStage(hidden_channels=stage_channels, g_max=g_max)
        self.wavelet = BurtAdelsonWavelet3x3(channels=3)

        # Low-frequency (LL) structural color & global illumination context
        self.ll_net = LLContextNet(channels=24)

        # High-frequency (LH, HL, HH = 9 channels) ISO noise suppression
        self.hf_in = nn.Sequential(
            nn.Conv2d(9, wavelet_channels, kernel_size=1, stride=1, padding=0, bias=True),
            nn.ReLU(inplace=True),
        )
        self.hf_blocks = nn.Sequential(
            StarSimpleGateBlock(wavelet_channels, expand_ratio=2),
            StarSimpleGateBlock(wavelet_channels, expand_ratio=2),
        )
        self.hf_out = nn.Conv2d(wavelet_channels, 9, kernel_size=1, stride=1, padding=0, bias=True)

        # Full-resolution wavelet fusion head
        self.fuse = nn.Sequential(
            nn.Conv2d(15, fuse_channels, kernel_size=3, stride=1, padding=1, bias=True),
            nn.ReLU(inplace=True),
            StarSimpleGateBlock(fuse_channels, expand_ratio=2),
            nn.Conv2d(fuse_channels, 3, kernel_size=3, stride=1, padding=1, bias=True),
        )

    def forward_with_aux(self, img: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        r = img
        gain = img
        for _ in range(self.num_stages):
            r, gain = self.stage(img, r)

        ll, hf = self.wavelet(r)
        ll_clean = ll + self.ll_net(ll)
        hf_clean = hf + self.hf_out(self.hf_blocks(self.hf_in(hf)))

        ll_up = F.interpolate(ll_clean, scale_factor=2.0, mode="nearest")
        hf_up = F.interpolate(hf_clean, scale_factor=2.0, mode="nearest")

        refined = r + self.fuse(torch.cat([r, ll_up, hf_up], dim=1))
        out = 1.0 - F.relu(1.0 - F.relu(refined))
        return out, r, gain

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        out, _, _ = self.forward_with_aux(img)
        return out


class RetinexPhysicsLoss(nn.Module):
    """Training-only physics-guided loss: Charbonnier + SSIM + Retinex consistency + TV + Wavelet L1."""

    def __init__(self, eps: float = 1e-3) -> None:
        super().__init__()
        self.eps_sq = eps * eps
        self.wavelet = BurtAdelsonWavelet3x3(channels=3)

    def charbonnier(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        diff = pred - target
        return torch.mean(torch.sqrt(diff * diff + self.eps_sq))

    def ssim_loss(self, pred: torch.Tensor, target: torch.Tensor, window_size: int = 11) -> torch.Tensor:
        c1 = 0.01 ** 2
        c2 = 0.03 ** 2
        coords = torch.arange(window_size, dtype=pred.dtype, device=pred.device) - window_size // 2
        g = torch.exp(-(coords ** 2) / (2.0 * 1.5 ** 2))
        g = g / g.sum()
        kernel = torch.outer(g, g).view(1, 1, window_size, window_size).repeat(3, 1, 1, 1)
        pad = window_size // 2

        mu_x = F.conv2d(pred, kernel, padding=pad, groups=3)
        mu_y = F.conv2d(target, kernel, padding=pad, groups=3)
        mu_x_sq = mu_x * mu_x
        mu_y_sq = mu_y * mu_y
        mu_xy = mu_x * mu_y

        sigma_x_sq = F.conv2d(pred * pred, kernel, padding=pad, groups=3) - mu_x_sq
        sigma_y_sq = F.conv2d(target * target, kernel, padding=pad, groups=3) - mu_y_sq
        sigma_xy = F.conv2d(pred * target, kernel, padding=pad, groups=3) - mu_xy

        num = (2.0 * mu_xy + c1) * (2.0 * sigma_xy + c2)
        den = (mu_x_sq + mu_y_sq + c1) * (sigma_x_sq + sigma_y_sq + c2)
        ssim_map = num / (den + 1e-8)
        return torch.mean(1.0 - ssim_map) * 0.5

    @staticmethod
    def tv_loss(x: torch.Tensor) -> torch.Tensor:
        dy = torch.abs(x[:, :, 1:, :] - x[:, :, :-1, :]).mean()
        dx = torch.abs(x[:, :, :, 1:] - x[:, :, :, :-1]).mean()
        return dy + dx

    def forward(
        self,
        low_img: torch.Tensor,
        pred: torch.Tensor,
        reflectance: torch.Tensor,
        gain: torch.Tensor,
        target: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        l_charb = self.charbonnier(pred, target)
        l_ssim = self.ssim_loss(pred, target)
        l_retinex = F.l1_loss(low_img, reflectance / (gain + 1e-4))
        l_tv = self.tv_loss(gain)
        p_ll, p_hf = self.wavelet(pred)
        t_ll, t_hf = self.wavelet(target)
        l_freq = F.l1_loss(p_ll, t_ll) + 0.5 * F.l1_loss(p_hf, t_hf)

        total = l_charb + 0.35 * l_ssim + 0.15 * l_retinex + 0.02 * l_tv + 0.25 * l_freq
        return {
            "total": total,
            "charb": l_charb,
            "ssim": l_ssim,
            "retinex": l_retinex,
            "tv": l_tv,
            "freq": l_freq,
        }


class KarakulakRetinexNetFast(nn.Module):
    """4x-faster half-resolution Core 0 Retinex + 8-ch full-res anti-aliasing head (100% C7x ops)."""

    def __init__(
        self,
        num_stages: int = 3,
        stage_channels: int = 24,
        wavelet_channels: int = 32,
        fuse_channels: int = 24,
        aa_channels: int = 8,
        g_max: float = 8.5,
    ) -> None:
        super().__init__()
        self.num_stages = num_stages
        self.g_scale = float(g_max - 0.5)
        self.down_stem = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 3, kernel_size=3, stride=1, padding=1, bias=True),
            nn.ReLU(inplace=True),
        )
        self.stage = UnfoldedGainStage(hidden_channels=stage_channels, g_max=g_max)
        self.wavelet = BurtAdelsonWavelet3x3(channels=3)
        self.ll_net = LLContextNet(channels=20)
        self.hf_in = nn.Sequential(
            nn.Conv2d(9, wavelet_channels, kernel_size=1, stride=1, padding=0, bias=True),
            nn.ReLU(inplace=True),
        )
        self.hf_blocks = nn.Sequential(
            StarSimpleGateBlock(wavelet_channels, expand_ratio=2),
            StarSimpleGateBlock(wavelet_channels, expand_ratio=2),
        )
        self.hf_out = nn.Conv2d(wavelet_channels, 9, kernel_size=1, stride=1, padding=0, bias=True)
        self.fuse_half = nn.Sequential(
            nn.Conv2d(15, fuse_channels, kernel_size=3, stride=1, padding=1, bias=True),
            nn.ReLU(inplace=True),
            StarSimpleGateBlock(fuse_channels, expand_ratio=2),
        )
        self.gain_half = nn.Conv2d(fuse_channels, 3, kernel_size=3, stride=1, padding=1, bias=True)
        self.delta_half = nn.Conv2d(fuse_channels, 3, kernel_size=3, stride=1, padding=1, bias=True)
        # Tiny 8-channel full-resolution depthwise-separable anti-aliasing residual head
        self.aa_head = nn.Sequential(
            nn.Conv2d(3, aa_channels, kernel_size=1, stride=1, padding=0, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(aa_channels, aa_channels, kernel_size=3, stride=1, padding=1, groups=aa_channels, bias=True),
            nn.Conv2d(aa_channels, 3, kernel_size=1, stride=1, padding=0, bias=True),
        )

    def forward_with_aux(self, img: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        img_half = self.down_stem(img)
        r = img_half
        for _ in range(self.num_stages):
            r, _ = self.stage(img_half, r)

        ll, hf = self.wavelet(r)
        ll_clean = ll + self.ll_net(ll)
        hf_clean = hf + self.hf_out(self.hf_blocks(self.hf_in(hf)))
        ll_up = F.interpolate(ll_clean, scale_factor=2.0, mode="nearest")
        hf_up = F.interpolate(hf_clean, scale_factor=2.0, mode="nearest")

        feat_half = self.fuse_half(torch.cat([r, ll_up, hf_up], dim=1))
        g_half = 0.5 + self.g_scale * torch.sigmoid(self.gain_half(feat_half))
        d_half = self.delta_half(feat_half)

        g_up = F.interpolate(g_half, scale_factor=2.0, mode="nearest")
        d_up = F.interpolate(d_half, scale_factor=2.0, mode="nearest")
        base = img * g_up + d_up
        refined = base + self.aa_head(base)
        out = 1.0 - F.relu(1.0 - F.relu(refined))
        return out, base, g_up

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        out, _, _ = self.forward_with_aux(img)
        return out


class KarakulakUNetRetinex(nn.Module):
    """Multi-scale 100% C7x U-Net + Retinex restoration network for strong ISO denoising & 20+ dB PSNR."""

    def __init__(self, g_max: float = 8.5) -> None:
        super().__init__()
        self.g_scale = float(g_max - 0.5)
        self.prior = nn.Sequential(
            nn.Conv2d(3, 24, kernel_size=3, stride=1, padding=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(24, 3, kernel_size=3, stride=1, padding=1, bias=True),
        )

        # Encoder: 384x512 (24) -> 192x256 (40) -> 96x128 (64) -> 48x64 (96)
        self.enc1_in = nn.Sequential(
            nn.Conv2d(6, 24, kernel_size=3, stride=1, padding=1, bias=True),
            nn.ReLU(inplace=True),
            StarSimpleGateBlock(24, expand_ratio=2),
        )
        self.down1 = nn.Sequential(
            nn.Conv2d(24, 40, kernel_size=3, stride=2, padding=1, bias=True),
            nn.ReLU(inplace=True),
            StarSimpleGateBlock(40, expand_ratio=2),
            StarSimpleGateBlock(40, expand_ratio=2),
        )
        self.down2 = nn.Sequential(
            nn.Conv2d(40, 64, kernel_size=3, stride=2, padding=1, bias=True),
            nn.ReLU(inplace=True),
            StarSimpleGateBlock(64, expand_ratio=2),
            StarSimpleGateBlock(64, expand_ratio=2),
        )
        self.bottleneck = nn.Sequential(
            nn.Conv2d(64, 96, kernel_size=3, stride=2, padding=1, bias=True),
            nn.ReLU(inplace=True),
            StarSimpleGateBlock(96, expand_ratio=2),
            StarSimpleGateBlock(96, expand_ratio=2),
            StarSimpleGateBlock(96, expand_ratio=2),
        )

        # Decoder with Concat skip + 1x1 projection + StarSimpleGate
        self.dec2 = nn.Sequential(
            nn.Conv2d(96 + 64, 64, kernel_size=1, stride=1, padding=0, bias=True),
            nn.ReLU(inplace=True),
            StarSimpleGateBlock(64, expand_ratio=2),
        )
        self.dec1 = nn.Sequential(
            nn.Conv2d(64 + 40, 40, kernel_size=1, stride=1, padding=0, bias=True),
            nn.ReLU(inplace=True),
            StarSimpleGateBlock(40, expand_ratio=2),
        )
        self.dec0 = nn.Sequential(
            nn.Conv2d(40 + 24, 24, kernel_size=1, stride=1, padding=0, bias=True),
            nn.ReLU(inplace=True),
            StarSimpleGateBlock(24, expand_ratio=2),
        )
        self.gain_head = nn.Conv2d(24, 3, kernel_size=3, stride=1, padding=1, bias=True)
        self.delta_head = nn.Conv2d(24, 3, kernel_size=3, stride=1, padding=1, bias=True)

    def forward_with_aux(self, img: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        g0 = 0.5 + self.g_scale * torch.sigmoid(self.prior(img))
        x0 = img * g0

        e1 = self.enc1_in(torch.cat([img, x0], dim=1))
        e2 = self.down1(e1)
        e3 = self.down2(e2)
        b = self.bottleneck(e3)

        d2 = self.dec2(torch.cat([F.interpolate(b, scale_factor=2.0, mode="nearest"), e3], dim=1))
        d1 = self.dec1(torch.cat([F.interpolate(d2, scale_factor=2.0, mode="nearest"), e2], dim=1))
        d0 = self.dec0(torch.cat([F.interpolate(d1, scale_factor=2.0, mode="nearest"), e1], dim=1))

        g_final = 0.5 + self.g_scale * torch.sigmoid(self.gain_head(d0))
        refined = img * g_final + self.delta_head(d0)
        out = 1.0 - F.relu(1.0 - F.relu(refined))
        return out, refined, g_final

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        out, _, _ = self.forward_with_aux(img)
        return out


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    net = KarakulakRetinexNet()
    net_fast = KarakulakRetinexNetFast()
    net_unet = KarakulakUNetRetinex()
    x = torch.rand(1, 3, 384, 512)
    y = net(x)
    y_fast = net_fast(x)
    y_unet = net_unet(x)
    print(f"KarakulakRetinexNet trainable params: {count_parameters(net):,}, out shape: {tuple(y.shape)}")
    print(f"KarakulakRetinexNetFast trainable params: {count_parameters(net_fast):,}, out shape: {tuple(y_fast.shape)}")
    print(f"KarakulakUNetRetinex trainable params: {count_parameters(net_unet):,}, out shape: {tuple(y_unet.shape)}")
