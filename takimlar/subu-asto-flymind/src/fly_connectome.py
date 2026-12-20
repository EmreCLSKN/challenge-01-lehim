"""
Drosophila Optic Lobe Connectome-Constrained Neural Network (FlyConnectomeNet).

Grounded in the biological wiring diagram of the fruit fly (Drosophila melanogaster)
visual system (FlyWire / Lappalainen et al., Nature 2024):
  Retina (R1-6, R7, R8)
    -> Lamina (L1, L2, L3, L4, L5)
    -> Medulla (ON: Mi1, Tm3, Mi4, Mi9 | OFF: Tm1, Tm2, Tm4, Tm9 | Color: Dm8, Tm5a, Tm5b)
    -> Lobula / Lobula Plate (T4a-d ON-motion, T5a-d OFF-motion, LC11 small-object, LC4 looming)
    -> LPTC (Lobula Plate Tangential Cells) & Descending Neuron (DN) Readout

Key biological constraints enforced during training:
  1. Sparse Connectome Adjacency Mask (M): Only biologically documented synaptic
     pathways between cell types are allowed to carry non-zero weights.
  2. Dale's Law / Neurotransmitter Sign Constraint (S): Presynaptic neurons remain
     strictly excitatory (+1, Cholinergic) or inhibitory (-1, GABAergic/Glutamatergic)
     via W_eff = M * S * softplus(W_raw).
  3. Biophysical Membrane Time Constants (tau): Medulla neurons integrate temporal
     signals with distinct fast vs. delayed leaky-integrator kinetics, forming
     Hassenstein-Reichardt / Barlow-Levick motion delay lines.

Edge-AI / T3 Gemstone O1 (TI AM67A 4 TOPS NPU) Compatibility:
  During export, effective masked weights are standard Conv2d kernels, and the entire
  temporal rollout uses only NPU-native ops (Conv2d, ReLU, Add, AvgPool, MatMul, Softmax).
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Biological Cell-Type Inventories (29 canonical Drosophila visual cell types)
# ---------------------------------------------------------------------------
RETINA_TYPES = ["R1_6", "R7", "R8"]
LAMINA_TYPES = ["L1", "L2", "L3", "L4", "L5"]
MEDULLA_TYPES = [
    # ON motion pathway (fast + delayed)
    "Mi1", "Tm3", "Mi4", "Mi9",
    # OFF motion pathway (fast + delayed)
    "Tm1", "Tm2", "Tm4", "Tm9",
    # Chromatic / color-opponent pathway (blue vs yellow/red)
    "Dm8", "Tm5a", "Tm5b",
]
LOBULA_TYPES = [
    # 4 cardinal ON direction-selective neurons
    "T4a", "T4b", "T4c", "T4d",
    # 4 cardinal OFF direction-selective neurons
    "T5a", "T5b", "T5c", "T5d",
    # Visual projection neurons (object & looming/evasive detection)
    "LC11", "LC4",
]

# Neurotransmitter sign per presynaptic cell type (Dale's Law):
# +1 = excitatory (ACh), -1 = inhibitory (GABA / Glutamate in fly optic lobe)
CELL_SIGNS: Dict[str, float] = {
    # Photoreceptor contrast-adapted drive onto lamina & color pathways
    "R1_6": 1.0, "R7": 1.0, "R8": 1.0,
    # Lamina (L1 drives ON pathway, L2 drives OFF pathway)
    "L1": 1.0, "L2": 1.0, "L3": 1.0, "L4": 1.0, "L5": 1.0,
    # Medulla ON (fast excitatory Mi1/Tm3 vs delayed inhibitory Mi4/Mi9 -> Hassenstein-Reichardt!)
    "Mi1": 1.0, "Tm3": 1.0, "Mi4": -1.0, "Mi9": -1.0,
    # Medulla OFF (fast excitatory Tm2/Tm4 vs delayed inhibitory Tm9)
    "Tm1": 1.0, "Tm2": 1.0, "Tm4": 1.0, "Tm9": -1.0,
    # Medulla Color
    "Dm8": -1.0, "Tm5a": 1.0, "Tm5b": 1.0,
}

# Connectome synaptic connectivity table: dst_type -> list of presynaptic src_types
RETINA_TO_LAMINA_EDGES: Dict[str, List[str]] = {
    "L1": ["R1_6"],
    "L2": ["R1_6"],
    "L3": ["R1_6"],
    "L4": ["R1_6"],  # plus lateral L2 feedback modeled in spatial receptive field
    "L5": ["R1_6"],
}

LAMINA_TO_MEDULLA_EDGES: Dict[str, List[str]] = {
    # ON pathway (driven by L1 & L3/L5)
    "Mi1": ["L1", "L5"],
    "Tm3": ["L1", "L5"],
    "Mi4": ["L1", "L3", "L5"],
    "Mi9": ["L3", "L1"],
    # OFF pathway (driven by L2, L3, L4)
    "Tm1": ["L2", "L4"],
    "Tm2": ["L2", "L4"],
    "Tm4": ["L2", "L4"],
    "Tm9": ["L3", "L2"],
    # Color pathway (driven directly by R7/R8 + lamina luminance L3 for color constancy)
    "Dm8": ["R7", "R8"],
    "Tm5a": ["R7", "R8", "L3"],
    "Tm5b": ["R7", "R8", "L3"],
}

MEDULLA_TO_LOBULA_EDGES: Dict[str, List[str]] = {
    # T4a-d receive strictly ON-pathway inputs (Mi1, Tm3, Mi4, Mi9)
    "T4a": ["Mi1", "Tm3", "Mi4", "Mi9"],
    "T4b": ["Mi1", "Tm3", "Mi4", "Mi9"],
    "T4c": ["Mi1", "Tm3", "Mi4", "Mi9"],
    "T4d": ["Mi1", "Tm3", "Mi4", "Mi9"],
    # T5a-d receive strictly OFF-pathway inputs (Tm1, Tm2, Tm4, Tm9)
    "T5a": ["Tm1", "Tm2", "Tm4", "Tm9"],
    "T5b": ["Tm1", "Tm2", "Tm4", "Tm9"],
    "T5c": ["Tm1", "Tm2", "Tm4", "Tm9"],
    "T5d": ["Tm1", "Tm2", "Tm4", "Tm9"],
    # LC11 (small target detector): integrates OFF/ON contrast + color
    "LC11": ["Tm2", "Tm4", "Tm9", "Mi1", "Dm8", "Tm5a", "Tm5b"],
    # LC4 (looming / fast-motion projection neuron): integrates motion & color
    "LC4": ["Mi1", "Tm3", "Tm1", "Tm2", "Dm8", "Tm5a", "Tm5b"],
}

# Initial membrane leak rate alpha in (0, 1):
# alpha ~ 0.85 -> fast neuron (immediate response)
# alpha ~ 0.25 -> delayed neuron (temporal memory for motion correlation!)
MEDULLA_INIT_ALPHA: Dict[str, float] = {
    "Mi1": 0.85,  # fast ON
    "Tm3": 0.80,  # fast ON
    "Mi4": 0.28,  # delayed ON (inhibitory)
    "Mi9": 0.22,  # delayed ON (inhibitory)
    "Tm1": 0.30,  # delayed OFF
    "Tm2": 0.85,  # fast OFF
    "Tm4": 0.78,  # fast OFF
    "Tm9": 0.24,  # delayed OFF (inhibitory)
    "Dm8": 0.65,  # color integrator
    "Tm5a": 0.70, # chromatic opponent
    "Tm5b": 0.70, # chromatic opponent
}


def build_connectome_masks(
    src_types: List[str],
    dst_types: List[str],
    edges: Dict[str, List[str]],
    channels_per_type: int = 2,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Build binary adjacency mask M and neurotransmitter sign matrix S
    of shape (len(dst_types)*C, len(src_types)*C, 1, 1).
    """
    out_c = len(dst_types) * channels_per_type
    in_c = len(src_types) * channels_per_type
    mask = torch.zeros((out_c, in_c, 1, 1), dtype=torch.float32)
    sign = torch.ones((out_c, in_c, 1, 1), dtype=torch.float32)

    src_index = {name: i for i, name in enumerate(src_types)}
    for j, dst_name in enumerate(dst_types):
        for src_name in edges.get(dst_name, []):
            if src_name not in src_index:
                continue
            i = src_index[src_name]
            j0, j1 = j * channels_per_type, (j + 1) * channels_per_type
            i0, i1 = i * channels_per_type, (i + 1) * channels_per_type
            mask[j0:j1, i0:i1, :, :] = 1.0
            sign[j0:j1, i0:i1, :, :] = CELL_SIGNS.get(src_name, 1.0)

    return mask, sign


class ConnectomeConv2d(nn.Module):
    """
    Retinotopic Conv2d constrained by the Drosophila connectome graph (mask M)
    and Dale's Law neurotransmitter signs (sign S).
    """

    def __init__(
        self,
        src_types: List[str],
        dst_types: List[str],
        edges: Dict[str, List[str]],
        kernel_size: int = 3,
        stride: int = 1,
        channels_per_type: int = 2,
    ):
        super().__init__()
        mask, sign = build_connectome_masks(src_types, dst_types, edges, channels_per_type)
        out_c, in_c = mask.shape[0], mask.shape[1]

        self.stride = stride
        self.padding = kernel_size // 2
        self.register_buffer("conn_mask", mask)
        self.register_buffer("dale_sign", sign)

        # Raw unconstrained synaptic strength; effective weight = mask * sign * softplus(raw)
        self.raw_weight = nn.Parameter(torch.empty(out_c, in_c, kernel_size, kernel_size))
        self.bias = nn.Parameter(torch.zeros(out_c))
        nn.init.normal_(self.raw_weight, mean=-1.4, std=0.35)

    def effective_weight(self) -> torch.Tensor:
        return self.conn_mask * self.dale_sign * F.softplus(self.raw_weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.conv2d(x, self.effective_weight(), self.bias, stride=self.stride, padding=self.padding)

    def active_synapse_ratio(self) -> float:
        return float(self.conn_mask.mean().item())


class PhotoreceptorFrontend(nn.Module):
    """
    Maps raw RGB camera input (3, 64, 64) to Drosophila photoreceptor array (R1-6, R7, R8)
    at compound-eye ommatidial resolution (16x16 grid via 4x4 ommatidial pooling).
    """

    def __init__(self, channels_per_type: int = 2):
        super().__init__()
        self.c = channels_per_type
        # Ommatidial spatial sampling (64x64 -> 16x16 compound eye hexagonal-like grid)
        self.ommatidia_pool = nn.AvgPool2d(kernel_size=4, stride=4)
        # Spectral sensitivity matrix (fixed biological priors + slight learnable calibration)
        # R1-6: broadband luminance; R7: blue-sensitive; R8: yellow/green-red opponent
        spectral_init = torch.tensor(
            [
                [0.30, 0.59, 0.11],  # R1-6 luminance
                [0.05, 0.15, 0.85],  # R7 blue/short-wavelength
                [0.55, 0.45, 0.05],  # R8 yellow/medium-long wavelength
            ],
            dtype=torch.float32,
        )
        # Expand to channels_per_type copies with slight diversity
        w = spectral_init.repeat_interleave(channels_per_type, dim=0).unsqueeze(-1).unsqueeze(-1)
        self.spectral_conv = nn.Conv2d(3, 3 * channels_per_type, kernel_size=1, bias=True)
        with torch.no_grad():
            self.spectral_conv.weight.copy_(w)
            self.spectral_conv.bias.zero_()

    def forward(self, rgb: torch.Tensor) -> torch.Tensor:
        omm = self.ommatidia_pool(rgb)
        # Retinal light adaptation: subtract scene mean DC luminance so lamina & T4/T5
        # respond selectively to moving contrast (ON/OFF edges) rather than static background.
        omm_adapted = omm - omm.mean(dim=(2, 3), keepdim=True)
        return F.relu(self.spectral_conv(omm_adapted))


class SpatialRetinotopicPool(nn.Module):
    """
    Biologically inspired LPTC (Lobula Plate Tangential Cell) spatial readout.
    Computes retinotopic center-of-mass (x, y) and pooled activity from Lobula/Medulla maps
    using purely ONNX/NPU-friendly operations (Conv2d, Softmax, Mul, Sum).
    """

    def __init__(self, in_channels: int, grid_size: int = 16):
        super().__init__()
        self.attn_conv = nn.Conv2d(in_channels, 4, kernel_size=1)
        coords = torch.linspace(0.5 / grid_size, 1.0 - 0.5 / grid_size, grid_size)
        grid_y, grid_x = torch.meshgrid(coords, coords, indexing="ij")
        self.register_buffer("grid_x", grid_x.reshape(1, 1, grid_size * grid_size))
        self.register_buffer("grid_y", grid_y.reshape(1, 1, grid_size * grid_size))

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        b, c, h, w = feat.shape
        hw = h * w
        # 4 retinotopic attention maps -> 4 (x, y) coordinates = 8 features
        logits = self.attn_conv(feat).reshape(b, 4, hw)
        weights = F.softmax(logits, dim=-1)
        ex = (weights * self.grid_x).sum(dim=-1)  # (B, 4)
        ey = (weights * self.grid_y).sum(dim=-1)  # (B, 4)

        # Global mean & max-like pooled responses (LPTC wide-field integration)
        g_mean = feat.mean(dim=(2, 3))            # (B, C)
        g_max = feat.amax(dim=(2, 3))             # (B, C)
        # Attention-weighted feature readout from the first attention map (target focus)
        focus_w = weights[:, 0:1, :]              # (B, 1, HW)
        focus_feat = torch.bmm(focus_w, feat.reshape(b, c, hw).transpose(1, 2)).squeeze(1)
        return torch.cat([ex, ey, g_mean, g_max, focus_feat], dim=-1)


class FlyConnectomeNet(nn.Module):
    """
    Full Drosophila Optic Lobe Connectome-Constrained Network.
    Input:  frames (B, T, 3, 64, 64)
    Output: dict with class_logits (B, 4), curr_pos (B, 2), future_pos_5 (B, 2), future_pos_10 (B, 2)
    """

    def __init__(self, channels_per_type: int = 2, seq_len: int = 6):
        super().__init__()
        self.c = channels_per_type
        self.seq_len = seq_len

        # 1. Retina (R1-6, R7, R8)
        self.retina = PhotoreceptorFrontend(channels_per_type=channels_per_type)

        # 2. Lamina (L1..L5)
        self.retina_to_lamina = ConnectomeConv2d(
            RETINA_TYPES, LAMINA_TYPES, RETINA_TO_LAMINA_EDGES,
            kernel_size=3, channels_per_type=channels_per_type,
        )

        # 3. Medulla (Mi1..Tm5b) receives from Lamina + direct R7/R8 retina color channels
        lamina_plus_retina = LAMINA_TYPES + RETINA_TYPES
        self.lamina_to_medulla = ConnectomeConv2d(
            lamina_plus_retina, MEDULLA_TYPES, LAMINA_TO_MEDULLA_EDGES,
            kernel_size=3, channels_per_type=channels_per_type,
        )

        # Biophysical leaky-integrator time constants per Medulla neuron type
        init_logits = []
        for name in MEDULLA_TYPES:
            a = MEDULLA_INIT_ALPHA[name]
            logit = torch.logit(torch.tensor(a, dtype=torch.float32)).item()
            init_logits.extend([logit] * channels_per_type)
        self.medulla_alpha_logit = nn.Parameter(
            torch.tensor(init_logits, dtype=torch.float32).view(1, -1, 1, 1)
        )

        # 4. Lobula & Lobula Plate (T4a-d, T5a-d, LC11, LC4)
        self.medulla_to_lobula = ConnectomeConv2d(
            MEDULLA_TYPES, LOBULA_TYPES, MEDULLA_TO_LOBULA_EDGES,
            kernel_size=3, channels_per_type=channels_per_type,
        )

        # Temporal accumulator in Lobula Plate (LPTC integration over sequence)
        lobula_ch = len(LOBULA_TYPES) * channels_per_type
        medulla_color_ch = 3 * channels_per_type  # Dm8, Tm5a, Tm5b
        self.lobula_alpha_logit = nn.Parameter(torch.full((1, lobula_ch, 1, 1), 0.5))

        # 5. LPTC Retinotopic Readout + Descending Neurons (DN)
        readout_in = lobula_ch * 2 + medulla_color_ch  # current lobula + delta lobula + color
        self.lptc_pool = SpatialRetinotopicPool(readout_in, grid_size=16)
        pooled_dim = 8 + readout_in * 3

        self.dn_trunk = nn.Sequential(
            nn.Linear(pooled_dim, 96),
            nn.ReLU(inplace=True),
            nn.Linear(96, 64),
            nn.ReLU(inplace=True),
        )
        self.head_class = nn.Linear(64, 4)
        self.head_curr = nn.Linear(64, 2)
        self.head_fut5 = nn.Linear(64, 2)
        self.head_fut10 = nn.Linear(64, 2)

    def connectome_stats(self) -> Dict[str, float]:
        r2l = self.retina_to_lamina.active_synapse_ratio()
        l2m = self.lamina_to_medulla.active_synapse_ratio()
        m2lob = self.medulla_to_lobula.active_synapse_ratio()
        total_params = sum(p.numel() for p in self.parameters())
        # Count effective non-zero connectome parameters
        nonzero_conn = (
            int(self.retina_to_lamina.conn_mask.sum().item() * 9)
            + int(self.lamina_to_medulla.conn_mask.sum().item() * 9)
            + int(self.medulla_to_lobula.conn_mask.sum().item() * 9)
        )
        return {
            "total_params": float(total_params),
            "retina_to_lamina_density": r2l,
            "lamina_to_medulla_density": l2m,
            "medulla_to_lobula_density": m2lob,
            "active_connectome_synapses": float(nonzero_conn),
        }

    def forward_features(self, frames: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Run temporal visual processing across T frames and return LPTC features + neural maps."""
        b, t_steps, _, _, _ = frames.shape
        alpha_m = torch.sigmoid(self.medulla_alpha_logit)
        alpha_l = torch.sigmoid(self.lobula_alpha_logit)

        medulla_state: torch.Tensor | None = None
        lobula_state: torch.Tensor | None = None
        prev_lobula: torch.Tensor | None = None
        last_lobula = None
        last_medulla = None

        for t in range(t_steps):
            ret = self.retina(frames[:, t])                                 # (B, 3C, 16, 16)
            lam = F.relu(self.retina_to_lamina(ret))                        # (B, 5C, 16, 16)
            med_in = torch.cat([lam, ret], dim=1)                           # (B, 8C, 16, 16)
            med_drive = F.relu(self.lamina_to_medulla(med_in))              # (B, 11C, 16, 16)

            if medulla_state is None:
                medulla_state = med_drive
            else:
                # Biophysical leaky-integrator temporal filtering (fast vs delayed neurons)
                medulla_state = (1.0 - alpha_m) * medulla_state + alpha_m * med_drive

            lob_drive = F.relu(self.medulla_to_lobula(medulla_state))       # (B, 10C, 16, 16)
            prev_lobula = lobula_state
            if lobula_state is None:
                lobula_state = lob_drive
            else:
                lobula_state = (1.0 - alpha_l) * lobula_state + alpha_l * lob_drive

            last_lobula = lob_drive
            last_medulla = medulla_state

        assert lobula_state is not None and last_lobula is not None and last_medulla is not None
        lob_delta = last_lobula - (prev_lobula if prev_lobula is not None else lobula_state)
        # Extract Medulla color channels (last 3 cell types: Dm8, Tm5a, Tm5b)
        color_ch = last_medulla[:, -3 * self.c :, :, :]
        combined_map = torch.cat([lobula_state, lob_delta, color_ch], dim=1)
        pooled = self.lptc_pool(combined_map)

        neural_maps = {
            "lobula_t4_t5": last_lobula,
            "medulla_state": last_medulla,
        }
        return pooled, neural_maps

    def forward(self, frames: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        pooled, _ = self.forward_features(frames)
        h = self.dn_trunk(pooled)
        class_logits = self.head_class(h)
        curr_pos = torch.sigmoid(self.head_curr(h))
        fut5 = torch.sigmoid(self.head_fut5(h))
        fut10 = torch.sigmoid(self.head_fut10(h))
        return class_logits, curr_pos, fut5, fut10
