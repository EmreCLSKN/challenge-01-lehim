# dosya: kodlayici.py — v1: SAM3 görüntü kodlayıcısının kart için yeniden yazımı (aynı ağırlıklar, aynı sonuç)
#
# Özgün kodda her katman görüntüyü pencerelere böler, dikkati hesaplar, geri birleştirir (katman başına 2 büyük bellek
# taşıma). Burada parçalar baştan PENCERE SIRASINA dizilir: pencereli katman [1, pencere, 576, 1024] üstünde doğrudan
# çalışır, genel katman aynı diziyi tek uzun dizi sayar. Genel katmanın konum kodu da aynı sıraya dizildiği için sonuç
# değişmez. Döner konum kodu kartta desteklenmeyen kipler yerine böl + birleştir + çarp ile yazıldı.
import torch
import torch.nn as nn

from sam3_hafif import PATCH, WINDOW, global_rope

HEADS, HEAD_DIM = 16, 64


def window_order(grid_h, grid_w):
    """Pencere sırasındaki k. parçanın ızgaradaki (satır*genişlik+sütun) numarası."""
    index = torch.arange(grid_h * grid_w).view(grid_h // WINDOW, WINDOW, grid_w // WINDOW, WINDOW)
    return index.permute(0, 2, 1, 3).reshape(-1)


def split_pairs(matrix_out_first):
    """(a0,b0,a1,b1...) düzenindeki kafa boyutunu (a0,a1..., b0,b1...) düzenine çevirir: döndürme böl+birleştir olur."""
    order = torch.arange(HEADS * HEAD_DIM).view(HEADS, HEAD_DIM // 2, 2).permute(0, 2, 1).reshape(-1)
    return matrix_out_first[order]


class Block(nn.Module):
    def __init__(self, layer, windows, cos_sin):
        super().__init__()
        self.is_global = layer.window_size == 0
        self.windows = 1 if self.is_global else windows
        self.norm1, self.norm2 = layer.layer_norm1, layer.layer_norm2
        attention = layer.attention
        self.q, self.k = nn.Linear(1024, 1024), nn.Linear(1024, 1024)
        for new, old in ((self.q, attention.q_proj), (self.k, attention.k_proj)):
            new.weight = nn.Parameter(split_pairs(old.weight.data))
            new.bias = nn.Parameter(split_pairs(old.bias.data))
        self.v, self.o = attention.v_proj, attention.o_proj
        self.fc1, self.fc2 = layer.mlp.fc1, layer.mlp.fc2
        cos, sin = cos_sin
        half = HEAD_DIM // 2
        cos, sin = cos[:, ::2], sin[:, ::2]            # çiftin iki üyesi aynı açıyı taşır
        self.register_buffer("cos", torch.cat([cos, cos], -1)[None, None])
        self.register_buffer("sin", torch.cat([-sin, sin], -1)[None, None])
        self.half, self.scale = half, HEAD_DIM ** -0.5

    def rotate(self, x):
        first, second = x[..., 0:self.half], x[..., self.half:2 * self.half]  # bitiş açık yazılır: TIDL "sonsuz" bitişi çözemiyor
        return x * self.cos + torch.cat([second, first], -1) * self.sin

    def heads(self, x, length):
        return x.reshape(self.windows, length, HEADS, HEAD_DIM).transpose(1, 2)

    def forward(self, x):                              # x: [pencere, 576, 1024]
        shape = x.shape
        length = shape[0] * shape[1] // self.windows
        y = self.norm1(x)
        q, k, v = self.rotate(self.heads(self.q(y), length)), self.rotate(self.heads(self.k(y), length)), self.heads(self.v(y), length)
        weights = torch.softmax(torch.matmul(q * self.scale, k.transpose(2, 3)), -1)
        y = torch.matmul(weights, v).transpose(1, 2).reshape(shape[0], shape[1], shape[2])
        x = x + self.o(y)
        return x + self.fc2(nn.functional.gelu(self.fc1(self.norm2(x))))


class Encoder(nn.Module):
    """görüntü [1,3,H,W] -> öznitelik [1,256,H/14,W/14]"""

    def __init__(self, light, layer_indices=None):
        super().__init__()
        backbone = light.vision_encoder.backbone
        self.grid_h, self.grid_w = light.grid_h, light.grid_w
        self.windows = self.grid_h * self.grid_w // WINDOW ** 2
        order = window_order(self.grid_h, self.grid_w)
        window_rope = backbone_rope(light)
        rope = tuple(part[order] for part in global_rope(self.grid_h, self.grid_w))
        self.patch, self.norm = backbone.embeddings.patch_embeddings.projection, backbone.layer_norm
        self.register_buffer("position", backbone.embeddings.position_embeddings.data.clone())   # [1,576,1024], her pencerede aynı
        layers = [light.full_layers[i] for i in layer_indices] if layer_indices is not None else backbone.layers
        self.blocks = nn.ModuleList(Block(l, self.windows, rope if l.window_size == 0 else window_rope) for l in layers)
        neck = light.vision_encoder.neck.fpn_layers[-1]
        self.proj1, self.proj2 = neck.proj1, neck.proj2

    def to_windows(self, x):                           # [1,1024,gh,gw] -> [pencere,576,1024]
        rows, cols = self.grid_h // WINDOW, self.grid_w // WINDOW
        x = x.reshape(1024, rows, WINDOW, cols, WINDOW).permute(1, 3, 2, 4, 0)
        return x.reshape(rows * cols, WINDOW * WINDOW, 1024)

    def to_map(self, x):
        rows, cols = self.grid_h // WINDOW, self.grid_w // WINDOW
        x = x.reshape(rows, cols, WINDOW, WINDOW, 1024).permute(4, 0, 2, 1, 3)
        return x.reshape(1, 1024, self.grid_h, self.grid_w)

    def forward(self, pixels):
        x = self.norm(self.to_windows(self.patch(pixels)) + self.position)
        for block in self.blocks:
            x = block(x)
        return self.proj2(self.proj1(self.to_map(x)))


def backbone_rope(light):
    """Pencereli katmanların konum kodu: 24x24 pencerede 0..23 (özgün değer)."""
    layer = next(l for l in light.full_layers if l.window_size > 0)
    return layer.rotary_emb.rope_embeddings_cos.float().cpu(), layer.rotary_emb.rope_embeddings_sin.float().cpu()
