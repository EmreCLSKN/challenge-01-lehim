# dosya: cozucu_bloklari.py — v1: SAM3 sorgu çözücüsünün C7x parçaları (ağırlıklar ve hesap aynı, yalnız dizilim farklı)
#
# Katman başına üç parça (parça başına tek softmax kuralı): öz dikkat (o), metin dikkati (m), görüntü dikkati + ileri besleme + kutu (g).
# 120 sorgu + 1 varlık belirteci = 121 = 11x11'lik ızgara. Sorgu ve konumu tek çıktıda alt alta gider: [1,242,256].
# Kutunun güncellenmesi, sinüs kodu ve kutuya göreli eğim ARM'da hesaplanır (glue_*): hepsi birkaç ms.
import math

import numpy as np
import torch
import torch.nn as nn

from kart_bloklari import balance, conv_from_linear

SIDE, TOKENS, WIDTH, HEADS, SIZE = 11, 121, 256, 8, 32
FLOOR = -30.0                                 # eğimin alt sınırı: e^-30 zaten sıfırdır


class QueryPart(nn.Module):
    def to_map(self, x):
        return x.transpose(1, 2).reshape(1, x.shape[2], SIDE, SIDE)

    def from_map(self, x):
        return x.reshape(1, x.shape[1], TOKENS).transpose(1, 2)

    def split(self, x):
        return x.reshape(1, HEADS, SIZE, TOKENS)

    def keep_norm(self, name, norm):
        self.eps = norm.eps
        self.register_buffer(name + "_gain", norm.weight.data[None, None].clone()), self.register_buffer(name + "_shift", norm.bias.data[None, None].clone())

    def norm(self, x, name):
        centered = x - x.mean(-1, keepdim=True)
        return centered / torch.sqrt(centered.pow(2).mean(-1, keepdim=True) + self.eps) * getattr(self, name + "_gain") + getattr(self, name + "_shift")

    def keep_scale(self, name, peak, *weights):
        scale = balance(peak, *weights)
        self.register_buffer(name, (1 / scale)[None, None].clone())
        return scale


class SelfPart(QueryPart):
    """girdi [1,121,256], kod [1,121,512] (kutuların sinüs kodu) -> [1,242,256]: yeni sorgular, konumları"""

    def __init__(self, layer, decoder, peaks):
        super().__init__()
        own, head = layer.self_attn, decoder.ref_point_head
        s1, sv = self.keep_scale("inv1", peaks["soru"], own.q_proj.weight.data, own.k_proj.weight.data), self.keep_scale("invv", peaks["girdi"], own.v_proj.weight.data)
        factor = SIZE ** -0.5
        self.q, self.k = conv_from_linear(own.q_proj.weight.data * factor, own.q_proj.bias.data * factor, scale=s1), conv_from_linear(own.k_proj.weight.data, own.k_proj.bias.data, scale=s1)
        self.v, self.o = conv_from_linear(own.v_proj.weight.data, own.v_proj.bias.data, scale=sv), conv_from_linear(own.o_proj.weight.data, own.o_proj.bias.data)
        self.place1, self.place2 = conv_from_linear(head.layer1.weight.data, head.layer1.bias.data), conv_from_linear(head.layer2.weight.data, head.layer2.bias.data)
        mask = torch.ones(1, TOKENS, 1)
        mask[:, 0] = 0                                        # varlık belirtecinin konumu yoktur
        self.register_buffer("mask", mask)
        self.keep_norm("n", layer.self_attn_layer_norm)

    def forward(self, x, code):
        place = self.from_map(self.place2(torch.relu(self.place1(self.to_map(code))))) * self.mask
        y = self.to_map((x + place) * self.inv1)
        table = torch.softmax(torch.matmul(self.split(self.k(y)).transpose(2, 3), self.split(self.q(y))), 2)
        z = torch.matmul(self.split(self.v(self.to_map(x * self.invv))), table)
        return torch.cat([self.norm(x + self.from_map(self.o(z.reshape(1, WIDTH, SIDE, SIDE))), "n"), place], 1)


class TextPart(QueryPart):
    """girdi [1,242,256], metin_k [1,8,3,32], metin_v [1,8,32,3] -> [1,242,256]"""

    def __init__(self, layer, decoder, peaks):
        super().__init__()
        cross, factor = layer.text_cross_attn, SIZE ** -0.5
        s = self.keep_scale("inv1", peaks["soru"], cross.q_proj.weight.data)
        self.q, self.o = conv_from_linear(cross.q_proj.weight.data * factor, cross.q_proj.bias.data * factor, scale=s), conv_from_linear(cross.o_proj.weight.data, cross.o_proj.bias.data)
        self.keep_norm("n", layer.text_cross_attn_layer_norm)
        self.cross = [cross]

    def text_inputs(self, text):
        shape = (1, text.shape[1], HEADS, SIZE)
        return self.cross[0].k_proj(text).view(shape).transpose(1, 2).contiguous(), self.cross[0].v_proj(text).view(shape).permute(0, 2, 3, 1).contiguous()

    def forward(self, both, text_k, text_v):
        x, place = both[:, 0:TOKENS], both[:, TOKENS:2 * TOKENS]
        q = self.split(self.q(self.to_map((x + place) * self.inv1)))
        z = torch.matmul(text_v, torch.softmax(torch.matmul(text_k, q), 2))
        return torch.cat([self.norm(x + self.from_map(self.o(z.reshape(1, WIDTH, SIDE, SIDE))), "n"), place], 1)


class VisionPart(QueryPart):
    """girdi [1,242,256], goruntu [1,T,256], egim [1,8,T,121], bir [1,8,32,dilim] (birler) -> [1,121,260]: yeni sorgular + kutu düzeltmesi

    TIDL'in 16 bit softmax'ı en çok 258/satır sayısı kadar olasılık yazabiliyor (576 satırda 0,448; ölçek 254 x satır, değiştirilemiyor). Tek yere
    bakan sorgularda tepe kesiliyor ve sonuç 17 dB'ye düşüyordu. Kesilen sütunun toplamı 1'den küçük kalır: sonuç o toplama bölünür (37 dB).
    Bölme TIDL'de yok: 1/s, ikinci derece uydurma + bir Newton adımıyla (yalnız çarpma ve toplama) bulunur."""

    def __init__(self, layer, decoder, position, peaks):
        super().__init__()
        cross, factor, head = layer.vision_cross_attn, SIZE ** -0.5, decoder.box_head
        self.length = position.shape[1]
        self.chunk = min(576, self.length // 2)               # tablo hep dilimli kullanılır: dilimsiz hâlinde toplam düzeltmesi kartta işlemedi
        sums = np.linspace(0.95 * min(1.0, 258 / self.length), 1.01, 4000)
        basis = np.stack([np.ones_like(sums), sums, sums * sums], 1)
        for name, value in zip(("r0", "r1", "r2"), np.linalg.lstsq(basis * sums[:, None], np.ones_like(sums), rcond=None)[0]):
            self.register_buffer(name, torch.full((1, 1, 1, TOKENS), float(value)))
        self.register_buffer("two", torch.full((1, 1, 1, TOKENS), 2.0)), self.register_buffer("minus", torch.full((1, 1, 1, TOKENS), -1.0))
        s, sk = self.keep_scale("inv1", peaks["soru"], cross.q_proj.weight.data), self.keep_scale("invk", peaks["anahtar"], cross.k_proj.weight.data)
        sv, sm = self.keep_scale("invv", peaks["goruntu"], cross.v_proj.weight.data), self.keep_scale("invm", peaks["ara"], layer.mlp.fc1.weight.data)
        self.register_buffer("place", position.clone())
        self.q, self.k = conv_from_linear(cross.q_proj.weight.data * factor, cross.q_proj.bias.data * factor, scale=s), conv_from_linear(cross.k_proj.weight.data, cross.k_proj.bias.data, scale=sk)
        self.v, self.o = conv_from_linear(cross.v_proj.weight.data, cross.v_proj.bias.data, scale=sv), conv_from_linear(cross.o_proj.weight.data, cross.o_proj.bias.data)
        self.up, self.down = conv_from_linear(layer.mlp.fc1.weight.data, layer.mlp.fc1.bias.data, scale=sm), conv_from_linear(layer.mlp.fc2.weight.data, layer.mlp.fc2.bias.data)
        self.box1, self.box2, self.box3 = (conv_from_linear(part.weight.data, part.bias.data) for part in (head.layer1, head.layer2, head.layer3))
        self.keep_norm("n1", layer.vision_cross_attn_layer_norm), self.keep_norm("n2", layer.mlp_layer_norm), self.keep_norm("n3", decoder.output_layer_norm)

    def forward(self, both, vision, slope, ones):
        x, place = both[:, 0:TOKENS], both[:, TOKENS:2 * TOKENS]
        q = self.split(self.q(self.to_map((x + place) * self.inv1)))
        grid = lambda tensor: tensor.transpose(1, 2).reshape(1, WIDTH, self.length // 24, 24)
        k = self.k(grid((vision + self.place) * self.invk)).reshape(1, HEADS, SIZE, self.length).transpose(2, 3)
        v = self.v(grid(vision * self.invv)).reshape(1, HEADS, SIZE, self.length)
        starts = range(0, self.length, self.chunk)
        table = torch.cat([torch.matmul(k[:, :, s:s + self.chunk], q) for s in starts], 2)
        table, z, total = torch.softmax(table + slope, 2), None, None
        for s in starts:
            piece = table[:, :, s:s + self.chunk]
            part, count = torch.matmul(v[..., s:s + self.chunk], piece), torch.matmul(ones, piece)
            z, total = (part, count) if z is None else (z + part, total + count)
        guess = (total * self.r2 + self.r1) * total + self.r0                      # 1/toplam'ın ilk kestirimi
        z = z * (guess * (total * guess * self.minus + self.two))                  # Newton adımı: hata karesine iner (TIDL'de 2 - x yazılamıyor)
        x = self.norm(x + self.from_map(self.o(z.reshape(1, WIDTH, SIDE, SIDE))), "n1")
        x = self.norm(x + self.from_map(self.down(torch.relu(self.up(self.to_map(x * self.invm))))), "n2")
        box = self.from_map(self.box3(torch.relu(self.box2(torch.relu(self.box1(self.to_map(self.norm(x, "n3"))))))))
        return torch.cat([x, box], 2)


# ---- ARM tarafı (numpy başvuru; kartta aynısı c7x_zincir.c'dedir) ----

def glue_constants(decoder, grid):
    """Kutuya göreli eğimin küçük ağları ve hücre yerleri"""
    place = lambda count: (np.arange(count, dtype=np.float32) + 0.5) / count - 0.5 / 72
    weights = {}
    for axis, net in (("x", decoder.box_rpb_embed_x), ("y", decoder.box_rpb_embed_y)):
        for number, layer in ((1, net.layer1), (2, net.layer2)):
            weights[f"{axis}{number}_agirlik"], weights[f"{axis}{number}_sapma"] = layer.weight.data.float().cpu().numpy(), layer.bias.data.float().cpu().numpy()
    return {**weights, "yer_y": place(grid[0]), "yer_x": place(grid[1])}


def glue_box(boxes, delta):
    """boxes [Q,4] (cxcywh, 0-1), delta [Q,4] -> yeni kutular"""
    boxes = np.clip(boxes, 0, 1)
    value = delta + np.log(np.maximum(boxes, 1e-3) / np.maximum(1 - boxes, 1e-3))
    return (1 / (1 + np.exp(-value))).astype(np.float32)


def glue_code(boxes):
    """Kutuların sinüs kodu: [1,121,512], ilk satır (varlık belirteci) sıfır"""
    scale = 2 * math.pi / 10000 ** (np.arange(64, dtype=np.float32) / 64)
    angles = boxes[:, [1, 0, 2, 3], None] * scale                 # sıra: y, x, w, h
    code = np.stack([np.sin(angles), np.cos(angles)], -1).reshape(len(boxes), 512)
    return np.concatenate([np.zeros((1, 512), np.float32), code.astype(np.float32)])[None]


def glue_slope(boxes, constants):
    """Kutuya göreli eğim: [1,8,T,121], ilk sütun sıfır. Her sorgu ve kafada en büyük değer 0'a çekilir (softmax sabit kaymadan etkilenmez) ve alt
    uç kesilir: aralık 250'den 30'a iner, 16 bit hassas kalır. Yoksa eğimi büyük sorgular bozuluyor (kartta 17 dB)."""
    half, parts = boxes[:, 2:] / 2, []
    edges = np.concatenate([boxes[:, :2] - half, boxes[:, :2] + half], 1)
    for axis, columns in (("y", (1, 3)), ("x", (0, 2))):
        gap = 8 * (constants["yer_" + axis][None, :, None] - edges[:, None, columns])
        gap = np.sign(gap) * np.log2(np.abs(gap) + 1) / 3
        hidden = np.maximum(gap @ constants[axis + "1_agirlik"].T + constants[axis + "1_sapma"], 0)
        parts.append(hidden @ constants[axis + "2_agirlik"].T + constants[axis + "2_sapma"])         # [Q, yer, 8]
    parts = [part - part.max(1, keepdims=True) for part in parts]
    table = np.maximum(parts[0][:, :, None] + parts[1][:, None], FLOOR).reshape(len(boxes), -1, HEADS).transpose(2, 1, 0)
    return np.concatenate([np.zeros((HEADS, table.shape[1], 1), np.float32), table.astype(np.float32)], 2)[None]


def final_constants(light):
    """Son skor tek vektör çarpımına iner: skor = normlu_sorgu . yon + pay (istem başına)"""
    decoder, scoring, text = light.detr_decoder, light.dot_product_scoring, light.text_features
    pooled = scoring.text_mlp_out_norm(scoring.text_mlp(text) + text).mean(1)
    words = scoring.text_proj(pooled) * scoring.scale
    result = {"yon": words @ scoring.query_proj.weight, "pay": words @ scoring.query_proj.bias, "kazanc": decoder.output_layer_norm.weight, "kayma": decoder.output_layer_norm.bias,
              "varlik_kazanc": decoder.presence_layer_norm.weight, "varlik_kayma": decoder.presence_layer_norm.bias}
    for number, layer in enumerate((decoder.presence_head.layer1, decoder.presence_head.layer2, decoder.presence_head.layer3)):
        result[f"varlik{number}_agirlik"], result[f"varlik{number}_sapma"] = layer.weight, layer.bias
    return {name: value.detach().float().cpu().numpy() for name, value in result.items()}


def final_scores(states, constants):
    """states [2,121,256] (son katmanın sorguları) -> skor [2,120]"""
    normal = lambda x: (x - x.mean(-1, keepdims=True)) / np.sqrt(x.var(-1, keepdims=True) + 1e-5)
    queries = normal(states[:, 1:]) * constants["kazanc"] + constants["kayma"]
    logits = np.clip(np.einsum("pqd,pd->pq", queries, constants["yon"]) + constants["pay"][:, None], -12, 12)
    token = normal(states[:, 0]) * constants["varlik_kazanc"] + constants["varlik_kayma"]
    for number in range(3):
        token = token @ constants[f"varlik{number}_agirlik"].T + constants[f"varlik{number}_sapma"]
        token = np.maximum(token, 0) if number < 2 else np.clip(token, -10, 10)
    return 1 / (1 + np.exp(-logits)) / (1 + np.exp(-token))
