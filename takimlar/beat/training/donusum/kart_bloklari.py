# dosya: kart_bloklari.py — v6 (kartta ölçülen yavaş evrişimler hızlandırıldı: widen, v'nin sonra hesaplanması): SAM3 katmanlarının C7x/MMA hızlandırıcısı için birebir eşdeğer, hızlı yazımı
#
# TI benzeticisinde ölçülen (336x336'lık bir pencere, tek katmanın ileri beslemeli bloğu):
#   özgün MatMul 1024x4736: 61 ms | ikiye bölünmüş MatMul: 26 ms | ikiye bölünmüş 1x1 evrişim: 10 ms
# Üç eşdeğer dönüşüm kullanılır (ağırlıklar değişmez, sonuç aynıdır):
#   1. Doğrusal katman -> 1x1 evrişim (MMA evrişimde çok daha verimli).
#   2. 4736'lık ara katman ikiye bölünür (ağırlık bloğu çekirdeğin belleğine sığar).
#   3. LayerNorm'un ölçek ve kaydırması kendinden sonraki doğrusal katmanın içine çarpılır.
import numpy as np
import torch
import torch.nn as nn
from scipy.optimize import minimize
from scipy.special import erf

HEADS, HEAD_DIM, WIDTH = 16, 64, 1024


def conv_from_linear(weight, bias, norm=None, scale=None):
    """Doğrusal katman (ve varsa önündeki normun ölçeği) -> 1x1 evrişim. scale: girdi kanalları 1/scale ile çarpılmış gelir."""
    if norm is not None:
        bias = (bias if bias is not None else 0) + weight @ norm.bias.data
        weight = weight * norm.weight.data[None]
    if scale is not None:
        weight = weight * scale[None]
    conv = nn.Conv2d(weight.shape[1], weight.shape[0], 1, bias=bias is not None)
    conv.weight = nn.Parameter(weight[:, :, None, None].clone())
    if bias is not None:
        conv.bias = nn.Parameter(bias.clone())
    return conv


class CardBlock(nn.Module):
    """x: [1, uzunluk, 1024] (parçalar pencere sırasında). Pencereli katmanda dikkat 576'lık gruplarda hesaplanır."""

    def __init__(self, block, tokens, parts=2, scales=None):
        """scales: (dikkat öncesi, ileri besleme öncesi) kanal ölçekleri. Norm çıkışında birkaç kanal ötekilerin 25 katı;
        ölçeklenmeden 8 bite sığmıyor. Norm çıkışı 1/ölçek ile, sonraki evrişimin ağırlığı ölçekle çarpılır: sonuç aynı."""
        super().__init__()
        self.square = False
        self.register_buffer("ones", torch.ones(1, 1, WIDTH))
        s1, s2 = scales if scales is not None else (torch.ones(WIDTH), torch.ones(WIDTH))
        self.register_buffer("inv1", (1 / s1)[None, None]), self.register_buffer("inv2", (1 / s2)[None, None])
        self.tokens = tokens
        self.groups = 1 if block.is_global else tokens // 576
        self.length = tokens // self.groups
        # q ve k AYRI evrişim olmalı: tek evrişimde üretip kanal ekseninde bölünce TIDL ikinci dilimin başlangıcını yok
        # sayıyor, k yerine q geliyor (hata vermeden)
        self.q = conv_from_linear(block.q.weight.data * block.scale, block.q.bias.data * block.scale, block.norm1, s1)
        self.k = conv_from_linear(block.k.weight.data, block.k.bias.data, block.norm1, s1)
        self.v = conv_from_linear(block.v.weight.data, block.v.bias.data, block.norm1, s1)
        self.o = conv_from_linear(block.o.weight.data, block.o.bias.data)
        # Pencereli katmanın konum kodu her pencerede aynıdır: bütün uzunluğa döşenir
        repeat = tokens // block.cos.shape[2]
        self.register_buffer("cos", block.cos.repeat(1, 1, repeat, 1)), self.register_buffer("sin", block.sin.repeat(1, 1, repeat, 1))
        size = block.fc1.out_features // parts
        self.up = nn.ModuleList(conv_from_linear(block.fc1.weight.data[i * size:(i + 1) * size],
                                                 block.fc1.bias.data[i * size:(i + 1) * size], block.norm2, s2) for i in range(parts))
        self.down = nn.ModuleList(conv_from_linear(block.fc2.weight.data[:, i * size:(i + 1) * size],
                                                   block.fc2.bias.data if i == 0 else None) for i in range(parts))

    def to_map(self, x):
        return x.transpose(1, 2).reshape(1, WIDTH, self.tokens // 24, 24)

    def from_map(self, x):
        return x.reshape(1, WIDTH, self.tokens).transpose(1, 2)

    def norm(self, x):
        """Ölçeksiz LayerNorm açık yazılır: hazır LayerNormalization düğümünde TIDL, ölçek için 1024x1024 çarpım ekliyor."""
        centered = x - x.mean(-1, keepdim=True)
        return centered / torch.sqrt((centered * centered if self.square else centered.pow(2)).mean(-1, keepdim=True) + 1e-6)

    def heads(self, x):
        """[1,1024,T/24,24] -> [1,16,T,64]. İlk boyut HEP 1 kalır: [16,64,grup,576] devriğini TIDL sessizce yanlış diziyor
        (hata vermez; Q*K sonucu -0.4 dB çıkmıştı). Pencereler ayrıca dilimlenir."""
        return x.reshape(1, HEADS, HEAD_DIM, self.tokens).transpose(2, 3)

    def rotate(self, x):
        half = HEAD_DIM // 2
        first, second = x[..., 0:half], x[..., half:HEAD_DIM]
        return x * self.cos + torch.cat([second, first], -1) * self.sin

    def forward(self, x):
        y = self.to_map(self.norm(x) * self.inv1)
        q, k = self.rotate(self.heads(self.q(y))), self.rotate(self.heads(self.k(y)))
        v = self.heads(self.v(y))
        pieces = []
        if self.tokens == 576:                         # tek pencere: dilim yok
            pieces.append(torch.matmul(torch.softmax(torch.matmul(q, k.transpose(2, 3)), -1), v))
        for start in range(0, self.tokens if self.tokens > 576 else 0, 576):   # sorgular 576'lık dilimler hâlinde
            part = q[:, :, start:start + 576]
            if self.groups > 1:                        # pencereli katman: yalnız kendi penceresine bakar
                keys, values = k[:, :, start:start + 576], v[:, :, start:start + 576]
            else:                                      # genel katman: bütün görüntüye bakar
                keys, values = k, v
            pieces.append(torch.matmul(torch.softmax(torch.matmul(part, keys.transpose(2, 3)), -1), values))
        y = torch.cat(pieces, 2) if len(pieces) > 1 else pieces[0]
        x = x + self.from_map(self.o(y.transpose(2, 3).reshape(1, WIDTH, self.tokens // 24, 24)))
        y = self.to_map(self.norm(x) * self.inv2)
        total = None
        for up, down in zip(self.up, self.down):
            part = down(nn.functional.gelu(up(y)))
            total = part if total is None else total + part
        return x + self.from_map(total)


class Chunk(nn.Module):
    """Ardışık katmanlardan oluşan, ayrı derlenen parça. İlk parça görüntüyü alır, sonuncu 256 kanallı haritayı verir."""

    def __init__(self, encoder, start, stop):
        super().__init__()
        tokens = encoder.grid_h * encoder.grid_w
        self.encoder, self.tokens = [encoder], tokens      # liste: alt modül olarak kaydedilmesin
        self.first, self.last = start == 0, stop == len(encoder.blocks)
        if self.first:
            self.patch, self.norm = encoder.patch, encoder.norm
            self.register_buffer("position", encoder.position.repeat(1, tokens // 576, 1))
        self.blocks = nn.ModuleList(CardBlock(b, tokens) for b in list(encoder.blocks)[start:stop])
        if self.last:
            self.proj1, self.proj2 = encoder.proj1, encoder.proj2

    def forward(self, x):
        if self.first:
            x = self.norm(self.encoder[0].to_windows(self.patch(x)).reshape(1, self.tokens, WIDTH) + self.position)
        for block in self.blocks:
            x = block(x)
        if self.last:
            x = self.proj2(self.proj1(self.encoder[0].to_map(x)))
        return x


def sixteen_bit_names(graph):
    """16 bit tutulacak ara değerlerin adları: ana akış, normlar ve akışa eklenen sonuçlar. 8 bit bölge, kanal ölçekli
    norm çıkışından başlar ve 'o' / 'down' evrişimlerinin girişinde biter (GPU benzetiminde kayıpsız bulunan bölüşüm)."""
    narrow, wide = set(), []
    for node in graph.node:
        scaled = node.op_type == "Mul" and any(".inv" in name or "inv1" in name or "inv2" in name for name in node.input)
        closing = node.op_type == "Conv" and ("/o/" in node.name or "/down" in node.name)
        if scaled or (not closing and any(name in narrow for name in node.input)):
            narrow.update(node.output)
        else:
            wide.extend(node.output)
    return wide


class GlobalPart(CardBlock):
    """Genel dikkatli katman, 576 sorguluk dilimle. Girdiler: xq [1,576,1024] (işlenecek pencere), x [1,T,1024] (bütün
    parçalar), cosq/sinq [1,1,576,64] (o pencerenin konum kodu). Aynı parça T/576 kez çalıştırılır: ağırlık tek kopya kalır,
    2304x2304'lük dikkat tablosu hiç oluşmaz (TIDL 576x2304'ü bile tek çarpımda kabul etmiyor; 576x576 parçalar kullanılır)."""

    query = 576      # gerçek kartta 576 sorgu C7x'in 64 MB'lık belleğine sığmadı; kart parçaları 288 kullanır

    def forward(self, xq, x, cosq, sinq):
        half = HEAD_DIM // 2
        y = self.norm(x) * self.inv1
        yq = (self.norm(xq) * self.inv1).transpose(1, 2).reshape(1, WIDTH, self.query // 24, 24)
        y = self.to_map(y)
        q = self.q(yq).reshape(1, HEADS, HEAD_DIM, self.query).transpose(2, 3)
        q = q * cosq + torch.cat([q[..., half:HEAD_DIM], q[..., 0:half]], -1) * sinq
        k, v = self.rotate(self.heads(self.k(y))), self.heads(self.v(y))
        starts = range(0, self.tokens, 576)
        table = torch.cat([torch.matmul(q, k[:, :, s:s + 576].transpose(2, 3)) for s in starts], -1)
        table = torch.softmax(table, -1)
        z = None
        for s in starts:
            part = torch.matmul(table[..., s:s + 576], v[:, :, s:s + 576])
            z = part if z is None else z + part
        xq = xq + self.o(z.transpose(2, 3).reshape(1, WIDTH, self.query // 24, 24)).reshape(1, WIDTH, self.query).transpose(1, 2)
        y = (self.norm(xq) * self.inv2).transpose(1, 2).reshape(1, WIDTH, self.query // 24, 24)
        total = None
        for up, down in zip(self.up, self.down):
            part = down(nn.functional.gelu(up(y)))
            total = part if total is None else total + part
        return xq + total.reshape(1, WIDTH, self.query).transpose(1, 2)


def stream_names(graph, inputs=("girdi",)):
    """16 bit tutulacaklar: ana akışa ekleme yapan toplamlar ve norm çıkışları (gerisini TIDL kendiliğinden uyarlar)."""
    wide = sixteen_bit_names(graph)
    stream, names = set(inputs), []
    for node in graph.node:
        if node.op_type == "Add" and any(name in stream for name in node.input) and node.output[0] in wide:
            stream.add(node.output[0])
            names.append(node.output[0])
        elif node.op_type == "Div" and node.output[0] in wide:
            names.append(node.output[0])
    return names


def fit_hardswish(values):
    """GELU(x) ~ a*HardSwish(s*x + c) + e : s ve c aranır, a ve e en küçük karelerle bulunur. values: gerçek ara değerler."""
    target = values * 0.5 * (1 + erf(values / 2 ** 0.5))

    def solve(theta):
        moved = theta[0] * values + theta[1]
        matrix = np.stack([moved * np.clip(moved / 6 + 0.5, 0, 1), np.ones_like(values)], 1)
        weights = np.linalg.lstsq(matrix, target, rcond=None)[0]
        return float(((matrix @ weights - target) ** 2).mean()), weights
    best = min((minimize(lambda theta: solve(theta)[0], [s, c], method="Nelder-Mead") for s in (1.5, 2.2) for c in (0.0, 0.5)), key=lambda found: found.fun)
    (s, c), (a, e) = best.x, solve(best.x)[1]
    return float(s), float(c), float(a), float(e), 10 * np.log10(float((target ** 2).mean()) / best.fun)


def widen(x, ones):
    """8 bitlik evrişim çıktısını 16 bitlik ana akışa hazırlar: birlerle çarpım, sonucu değiştirmez. Araya girmezse TIDL evrişimin
    kendisini 16 bit çıkışlı yapıyor; kartta 16,5 ms yerine ~5 ms. Çarpımın adı 16 bit listesine eklenir (bkz. widened_names)."""
    return x * ones


def widened_names(graph):
    return [node.output[0] for node in graph.node if node.op_type == "Mul" and any(name.endswith("ones") for name in node.input)]


class CardFeedForward(CardBlock):
    """Kartta çalışan ileri besleme. TIDL 11.0.0 gerçek kartta 8 bit GELU'yu hiç kuramıyor ("algInit failed with status = 6"),
    16 bit GELU'lu parçalar da çalışırken donuyor (benzetim ikisini de göstermiyor). 8 bit HardSwish sorunsuz çalışıyor; GELU'ya
    uydurulan dört sayı (s, c, a, e) komşu evrişimlerin ağırlığına katılır, yani ek işlem yoktur. Ağırlıklar eğitilmez."""
    activation = staticmethod(nn.functional.gelu)

    def feed_forward(self, x):
        y = self.to_map(self.norm(x) * self.inv2)
        total = None
        for up, down in zip(self.up, self.down):
            part = down(self.activation(up(y)))
            total = part if total is None else total + part
        return total

    def use_hardswish(self, samples):
        """samples: parçanın gerçek girdileri. Her yarı için uydurmanın dB'sini döndürür."""
        seen, quality = [[] for _ in self.up], []
        hooks = [up.register_forward_hook(lambda _, __, out, store=store: store.append(out.flatten())) for up, store in zip(self.up, seen)]
        with torch.no_grad():
            for sample in samples:
                self(*sample)
        for hook in hooks:
            hook.remove()
        for up, down, store in zip(self.up, self.down, seen):
            values = torch.cat(store).numpy().astype(np.float64)
            s, c, a, e, fitted = fit_hardswish(np.random.default_rng(0).choice(values, 40000))
            shift = e * down.weight.data.sum((1, 2, 3))
            up.weight.data *= s
            up.bias.data = up.bias.data * s + c
            down.weight.data *= a
            down.bias = nn.Parameter((down.bias.data if down.bias is not None else 0) + shift)
            quality.append(round(fitted, 1))
        self.activation = nn.functional.hardswish
        return quality


class WindowPart(CardFeedForward):
    """GERÇEK KARTTA çalışan pencereli katman: tek pencere [1,576,1024], softmax DİKEY eksende.
    TIDL 11.0.0'ın yatay eksenli softmax'ı kartta C7x'i donduruyor (benzetim göstermiyor). K*Q^T alınıp softmax anahtarlar
    boyunca (dikey) hesaplanınca donmuyor; V^T*P zaten sonraki adımın istediği devrik çıktıdır. Hesap birebir aynıdır."""

    def forward(self, x):
        y = self.to_map(self.norm(x) * self.inv1)
        q, k = self.rotate(self.heads(self.q(y))), self.rotate(self.heads(self.k(y)))
        table = torch.softmax(torch.matmul(k, q.transpose(2, 3)), 2)                       # [anahtar, sorgu]
        # v bilerek en sona bırakıldı: erken hesaplanınca çıktısı yavaş belleğe (DDR) yazılıyor
        flipped = self.v(y).reshape(1, HEADS, HEAD_DIM, self.tokens)                      # V^T
        x = x + widen(self.from_map(self.o(torch.matmul(flipped, table).reshape(1, WIDTH, self.tokens // 24, 24))), self.ones)
        return x + self.from_map(self.feed_forward(x))


class GlobalAttentionPart(GlobalPart):
    """GERÇEK KARTTA çalışan genel katmanın DİKKAT kısmı (ileri besleme ayrı: FeedForwardPart). Softmax dikey eksende (nedeni WindowPart'ta).
    Sorgu baştan sona devrik durur: cosq/sinq de devrik gelir, [1,16,64,sorgu]. Sorguyu sonradan devirmek olmuyor, çünkü
    TIDL birden çok çarpımın kullandığı Transpose'u içeri alamıyor ("Network Optimization failed", TI kaydı TIDL-7927)."""

    def forward(self, xq, x, cosq, sinq):
        half = HEAD_DIM // 2
        yq = (self.norm(xq) * self.inv1).transpose(1, 2).reshape(1, WIDTH, self.query // 24, 24)
        y = self.to_map(self.norm(x) * self.inv1)
        q = self.q(yq).reshape(1, HEADS, HEAD_DIM, self.query)                              # Q^T
        q = q * cosq + torch.cat([q[:, :, half:HEAD_DIM], q[:, :, 0:half]], 2) * sinq
        k = self.rotate(self.heads(self.k(y)))
        starts = range(0, self.tokens, 576)
        table = torch.softmax(torch.cat([torch.matmul(k[:, :, s:s + 576], q) for s in starts], 2), 2)
        flipped = self.v(y).reshape(1, HEADS, HEAD_DIM, self.tokens)                      # sona bırakıldı (nedeni WindowPart'ta)
        z = None
        for s in starts:
            part = torch.matmul(flipped[..., s:s + 576], table[:, :, s:s + 576])
            z = part if z is None else z + part
        return xq + widen(self.o(z.reshape(1, WIDTH, self.query // 24, 24)).reshape(1, WIDTH, self.query).transpose(1, 2), self.ones)


class GlobalAttentionRepaired(GlobalAttentionPart):
    """1152 anahtarlı genel dikkat. 8 bit softmax dağınık olasılıkları sıfırlıyor (adım 1/255), 16 bit softmax ise 258/1152 = 0,224'ün üstünü
    kesiyor (ölçek 254 x satır). 16 bit alınıp sonuç sütun toplamına bölünür; bölme yerine uydurma + iki Newton adımı (bkz. cozucu_bloklari.py).
    birler [1,16,64,576]: kalibrasyonda küçültülür ki 1/toplam'ın aralığı doğru ölçülsün."""

    def prepare(self):
        sums = np.linspace(0.95 * min(1.0, 258 / self.tokens), 1.01, 4000)
        basis = np.stack([np.ones_like(sums), sums, sums * sums], 1)
        fitted = np.linalg.lstsq(basis * sums[:, None], np.ones_like(sums), rcond=None)[0]
        for name, value in zip(("r0", "r1", "r2", "two", "minus"), (*fitted, 2.0, -1.0)):
            self.register_buffer(name, torch.full((1, 1, 1, self.query), float(value)))
        return self

    def forward(self, xq, x, cosq, sinq, ones):
        half = HEAD_DIM // 2
        yq = (self.norm(xq) * self.inv1).transpose(1, 2).reshape(1, WIDTH, self.query // 24, 24)
        y = self.to_map(self.norm(x) * self.inv1)
        q = self.q(yq).reshape(1, HEADS, HEAD_DIM, self.query)
        q = q * cosq + torch.cat([q[:, :, half:HEAD_DIM], q[:, :, 0:half]], 2) * sinq
        k = self.rotate(self.heads(self.k(y)))
        starts = range(0, self.tokens, 576)
        table = torch.softmax(torch.cat([torch.matmul(k[:, :, s:s + 576], q) for s in starts], 2), 2)
        flipped, z, total = self.v(y).reshape(1, HEADS, HEAD_DIM, self.tokens), None, None
        for s in starts:
            piece = table[:, :, s:s + 576]
            part, count = torch.matmul(flipped[..., s:s + 576], piece), torch.matmul(ones, piece)
            z, total = (part, count) if z is None else (z + part, total + count)
        guess = (total * self.r2 + self.r1) * total + self.r0
        for _ in range(2):
            guess = guess * (total * guess * self.minus + self.two)
        z = z * guess
        return xq + widen(self.o(z.reshape(1, WIDTH, self.query // 24, 24)).reshape(1, WIDTH, self.query).transpose(1, 2), self.ones)


def repaired_names(graph):
    """Softmax'tan 'o' evrişimine kadar her şey 16 bit olmalı"""
    reached, names = {node.output[0] for node in graph.node if node.op_type == "Softmax"}, []
    for node in graph.node:
        if node.op_type == "Softmax" or (node.op_type != "Conv" and any(name in reached for name in node.input)):
            reached.add(node.output[0])
            names.append(node.output[0])
    return names


class FeedForwardPart(CardFeedForward):
    """Genel katmanın ileri besleme kısmı, 576 parçalık dilimlerle. Dikkatle aynı parçada olamıyor: dikkat belleğe ancak 288
    sorguyla sığıyor, 2368 kanallı evrişim ise 288 parçalık ızgaralarda (12x24, 24x12, 16x18) kartta donuyor, 24x24'te çalışıyor."""

    def forward(self, x):
        return x + self.from_map(self.feed_forward(x))


def balance(activation_peak, *weights):
    """Kanal ölçeği (SmoothQuant): büyük kanallar küçültülür, karşılığı ağırlığa çarpılır; sonuç değişmez, 8 bite sığar."""
    weight_peak = torch.cat(weights).abs().amax(0).clamp(min=1e-5)
    scale = torch.sqrt(activation_peak.clamp(min=1e-4) / weight_peak)
    return scale / scale.mean()


class DetrPart(nn.Module):
    """Çözücünün DETR kodlayıcısından bir katmanın (256 kanal, 8 kafa, ReLU) ortak hazırlığı; 576 sorguluk dilimle çalışır.
    Katman kartta İKİ parçadır (DetrSelfPart, DetrCrossPart): aynı parçada iki softmax olunca C7x donuyor, ayrı ayrı çalışıyor.
    Softmax'lar dikey eksende, ızgaralar 24 genişliğinde (bkz. WindowPart, FeedForwardPart)."""
    query, heads, size, width = 576, 8, 32, 256

    def __init__(self, layer, position, peaks):
        """position: [1,T,256]. peaks: kanal başına en büyük değerler {"konumlu", "n1", "n2", "n3"} (normların ölçeksiz çıkışı)."""
        super().__init__()
        own, cross, first = layer.self_attn, layer.cross_attn, layer.layer_norm1
        self.eps, self.tokens = first.eps, position.shape[1]
        folded = {"v": own.v_proj.weight.data * first.weight.data, "q2": cross.q_proj.weight.data * layer.layer_norm2.weight.data,
                  "up": layer.mlp.fc1.weight.data * layer.layer_norm3.weight.data}
        s1 = balance(peaks["konumlu"], own.q_proj.weight.data, own.k_proj.weight.data)
        sv, s2, s3 = balance(peaks["n1"], folded["v"]), balance(peaks["n2"], folded["q2"]), balance(peaks["n3"], folded["up"])
        for name, value in (("gain", first.weight.data / s1), ("invv", 1 / sv), ("inv2", 1 / s2), ("inv3", 1 / s3)):
            self.register_buffer(name, value[None, None].clone())
        self.register_buffer("place", (first.bias.data + position) / s1)
        factor = self.size ** -0.5
        self.q = conv_from_linear(own.q_proj.weight.data * factor, own.q_proj.bias.data * factor, scale=s1)
        self.k = conv_from_linear(own.k_proj.weight.data, own.k_proj.bias.data, scale=s1)
        self.v = conv_from_linear(own.v_proj.weight.data, own.v_proj.bias.data, first, sv)
        self.o = conv_from_linear(own.o_proj.weight.data, own.o_proj.bias.data)
        self.q2 = conv_from_linear(cross.q_proj.weight.data * factor, cross.q_proj.bias.data * factor, layer.layer_norm2, s2)
        self.o2 = conv_from_linear(cross.o_proj.weight.data, cross.o_proj.bias.data)
        self.up = conv_from_linear(layer.mlp.fc1.weight.data, layer.mlp.fc1.bias.data, layer.layer_norm3, s3)
        self.down = conv_from_linear(layer.mlp.fc2.weight.data, layer.mlp.fc2.bias.data)
        self.cross = [cross]

    def position_input(self, start):
        return self.place[:, start:start + self.query].contiguous()

    def text_inputs(self, text):
        """text: [1,3,256] -> metin_k, metin_v (devrik)"""
        shape = (1, text.shape[1], self.heads, self.size)
        return self.cross[0].k_proj(text).view(shape).transpose(1, 2).contiguous(), self.cross[0].v_proj(text).view(shape).permute(0, 2, 3, 1).contiguous()

    def norm(self, x):
        centered = x - x.mean(-1, keepdim=True)
        return centered / torch.sqrt(centered.pow(2).mean(-1, keepdim=True) + self.eps)

    def to_map(self, x):
        return x.transpose(1, 2).reshape(1, self.width, x.shape[1] // 24, 24)

    def split(self, x):
        """evrişim çıktısı -> [1,8,32,T]: kafalara ayrılmış ve zaten devrik"""
        return x.reshape(1, self.heads, self.size, x.shape[2] * 24)

    def merge(self, conv, z):
        return conv(z.reshape(1, self.width, self.query // 24, 24)).reshape(1, self.width, self.query).transpose(1, 2)


class DetrSelfPart(DetrPart):
    """Görüntünün kendine dikkati. sorgu [1,576,256], girdi [1,T,256], konum [1,576,256] (position_input ile hazırlanır)."""

    def forward(self, xq, x, place):
        plain = self.norm(x)
        q = self.split(self.q(self.to_map(self.norm(xq) * self.gain + place)))
        k = self.split(self.k(self.to_map(plain * self.gain + self.place))).transpose(2, 3)
        v = self.split(self.v(self.to_map(plain * self.invv)))
        starts = range(0, self.tokens, 576)
        table = torch.softmax(torch.cat([torch.matmul(k[:, :, s:s + 576], q) for s in starts], 2), 2)
        z = None
        for s in starts:
            part = torch.matmul(v[..., s:s + 576], table[:, :, s:s + 576])
            z = part if z is None else z + part
        return xq + self.merge(self.o, z)


class DetrCrossPart(DetrPart):
    """Metne dikkat + ileri besleme. girdi [1,576,256], metin_k [1,8,3,32], metin_v [1,8,32,3] (text_inputs ile hazırlanır)."""

    def forward(self, xq, text_k, text_v):
        q = self.split(self.q2(self.to_map(self.norm(xq) * self.inv2)))
        xq = xq + self.merge(self.o2, torch.matmul(text_v, torch.softmax(torch.matmul(text_k, q), 2)))
        y = self.down(torch.relu(self.up(self.to_map(self.norm(xq) * self.inv3))))
        return xq + y.reshape(1, self.width, self.query).transpose(1, 2)
