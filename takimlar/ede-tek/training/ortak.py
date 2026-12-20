"""Ortak tanımlar: EfficientAD ağları, dönüşümler ve kart üzerinde kullanılacak birleşik çıkarım grafiği.

Ağ tanımları EfficientAD'nin (Batzner vd., WACV 2024) açık kaynak uyarlamasından alınmıştır:
https://github.com/nelson1425/EfficientAD (Apache-2.0). Birleşik grafik (BirlesikModel) bu projeye özgüdür.
"""
import torch
from torch import nn
from torchvision import transforms

KANAL = 384          # öğretmen çıktı kanalı
GORUNTU = 256        # ağ giriş boyutu
HARITA = 56          # 256 girişte öğretmen/öğrenci çıktı haritası boyutu
KIRP = 253           # TIDL için öğretmen/öğrenci girişi (çıktıyı değiştirmez; bkz. BirlesikModel)
IMAGENET_ORT = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

temel_donusum = transforms.Compose([
    transforms.Resize((GORUNTU, GORUNTU)),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_ORT, std=IMAGENET_STD),
])

ae_donusum = transforms.RandomChoice([
    transforms.ColorJitter(brightness=0.2),
    transforms.ColorJitter(contrast=0.2),
    transforms.ColorJitter(saturation=0.2),
])


def egitim_donusumu(goruntu):
    return temel_donusum(goruntu), temel_donusum(ae_donusum(goruntu))


# Kartın yerleşimindeki küçük farklar (kayma, eğiklik, ölçek) normal sayılsın diye (kendi verimizde: elle
# yerleştirilen kart). Kenarda açılan boşluk zemin rengiyle doldurulur (açık gri kâğıt).
ZEMIN_RGB = (176, 173, 176)
geometrik_artirma = transforms.RandomApply([transforms.RandomAffine(
    degrees=2, translate=(0.02, 0.02), scale=(0.98, 1.02),
    interpolation=transforms.InterpolationMode.BILINEAR, fill=ZEMIN_RGB)], p=0.7)


def egitim_donusumu_artirmali(goruntu):
    goruntu = geometrik_artirma(goruntu)
    return temel_donusum(goruntu), temel_donusum(ae_donusum(goruntu))


def pdn_small(cikis=KANAL):
    """Patch Description Network (küçük). Dolgusuz; 256 girişte 56x56 çıkış."""
    return nn.Sequential(
        nn.Conv2d(3, 128, kernel_size=4), nn.ReLU(inplace=True),
        nn.AvgPool2d(kernel_size=2, stride=2),
        nn.Conv2d(128, 256, kernel_size=4), nn.ReLU(inplace=True),
        nn.AvgPool2d(kernel_size=2, stride=2),
        nn.Conv2d(256, 256, kernel_size=3), nn.ReLU(inplace=True),
        nn.Conv2d(256, cikis, kernel_size=4),
    )


def otokodlayici(cikis=KANAL):
    """EfficientAD otokodlayıcısı (özgün hali)."""
    katmanlar = [
        nn.Conv2d(3, 32, 4, stride=2, padding=1), nn.ReLU(inplace=True),
        nn.Conv2d(32, 32, 4, stride=2, padding=1), nn.ReLU(inplace=True),
        nn.Conv2d(32, 64, 4, stride=2, padding=1), nn.ReLU(inplace=True),
        nn.Conv2d(64, 64, 4, stride=2, padding=1), nn.ReLU(inplace=True),
        nn.Conv2d(64, 64, 4, stride=2, padding=1), nn.ReLU(inplace=True),
        nn.Conv2d(64, 64, 8),
    ]
    for boyut in (3, 8, 15, 32, 63, 127):
        katmanlar += [nn.Upsample(size=boyut, mode='bilinear'),
                      nn.Conv2d(64, 64, 4, stride=1, padding=2), nn.ReLU(inplace=True),
                      nn.Dropout(0.2)]
    katmanlar += [nn.Upsample(size=HARITA, mode='bilinear'),
                  nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(inplace=True),
                  nn.Conv2d(64, cikis, 3, padding=1)]
    return nn.Sequential(*katmanlar)


class _OrtaKirp(nn.Module):
    """64x64 -> 56x56 orta kırpma (TIDL 1'den küçük Resize ölçeğini desteklemiyor)."""

    def forward(self, x):
        k = (x.shape[-1] - HARITA) // 2
        return x[:, :, k:k + HARITA, k:k + HARITA]


def otokodlayici_tidl(cikis=KANAL):
    """TIDL dostu otokodlayıcı: özgünüyle aynı katman sayısı ve kanal genişlikleri, ancak
      * 4x4 yerine 3x3 çekirdek (TIDL dolgulu çift çekirdekte kenarları yanlış hesaplıyor),
      * çözücüde yalnızca 2x bilinear büyütme: 1->2->4->8->16->32->64 (özgünü 3,8,15,32,63,127),
      * 64 -> 56 orta kırpma (özgünü 127 -> 56 küçültme; TIDL ölçek < 1 desteklemiyor).
    Hiçbir ara boyut tek sayılı değil; tüm katmanlar C7x'te çalışabilir."""
    katmanlar = [
        nn.Conv2d(3, 32, 3, stride=2, padding=1), nn.ReLU(inplace=True),     # 128
        nn.Conv2d(32, 32, 3, stride=2, padding=1), nn.ReLU(inplace=True),    # 64
        nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(inplace=True),    # 32
        nn.Conv2d(64, 64, 3, stride=2, padding=1), nn.ReLU(inplace=True),    # 16
        nn.Conv2d(64, 64, 3, stride=2, padding=1), nn.ReLU(inplace=True),    # 8
        nn.Conv2d(64, 64, 8),                                                # 1
    ]
    for _ in range(6):                                                       # 2, 4, ..., 64
        katmanlar += [nn.Upsample(scale_factor=2, mode='bilinear'),
                      nn.Conv2d(64, 64, 3, stride=1, padding=1), nn.ReLU(inplace=True),
                      nn.Dropout(0.2)]
    katmanlar += [_OrtaKirp(),
                  nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(inplace=True),
                  nn.Conv2d(64, cikis, 3, padding=1)]
    return nn.Sequential(*katmanlar)


AE_TURLERI = {'ozgun': otokodlayici, 'tidl': otokodlayici_tidl}


@torch.no_grad()
def tahmin(x, ogretmen, ogrenci, ae, ogr_ort, ogr_std, q=None):
    """Özgün EfficientAD çıkarımı (referans, FP32). q = (st_bas, st_son, ae_bas, ae_son)."""
    t = (ogretmen(x) - ogr_ort) / ogr_std
    s = ogrenci(x)
    a = ae(x)
    harita_st = torch.mean((t - s[:, :KANAL]) ** 2, dim=1, keepdim=True)
    harita_ae = torch.mean((a - s[:, KANAL:]) ** 2, dim=1, keepdim=True)
    if q is not None:
        harita_st = 0.1 * (harita_st - q[0]) / (q[1] - q[0])
        harita_ae = 0.1 * (harita_ae - q[2]) / (q[3] - q[2])
    return 0.5 * harita_st + 0.5 * harita_ae, harita_st, harita_ae


class BirlesikModel(nn.Module):
    """Kartta tek grafik olarak çalışacak EfficientAD çıkarımı.

    Hızlandırıcı dostu olması için:
      * öğretmen çıktısının kanal normalizasyonu son evrişimin ağırlıklarına katlanır,
      * kare farkların kanal ortalaması ve nicel (quantile) harita normalizasyonu
        tek bir 1x1 evrişime katlanır (ReduceMean yerine evrişim),
    böylece grafik yalnızca Conv / ReLU / AvgPool / Resize / Slice / Add / Mul / Concat içerir.
    Çıkış: 1x1x56x56 birleşik anomali haritası (özgün tahmin() ile aynı değerler).
    """

    def __init__(self, ogretmen, ogrenci, ae, ogr_ort, ogr_std, q):
        super().__init__()
        self.ogretmen = _normalizasyonu_katla(ogretmen, ogr_ort, ogr_std)
        # TIDL iki değişken girdili Sub'ı desteklemiyor (CPU'ya düşer); öğrencinin son evrişimini
        # negatife katlayıp farkı Add ile alıyoruz: hedef - ogrenci = hedef + (-ogrenci).
        self.ogrenci_neg = _negatifle(ogrenci)
        self.ae = _cift_cekirdegi_tekle(ae)
        st_bas, st_son, ae_bas, ae_son = [float(v) for v in q]
        a_st = 0.5 * 0.1 / (st_son - st_bas) / KANAL
        a_ae = 0.5 * 0.1 / (ae_son - ae_bas) / KANAL
        b = -0.5 * 0.1 * st_bas / (st_son - st_bas) - 0.5 * 0.1 * ae_bas / (ae_son - ae_bas)
        self.toplayici = nn.Conv2d(2 * KANAL, 1, kernel_size=1)
        with torch.no_grad():
            w = torch.cat([torch.full((KANAL,), a_st), torch.full((KANAL,), a_ae)])
            self.toplayici.weight.copy_(w.view(1, 2 * KANAL, 1, 1))
            self.toplayici.bias.fill_(b)

    def forward(self, x):
        # 256 girişte dolgusuz 4x4 evrişimler tek sayılı çıkış üretir (253, sonra 123); TIDL bellek
        # planlayıcısı bunları derleyemiyor (OTF odd resolution). Ardlarındaki 2x2 AvgPool'lar son
        # satır/sütunu zaten attığından öğretmen/öğrenciye 253x253 kırpılmış giriş vermek çıktıyı
        # BİREBİR değiştirmez: 253 -> 250 -> 125 -> 122 -> 61 -> 59 -> 56 (özgünü 253,126,123,61,59,56).
        x_k = x[:, :, :KIRP, :KIRP]
        hedef = torch.cat([self.ogretmen(x_k), self.ae(x)], dim=1)
        neg = self.ogrenci_neg(x_k)
        # Kare: TIDL 11.00.06 içe aktarıcısı girdi listesi birebir aynı düğümlerde (Mul(f, f) ya da
        # aynı girdili iki Add) "topological order" hatası veriyor; girdi sırası ters iki Add kullanılır.
        return self.toplayici((hedef + neg) * (neg + hedef))


def _normalizasyonu_katla(ogretmen, ort, std):
    """(W*x + b - ort) / std  ->  W' = W/std, b' = (b - ort)/std"""
    import copy
    t = copy.deepcopy(ogretmen)
    son = t[-1]
    ort = ort.flatten().to(son.weight.device)
    std = std.flatten().to(son.weight.device)
    with torch.no_grad():
        son.weight.div_(std.view(-1, 1, 1, 1))
        son.bias.copy_((son.bias - ort) / std)
    return t


def _negatifle(ag):
    """Son evrişimin ağırlık ve sapmasını -1 ile çarpar: çıktı -ag(x) olur."""
    import copy
    t = copy.deepcopy(ag)
    with torch.no_grad():
        t[-1].weight.neg_()
        t[-1].bias.neg_()
    return t


class _Tek5(nn.Module):
    """Dolgulu 4x4 evrişimin birebir eşdeğeri: çekirdek öne sıfır eklenerek 5x5'e, dolgu p+1'e çıkar.
    Adım 1'de bir fazla son satır/sütun oluşur ve kırpılır; adım 2'de boyut zaten aynıdır."""

    def __init__(self, c):
        super().__init__()
        p = c.padding[0]
        self.conv = nn.Conv2d(c.in_channels, c.out_channels, 5, stride=c.stride, padding=p + 1)
        with torch.no_grad():
            self.conv.weight.zero_()
            self.conv.weight[:, :, 1:, 1:] = c.weight
            self.conv.bias.copy_(c.bias)
        self.kirp = c.stride[0] == 1

    def forward(self, x):
        y = self.conv(x)
        return y[:, :, :-1, :-1] if self.kirp else y


def _cift_cekirdegi_tekle(ag):
    """TIDL 11.00.06, dolgulu çift boyutlu (4x4) çekirdeklerde kenar piksellerini yanlış hesaplıyor
    (16 bitte kenar hatası iç bölgenin ~600 katı; açık Pad katmanı da çözmüyor). AE'nin haritaları küçük
    (3..128) olduğundan hata katman katman birikip AE çıktısını bozuyordu. Tek boyutlu eşdeğer çekirdekle
    değiştirilir; ağırlıklar aynı, yeniden eğitim gerekmez."""
    import copy
    t = copy.deepcopy(ag)
    for i, m in enumerate(t):
        if isinstance(m, nn.Conv2d) and m.kernel_size == (4, 4) and m.padding[0] > 0:
            t[i] = _Tek5(m)
    return t


def haritayi_buyut(harita, yukseklik=GORUNTU, genislik=GORUNTU):
    """56x56 haritayı 4 piksel dolgu + bilinear ile görüntü boyutuna taşır (EfficientAD ile aynı)."""
    harita = torch.nn.functional.pad(harita, (4, 4, 4, 4))
    return torch.nn.functional.interpolate(harita, (yukseklik, genislik), mode='bilinear')
