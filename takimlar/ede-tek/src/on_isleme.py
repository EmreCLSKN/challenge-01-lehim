"""Görüntüyü ağ boyutuna küçültme; veri hazırlamada (training/kendi_hazirla.py) ve kartta aynı fonksiyon.

yumusatma > 0 ise küçültmeden önce Gauss yumuşatması uygulanır (sigma = yumusatma x küçültme oranı).
Neden: HC-SR04 sensörlerinin metal ızgarasının aralığı 256x256'da ~3 piksel, yani örnekleme sınırına
çok yakın. Kart yarım piksel kaydığında ızgaranın küçültülmüş görüntüsü (hare deseni) tamamen değişiyor
ve model bunu hata sanıyor. 0.8 ile ızgara deseninin kontrastı ~%75 azalır, pin/parça boyutundaki
ayrıntılar büyük ölçüde korunur. Yalnızca numpy'siz PIL kullanır (kartta da çalışır).
"""
from PIL import Image, ImageFilter

BOYUT = 256


def kucult(goruntu, boyut=BOYUT, yumusatma=0.0):
    """PIL görüntüsü -> boyut x boyut RGB (bilinear). Zaten bu boyuttaysa yalnızca RGB'ye çevrilir."""
    goruntu = goruntu.convert('RGB')
    if goruntu.size == (boyut, boyut):
        return goruntu
    if yumusatma > 0:
        oran = max(goruntu.size[0] / boyut, goruntu.size[1] / boyut)
        goruntu = goruntu.filter(ImageFilter.GaussianBlur(yumusatma * oran))
    return goruntu.resize((boyut, boyut), Image.BILINEAR)
