"""Kare + maske veri seti. Maskeler 640x360, deger = sinif, 255 = yok say.

Etiket, modelin cikis izgarasina (80x45, her hucre orijinalde 8x8 blok) indirilir:
- hucrede cizgi (2 ya da 3) piksellerinin orani >= CIZGI_ESIK ise cizgi
  (ince/uzak cizgiler cogunluk oyunda kaybolmasin diye)
- degilse yok-say olmayan piksellerin cogunlugu
- hucrenin cogu yok-say ise 255
"""
import os
import random

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from modeller import CIKIS_HW, GIRIS_HW, ORTALAMA, SAPMA, SINIF_SAYISI

YOK_SAY = 255
CIZGI_ESIK = 0.25


def maskeyi_izgaraya_indir(maske, hw=CIKIS_HW):
    h, w = hw
    bh, bw = maske.shape[0] // h, maske.shape[1] // w
    bloklar = maske[:h * bh, :w * bw].reshape(h, bh, w, bw).transpose(0, 2, 1, 3).reshape(h, w, -1)
    n = bloklar.shape[-1]
    sayim = np.stack([(bloklar == s).sum(-1) for s in range(SINIF_SAYISI)], -1)
    yok = (bloklar == YOK_SAY).sum(-1)
    hedef = sayim.argmax(-1).astype(np.uint8)
    cizgi = sayim[..., 2] + sayim[..., 3]
    cizgi_var = cizgi >= CIZGI_ESIK * n
    hedef[cizgi_var] = np.where(sayim[..., 3] > sayim[..., 2], 3, 2)[cizgi_var]
    hedef[(yok > n / 2) & ~cizgi_var] = YOK_SAY
    return hedef


def goruntuyu_hazirla(bgr):
    """Kamera karesi (BGR, herhangi boyut) -> model girisi (1x3xHxW float32)."""
    rgb = cv2.cvtColor(cv2.resize(bgr, GIRIS_HW[::-1], interpolation=cv2.INTER_AREA),
                       cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    rgb = (rgb - ORTALAMA) / SAPMA
    return rgb.transpose(2, 0, 1)[None].astype(np.float32)


class SeritVeri(Dataset):
    def __init__(self, kok, adlar, artir=False):
        self.kok, self.adlar, self.artir = kok, adlar, artir

    def __len__(self):
        return len(self.adlar)

    def __getitem__(self, i):
        ad = self.adlar[i]
        bgr = cv2.imread(os.path.join(self.kok, "goruntu", ad + ".png"))
        maske = cv2.imread(os.path.join(self.kok, "maske", ad + ".png"), cv2.IMREAD_GRAYSCALE)
        if self.artir:
            if random.random() < 0.5:  # ayna: sol/sag serit yer degistirir, siniflar ayni
                bgr, maske = bgr[:, ::-1], maske[:, ::-1]
            # isik degisimi: parlaklik/kontrast/renk
            a = random.uniform(0.6, 1.4)
            b = random.uniform(-40, 40)
            bgr = np.clip(bgr.astype(np.float32) * a + b, 0, 255)
            bgr = np.clip(bgr * np.random.uniform(0.9, 1.1, 3), 0, 255).astype(np.uint8)
        x = torch.from_numpy(goruntuyu_hazirla(np.ascontiguousarray(bgr))[0])
        y = torch.from_numpy(maskeyi_izgaraya_indir(np.ascontiguousarray(maske)).astype(np.int64))
        return x, y


def adlari_bol(kok, dogrulama_oneki):
    """Video bazinda bolme: ayni videonun kareleri hem egitimde hem dogrulamada olmaz."""
    adlar = sorted(os.path.splitext(f)[0] for f in os.listdir(os.path.join(kok, "maske")))
    dog = [a for a in adlar if a.startswith(dogrulama_oneki)]
    egit = [a for a in adlar if not a.startswith(dogrulama_oneki)]
    return egit, dog
