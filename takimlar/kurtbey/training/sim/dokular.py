"""Gazebo sahneleri icin numpy ile uretilen dokular (internetten indirilen dosya yok).

vitrin_evi.py (demo evi) ve ev_dunyasi.py (dokulu egitim odalari) tarafindan kullanilir.
Tum fonksiyonlar 0-1 araliginda HxWx3 float dizi dondurur; Dokular.kaydet PNG'ye yazar.
"""
import os

import numpy as np
from PIL import Image


def _gurultu(rng, h, w, olcek):
    """Kaba olcekli yumusak gurultu (kucuk rastgele dizi buyutulur)."""
    k = rng.random((max(2, h // olcek), max(2, w // olcek))).astype(np.float32)
    return np.asarray(Image.fromarray((k * 255).astype(np.uint8)).resize((w, h), Image.BICUBIC),
                      dtype=np.float32) / 255.0


def parke(rng, w_m, h_m, ppm=256, taban=(0.68, 0.50, 0.32), genislik=0.10, boy=0.9, fark=(0.9, 1.06)):
    """Ahsap parke: kaydirmali dizilmis tahtalar, damar ve ton farki."""
    W, H = int(w_m * ppm), int(h_m * ppm)
    img = np.zeros((H, W, 3), np.float32)
    taban = np.array(taban)
    gw, gl = max(4, int(genislik * ppm)), max(8, int(boy * ppm))
    damar = _gurultu(rng, H, W, 3)
    yy = np.mgrid[0:H, 0:W][0]
    for y0 in range(0, H, gw):
        kay = int(rng.uniform(0, gl))
        for x0 in range(-kay, W, gl):
            ton = taban * rng.uniform(*fark) + rng.uniform(-0.015, 0.015, 3)
            xs, xe = max(0, x0), min(W, x0 + gl)
            if xe <= xs:
                continue
            img[y0:y0 + gw, xs:xe] = ton
            img[y0:y0 + gw, xs:xs + 2] *= 0.55          # tahta eki
        img[y0:y0 + 2, :] *= 0.55                         # tahta kenari
    cizgi = 0.5 + 0.5 * np.sin(yy * 0.9 + damar * 14.0)  # boyuna damar
    img *= (0.9 + 0.1 * cizgi)[..., None]
    return np.clip(img, 0, 1)


def boya(rng, w_m, h_m, rgb, ppm=96, desen=False, serit_aralik=0.12, serit_en=0.012, serit_kontrast=0.07,
         serit_rgb=None):
    """Mat duvar boyasi; desen=True ise dikey cizgili duvar kagidi.
    serit_rgb verilirse seritler o renge boyanir (iki renkli cizgili kagit)."""
    W, H = int(w_m * ppm), int(h_m * ppm)
    n = _gurultu(rng, H, W, 3) * 0.025 + _gurultu(rng, H, W, 40) * 0.015
    img = np.ones((H, W, 3), np.float32) * np.array(rgb) * (0.98 + n[..., None] - 0.02)
    if desen:
        xx = np.arange(W)[None, :]
        a = max(2, int(serit_aralik * ppm))
        serit = np.broadcast_to(((xx % a) < max(1, int(serit_en * ppm))), (H, W))
        if serit_rgb is not None:
            img[serit] = np.array(serit_rgb) * (0.97 + n[serit, None] - 0.02)
        else:
            img *= (1 - serit_kontrast * serit.astype(np.float32))[..., None]
    return np.clip(img, 0, 1)


def desenli_kagit(rng, w_m, h_m, rgb, desen_rgb, ppm=96, aralik=0.25):
    """Kucuk motifli (karo/benek) duvar kagidi."""
    W, H = int(w_m * ppm), int(h_m * ppm)
    yy, xx = np.mgrid[0:H, 0:W] / ppm
    img = boya(rng, w_m, h_m, rgb, ppm)
    u = (xx % aralik) / aralik - 0.5
    v = ((yy + (np.floor(xx / aralik) % 2) * aralik / 2) % aralik) / aralik - 0.5
    motif = (np.abs(u) + np.abs(v)) < rng.uniform(0.12, 0.3)
    img[motif] = desen_rgb
    return np.clip(img, 0, 1)


def fayans(rng, w_m, h_m, rgb, boyut=0.15, ppm=256, derz=(0.85, 0.85, 0.82)):
    W, H = int(w_m * ppm), int(h_m * ppm)
    img = np.zeros((H, W, 3), np.float32)
    b = max(6, int(boyut * ppm))
    for y0 in range(0, H, b):
        for x0 in range(0, W, b):
            img[y0:y0 + b, x0:x0 + b] = np.array(rgb) * rng.uniform(0.94, 1.04)
    yy, xx = np.mgrid[0:H, 0:W]
    d = ((yy % b) < 3) | ((xx % b) < 3)
    img[d] = derz
    return np.clip(img, 0, 1)


def hali(rng, w_m, h_m, ppm=128, zemin=(0.55, 0.16, 0.14), bordur=(0.86, 0.78, 0.58),
         serit=(0.15, 0.2, 0.35), motif=(0.88, 0.72, 0.42), cizgili=False):
    """Kenar bordurlu, ortasi geometrik (ya da cizgili) desenli hali."""
    W, H = int(w_m * ppm), int(h_m * ppm)
    yy, xx = np.mgrid[0:H, 0:W] / ppm
    img = np.ones((H, W, 3), np.float32) * np.array(zemin)
    kenar = np.minimum.reduce([xx, w_m - xx, yy, h_m - yy])
    img[kenar < 0.18] = bordur
    img[(kenar >= 0.18) & (kenar < 0.24)] = serit
    ic = kenar >= 0.3
    if cizgili:
        desen = (xx * 8 % 1) < 0.35
    else:
        desen = (np.abs(((xx - w_m / 2) * 3) % 2 - 1) + np.abs(((yy - h_m / 2) * 3) % 2 - 1)) < 0.55
    img[ic & desen] = motif
    img *= (0.92 + 0.08 * _gurultu(rng, H, W, 2))[..., None]
    return np.clip(img, 0, 1)


def ahsap(rng, rgb, w_px=512, h_px=512):
    damar = _gurultu(rng, h_px, w_px, 4)
    yy = np.mgrid[0:h_px, 0:w_px][0]
    c = 0.5 + 0.5 * np.sin(yy * 0.35 + damar * 18)
    img = np.ones((h_px, w_px, 3), np.float32) * np.array(rgb) * (0.85 + 0.15 * c)[..., None]
    return np.clip(img, 0, 1)


def kumas(rng, rgb, w_px=256, h_px=256):
    yy, xx = np.mgrid[0:h_px, 0:w_px]
    orgu = 0.5 + 0.25 * np.sin(xx * 1.7) + 0.25 * np.sin(yy * 1.7)
    img = np.ones((h_px, w_px, 3), np.float32) * np.array(rgb) * (0.9 + 0.1 * orgu)[..., None]
    return np.clip(img, 0, 1)


def tablo(rng, w_px=512, h_px=384):
    """Soyut manzara tablosu: gokyuzu, tepeler, gunes (renkler hafif rastgele)."""
    yy, xx = np.mgrid[0:h_px, 0:w_px] / h_px
    img = np.zeros((h_px, w_px, 3), np.float32)
    k = rng.uniform(-0.1, 0.1, 3)
    img[:] = np.stack([0.95 - 0.3 * yy + k[0], 0.75 - 0.2 * yy + k[1], 0.55 + 0.3 * yy + k[2]], -1)
    tepe1 = 0.62 + 0.08 * np.sin(xx * rng.uniform(3, 7))
    tepe2 = 0.75 + 0.06 * np.sin(xx * rng.uniform(6, 10) + 1)
    img[yy > tepe1] = [0.35, 0.5, 0.35]
    img[yy > tepe2] = [0.22, 0.38, 0.25]
    gunes = (xx - rng.uniform(0.4, 1.2)) ** 2 + (yy - 0.3) ** 2 < 0.012
    img[gunes] = [1.0, 0.85, 0.5]
    return np.clip(img, 0, 1)


class Dokular:
    def __init__(self, klasor, tohum):
        self.klasor = os.path.abspath(klasor)
        os.makedirs(self.klasor, exist_ok=True)
        self.rng = np.random.default_rng(tohum)

    def kaydet(self, ad, img):
        yol = os.path.join(self.klasor, ad + ".png")
        Image.fromarray((img * 255).astype(np.uint8)).save(yol)
        return yol


# ---------------------------------------------------------------- SDF yardimcilari
def dmalzeme(doku, purust=0.8):
    return (f"<material><ambient>1 1 1 1</ambient><diffuse>1 1 1 1</diffuse>"
            f"<specular>0.15 0.15 0.15 1</specular><pbr><metal><albedo_map>{doku}</albedo_map>"
            f"<roughness>{purust}</roughness><metalness>0</metalness></metal></pbr></material>")


def dkutu(ad, boyut, poz, doku, purust=0.8):
    sx, sy, sz = boyut
    return f"""
      <visual name="{ad}">
        <pose>{' '.join(f'{v:.4f}' for v in poz)}</pose>
        <geometry><box><size>{sx:.4f} {sy:.4f} {sz:.4f}</size></box></geometry>
        {dmalzeme(doku, purust)}
      </visual>"""
