"""Görüntü önişleme: 224x224, ImageNet ortalama/std, NCHW float32."""
from __future__ import annotations

import numpy as np
from PIL import Image

BOYUT = 224
ORTALAMA = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def dizi_hazirla(rgb: np.ndarray) -> np.ndarray:
    """HxWx3 uint8 RGB dizisini (1,3,224,224) float32 girdiye çevirir."""
    img = Image.fromarray(rgb).resize((BOYUT, BOYUT), Image.BILINEAR)
    x = np.asarray(img, dtype=np.float32) / 255.0
    x = (x - ORTALAMA) / STD
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None], dtype=np.float32)


def yukle(yol) -> np.ndarray:
    with Image.open(yol) as img:
        return dizi_hazirla(np.asarray(img.convert("RGB")))
