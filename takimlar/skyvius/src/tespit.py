"""Tespit katmanı: bir kareyi alır, kutu listesi döndürür.

Takip ve analiz kodu yalnızca bu listeyi görür; modelin nasıl çalıştığını bilmez.
Bilgisayarda Ultralytics ile çalışır. Kartta aynı arayüzü (kare -> list[Tespit]) tespit_tidl.TidlTespitci
onnxruntime + TIDL ile sağlar; takip ve analiz kodu ikisinde de aynıdır.
"""
from dataclasses import dataclass

import numpy as np


@dataclass
class Tespit:
    kutu: np.ndarray  # [x1, y1, x2, y2], piksel
    skor: float
    sinif: int


class UltralyticsTespitci:
    """Bilgisayarda .pt modeliyle tespit (Ultralytics YOLO)."""

    def __init__(self, model_yolu, imgsz=640, esik=0.25, cihaz=None):
        from ultralytics import YOLO

        self.model = YOLO(model_yolu)
        self.isimler = dict(self.model.names)  # {0: 'drone', 1: 'balon'}
        self.imgsz = imgsz
        self.esik = esik
        self.cihaz = cihaz  # None: GPU varsa GPU, yoksa CPU

    def __call__(self, kare):
        sonuc = self.model.predict(
            kare, imgsz=self.imgsz, conf=self.esik, device=self.cihaz, verbose=False
        )[0]
        kutular = sonuc.boxes
        if kutular is None or len(kutular) == 0:
            return []
        xyxy = kutular.xyxy.cpu().numpy().astype(np.float32)
        skorlar = kutular.conf.cpu().numpy()
        siniflar = kutular.cls.cpu().numpy().astype(int)
        return [Tespit(xyxy[i], float(skorlar[i]), int(siniflar[i])) for i in range(len(skorlar))]
