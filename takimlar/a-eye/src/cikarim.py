"""Wasteye çıkarım çekirdeği: ONNX Runtime + TIDL (C7x) ile tepsi segmentasyonu ve kalan yemek oranı.

Kullanım:
    from cikarim import Segmentor
    seg = Segmentor("model", saglayici="tidl")
    maske = seg.maske(bgr_goruntu)          # 0 arka_plan, 1 tepsi, 2 yemek; görüntü boyutunda
    oran = kalan_oran(maske)                # yemek / (tepsi + yemek)
"""
from __future__ import annotations

import gc
import json
import os
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

ARKA_PLAN, TEPSI, YEMEK = 0, 1, 2


class Segmentor:
    def __init__(self, model_dizini: str | Path, saglayici: str = "tidl"):
        self.dizin = Path(model_dizini)
        self.bilgi = json.loads((self.dizin / "model_bilgisi.json").read_text(encoding="utf-8"))
        self.g = int(self.bilgi["girdi"]["genislik"])
        self.y = int(self.bilgi["girdi"]["yukseklik"])
        onnx_yolu = str(self.dizin / self.bilgi["onnx"])
        secenekler = ort.SessionOptions()
        secenekler.log_severity_level = 3
        if saglayici == "tidl":
            if "TIDLExecutionProvider" not in ort.get_available_providers():
                raise RuntimeError("TIDLExecutionProvider yok: 'sudo su' ve 'source /opt/t3-edgeai-env' "
                                   "ile çalıştırın (sudo python3 ortam değişkenlerini siler).")
            artifacts = str(self.dizin / "artifacts")
            self.oturum = ort.InferenceSession(
                onnx_yolu, sess_options=secenekler,
                providers=["TIDLExecutionProvider", "CPUExecutionProvider"],
                provider_options=[{"artifacts_folder": artifacts, "debug_level": 0}, {}])
        else:
            self.oturum = ort.InferenceSession(onnx_yolu, sess_options=secenekler,
                                               providers=["CPUExecutionProvider"])
        self.girdi_adi = self.oturum.get_inputs()[0].name
        self.saglayici = self.oturum.get_providers()[0]

    def on_isle(self, bgr: np.ndarray) -> np.ndarray:
        """Oran korunarak sığdırma (letterbox, 114 gri dolgu). Dikey kare 90° döndürülür ki
        yatay (16:9) girdiye daha büyük sığsın; canlı kamera zaten yataydır."""
        self._dondur = bgr.shape[0] > bgr.shape[1]
        if self._dondur:
            bgr = cv2.rotate(bgr, cv2.ROTATE_90_CLOCKWISE)
        h, w = bgr.shape[:2]
        k = min(self.g / w, self.y / h)
        nw, nh = max(1, round(w * k)), max(1, round(h * k))
        x0, y0 = (self.g - nw) // 2, (self.y - nh) // 2
        tuval = np.full((self.y, self.g, 3), 114, np.uint8)
        tuval[y0:y0 + nh, x0:x0 + nw] = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA)
        self._yer = (x0, y0, nw, nh)
        rgb = cv2.cvtColor(tuval, cv2.COLOR_BGR2RGB)
        return np.ascontiguousarray(rgb.transpose(2, 0, 1)[None], dtype=np.float32)

    def tensor_rgb(self, rgb: np.ndarray) -> np.ndarray:
        """Hızlı yol (canlı kamera): kare zaten model boyutunda ve RGB sırasında.
        Yeniden boyutlandırma ve renk dönüşümü yapılmaz; önceden ayrılmış tampona kopyalanır."""
        if not hasattr(self, "_tampon"):
            self._tampon = np.empty((1, 3, self.y, self.g), np.float32)
        for i, d in enumerate(cv2.split(rgb)):
            self._tampon[0, i] = d
        self._yer, self._dondur = (0, 0, self.g, self.y), False
        return self._tampon

    def logit(self, tensor: np.ndarray) -> np.ndarray:
        return self.oturum.run(None, {self.girdi_adi: tensor})[0]

    def son_isle(self, logit: np.ndarray, boyut: tuple[int, int]) -> np.ndarray:
        """1/4 çözünürlüklü logit'i çift doğrusal büyütüp argmax alır (dolgu kısmı atılır)."""
        x0, y0, nw, nh = self._yer
        lh, lw = logit.shape[-2:]
        sx, sy = lw / self.g, lh / self.y
        bolge = logit[0, :, int(y0 * sy):int(np.ceil((y0 + nh) * sy)), int(x0 * sx):int(np.ceil((x0 + nw) * sx))]
        h, w = (boyut[1], boyut[0]) if self._dondur else boyut
        # tam çözünürlük yerine en fazla ~640 px'de argmax: hız için, sonra en yakın komşu
        k = min(1.0, 640 / max(h, w))
        ah, aw = max(1, round(h * k)), max(1, round(w * k))
        buyuk = np.stack([cv2.resize(np.ascontiguousarray(c), (aw, ah), interpolation=cv2.INTER_LINEAR) for c in bolge])
        sinif = buyuk.argmax(0).astype(np.uint8)
        if (ah, aw) != (h, w):
            sinif = cv2.resize(sinif, (w, h), interpolation=cv2.INTER_NEAREST)
        if self._dondur:
            sinif = cv2.rotate(sinif, cv2.ROTATE_90_COUNTERCLOCKWISE)
        return sinif

    def maske(self, bgr: np.ndarray) -> np.ndarray:
        return self.son_isle(self.logit(self.on_isle(bgr)), bgr.shape[:2])

    def kapat(self) -> None:
        # Ardışık çalıştırmalarda TIOVX DDR_SHARED_MEM sızıntısını önler (forum #1068)
        self.oturum = None
        gc.collect()


def kalan_oran(maske: np.ndarray, gecerli: np.ndarray | None = None) -> float:
    """Tepsi üstündeki yemekli alanın oranı: yemek / (tepsi + yemek). Tepsi yoksa 0."""
    if gecerli is not None:
        maske = np.where(gecerli, maske, 255)
    yemek = int((maske == YEMEK).sum())
    tepsi = int((maske == TEPSI).sum())
    return yemek / (yemek + tepsi) if (yemek + tepsi) else 0.0


def renkli(bgr: np.ndarray, maske: np.ndarray, saydamlik: float = 0.45) -> np.ndarray:
    renk = np.array([[0, 0, 0], [255, 160, 0], [0, 200, 255]], np.uint8)  # BGR: tepsi mavi, yemek turuncu
    katman = renk[np.clip(maske, 0, 2)]
    m = (maske > 0)[..., None]
    return np.where(m, (bgr * (1 - saydamlik) + katman * saydamlik).astype(np.uint8), bgr)


if os.environ.get("WASTEYE_DEBUG"):
    print("onnxruntime", ort.__version__, ort.get_available_providers())
