"""Kare sınıflandırıcı: Model Maker'ın derlediği paketi onnxruntime ile çalıştırır.

Kartta TIDLExecutionProvider (C7x/MMA hızlandırıcısı) kullanılır; yoksa ya da `cpu=True`
verilirse aynı ONNX modeli CPU'da çalışır. Paket düzeni (model/ altında):
    model/model.onnx, artifacts/ (TIDL), param.yaml (ön işleme ayarları)
Modelin girdisi uint8 RGB NCHW'dir; ortalama/ölçek modelin içine gömülüdür.
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from tahta import SINIFLAR

MODEL_DIZINI = Path(__file__).resolve().parent.parent / "model"


def _on_isleme_ayarlari(dizin: Path) -> tuple[int, int]:
    """param.yaml'dan (resize, crop) okur; yoksa eğitim ayarındaki değerler."""
    resize, crop = 144, 128
    p = dizin / "param.yaml"
    if p.exists():
        try:
            import yaml
            on = yaml.safe_load(p.read_text()).get("preprocess", {})
            resize, crop = int(on.get("resize", resize)), int(on.get("crop", crop))
        except Exception:
            pass
    return resize, crop


class KareSiniflandirici:
    def __init__(self, dizin: Path | str = MODEL_DIZINI, cpu: bool = False):
        dizin = Path(dizin)
        self.resize, self.crop = _on_isleme_ayarlari(dizin)
        model = str(dizin / "model" / "model.onnx")
        so = ort.SessionOptions()
        so.log_severity_level = 3
        saglayicilar = ort.get_available_providers()
        if not cpu and "TIDLExecutionProvider" in saglayicilar and (dizin / "artifacts").is_dir():
            secenek = {"tidl_tools_path": "null", "artifacts_folder": str(dizin / "artifacts"),
                       "debug_level": 0, "core_number": 1}
            self.oturum = ort.InferenceSession(model, providers=["TIDLExecutionProvider", "CPUExecutionProvider"],
                                               provider_options=[secenek, {}], sess_options=so)
            self.saglayici = "TIDL"
        else:
            so.intra_op_num_threads = os.cpu_count() or 1
            self.oturum = ort.InferenceSession(model, providers=["CPUExecutionProvider"], sess_options=so)
            self.saglayici = "CPU"
            if not cpu:
                # "sudo python3" ortam değişkenlerini sildiğinde TIDL sessizce düşer; bunu gizleme
                import sys
                print("UYARI: TIDLExecutionProvider bulunamadı, model CPU'da çalışıyor. Kartta "
                      "'sudo su; source /opt/t3-edgeai-env' sonrası çalıştırın. Sağlayıcılar: "
                      f"{saglayicilar}", file=sys.stderr, flush=True)
        self.girdi = self.oturum.get_inputs()[0].name
        # Model Maker param.yaml'a önişleme boyutunu bazen varsayılan (256/224) yazıyor; asıl ölçü modelin girişi
        sekil = self.oturum.get_inputs()[0].shape
        if isinstance(sekil[-1], int) and sekil[-1] != self.crop:
            self.crop = sekil[-1]
            self.resize = round(self.crop * 144 / 128)
        self.son_sureler: list[float] = []

    def on_isle(self, bgr: np.ndarray) -> np.ndarray:
        """BGR kesit → 1x3xHxW uint8 RGB (kısa kenar resize, ortadan crop; PIL ile eğitimdeki gibi)."""
        h, w = bgr.shape[:2]
        o = self.resize / min(h, w)
        img = cv2.resize(bgr, (max(1, round(w * o)), max(1, round(h * o))), interpolation=cv2.INTER_LINEAR)
        h, w = img.shape[:2]
        y, x = (h - self.crop) // 2, (w - self.crop) // 2
        img = img[y:y + self.crop, x:x + self.crop, ::-1]
        return np.ascontiguousarray(img.transpose(2, 0, 1)[None])

    def olasiliklar(self, kesitler: list[np.ndarray]) -> np.ndarray:
        """Kesit listesi → (N, 13) olasılık. Her kesitin süresi son_sureler'e yazılır (ms)."""
        out, self.son_sureler = [], []
        for k in kesitler:
            x = self.on_isle(k)
            t = time.perf_counter()
            y = self.oturum.run(None, {self.girdi: x})[0]
            self.son_sureler.append((time.perf_counter() - t) * 1000)
            out.append(y.reshape(-1))
        z = np.stack(out).astype(np.float32)
        if z.min() < 0 or abs(z.sum(axis=1).mean() - 1) > 1e-3:  # logit ise softmax
            z = np.exp(z - z.max(axis=1, keepdims=True))
            z /= z.sum(axis=1, keepdims=True)
        return z

    def siniflar(self, kesitler) -> list[str]:
        return [SINIFLAR[i] for i in self.olasiliklar(kesitler).argmax(axis=1)]
