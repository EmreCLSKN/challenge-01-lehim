#!/usr/bin/env python3
"""T3 Gemstone O1 uzerinde YOLOX-nano-lite ile ev durum algilama cikarimi.

Model, TI edgeai-modelmaker ile egitilip TIDL (C7x DSP + MMA) hizlandiricisi icin derlenmistir.
onnxruntime'in TIDLExecutionProvider'i ile calisir; hizlandirici yoksa CPU'ya duser.

Modelmaker'in urettigi paket yapisi:
  model/<paket>/model/*.onnx
  model/<paket>/artifacts/      (TIDL derleme ciktilari)
  model/<paket>/param.yaml      (girdi boyutu, on isleme ayarlari)
"""
import glob
import os
import time

import numpy as np
import yaml
from PIL import Image

try:  # referans ortamda OpenCV hazir gelir; yoksa PIL ile ayni on isleme yapilir
    import cv2
except ImportError:
    cv2 = None

SINIFLAR = ["vana_acik", "vana_kapali", "isik_acik", "isik_kapali", "perde_acik", "perde_kapali"]
SINIF_TR = {
    "vana_acik": "Vana ACIK", "vana_kapali": "Vana kapali",
    "isik_acik": "Isik ACIK", "isik_kapali": "Isik kapali",
    "perde_acik": "Perde acik", "perde_kapali": "Perde kapali",
}


def paket_bul(model_dizini):
    """model/ altindaki derlenmis paket klasorunu bulur (param.yaml iceren)."""
    adaylar = sorted(glob.glob(os.path.join(model_dizini, "**", "param.yaml"), recursive=True))
    if not adaylar:
        raise FileNotFoundError(f"{model_dizini} altinda param.yaml bulunamadi")
    return os.path.dirname(adaylar[0])


class Algilayici:
    def __init__(self, model_dizini, hizlandirici=True, esik=0.35):
        import onnxruntime as ort

        self.paket = paket_bul(model_dizini)
        with open(os.path.join(self.paket, "param.yaml")) as f:
            self.param = yaml.safe_load(f)
        sess = self.param.get("session", {})
        onnx_yolu = os.path.join(self.paket, sess.get("model_path", "model/model.onnx"))
        if not os.path.exists(onnx_yolu):
            onnx_yolu = sorted(glob.glob(os.path.join(self.paket, "model", "*.onnx")))[0]
        # param.yaml derleme bilgisayarinin mutlak yolunu icerebilir; yoksa paket icindeki klasor kullanilir
        artifacts = os.path.join(self.paket, sess.get("artifacts_folder", "artifacts"))
        if not os.path.isdir(artifacts):
            artifacts = os.path.join(self.paket, "artifacts")

        on = self.param.get("preprocess", {})
        boyut = on.get("resize", 416)
        self.boyut = (boyut, boyut) if isinstance(boyut, int) else tuple(boyut)  # (h, w)
        self.mean = np.array(sess.get("input_mean", [0, 0, 0]), dtype=np.float32).reshape(1, 3, 1, 1)
        self.scale = np.array(sess.get("input_scale", [1, 1, 1]), dtype=np.float32).reshape(1, 3, 1, 1)
        self.renk_sirasi = on.get("reverse_channels", False)  # True ise BGR
        self.esik = esik

        so = ort.SessionOptions()
        if hizlandirici and "TIDLExecutionProvider" in ort.get_available_providers():
            saglayicilar = ["TIDLExecutionProvider", "CPUExecutionProvider"]
            secenekler = [{"artifacts_folder": artifacts, "debug_level": "0"}, {}]
            self.cihaz = "TIDL (C7x+MMA)"
        else:
            saglayicilar, secenekler = ["CPUExecutionProvider"], [{}]
            self.cihaz = "CPU"
        self.oturum = ort.InferenceSession(onnx_yolu, providers=saglayicilar,
                                           provider_options=secenekler, sess_options=so)
        if "TIDLExecutionProvider" not in self.oturum.get_providers():
            # onnxruntime hizlandiriciyi baslatamazsa sessizce CPU'ya duser; bunu gizlemeyelim
            self.cihaz = "CPU (TIDL baslatilamadi)"
        self.girdi = self.oturum.get_inputs()[0]
        self.girdi_uint8 = "uint8" in self.girdi.type

    def on_isle(self, pil_rgb):
        """Egitim/derlemedeki on isleme: en-boy korunarak kucultme, sag/alt 114 gri dolgu
        (param.yaml: resize_with_pad [true, corner]), BGR, NCHW. Olcek orani da dondurulur."""
        h, w = self.boyut
        W, H = pil_rgb.size
        oran = min(w / W, h / H)
        yw, yh = max(1, round(W * oran)), max(1, round(H * oran))
        if cv2 is not None:  # kartin CPU'sunda PIL'den ~5 kat hizli
            x = np.full((h, w, 3), 114, dtype=np.uint8)
            x[:yh, :yw] = cv2.resize(np.asarray(pil_rgb), (yw, yh), interpolation=cv2.INTER_LINEAR)
        else:
            tuval = Image.new("RGB", (w, h), (114, 114, 114))
            tuval.paste(pil_rgb.resize((yw, yh), Image.BILINEAR), (0, 0))
            x = np.asarray(tuval, dtype=np.uint8)
        if self.renk_sirasi:
            x = x[:, :, ::-1]
        x = np.ascontiguousarray(x.transpose(2, 0, 1)[None])
        if not self.girdi_uint8:
            x = (x.astype(np.float32) - self.mean) * self.scale
        return x, oran

    def tahmin(self, pil_rgb):
        """[(sinif_no, skor, x0, y0, x1, y1), ...] (orijinal goruntu pikselinde) ve sure (ms) dondurur."""
        W, H = pil_rgb.size
        x, oran = self.on_isle(pil_rgb)
        t0 = time.perf_counter()
        cikti = self.oturum.run(None, {self.girdi.name: x})
        ms = (time.perf_counter() - t0) * 1000.0
        h, w = self.boyut
        sonuc = []
        for c, s, x0, y0, x1, y1 in self.cozumle(cikti):
            if s < self.esik:
                continue
            # girdi pikseline don, dolgu olceginden orijinal goruntuye cevir, goruntu icine kirp
            kutu = [x0 * w / oran, y0 * h / oran, x1 * w / oran, y1 * h / oran]
            kutu = [min(max(kutu[0], 0), W), min(max(kutu[1], 0), H),
                    min(max(kutu[2], 0), W), min(max(kutu[3], 0), H)]
            sonuc.append((c, s, *kutu))
        return sonuc, ms

    def cozumle(self, cikti):
        """Model ciktisini [(sinif, skor, x0, y0, x1, y1)] yapar; kutular 0-1 araliginda (girdiye gore).

        TI'in YOLOX disa aktarimi iki cikti verir: dets [1,N,5] = x0,y0,x1,y1,skor ve labels [1,N].
        Bazi surumler tek cikti [.., N, 6] = x0,y0,x1,y1,skor,sinif verir; ikisi de desteklenir.
        """
        det = np.asarray(cikti[0])
        det = det.reshape(-1, det.shape[-1])
        if det.shape[-1] >= 6:
            siniflar = det[:, 5]
        else:
            siniflar = np.asarray(cikti[1]).reshape(-1)
        h, w = self.boyut
        sonuc = []
        for satir, c in zip(det, siniflar):
            x0, y0, x1, y1, skor = [float(v) for v in satir[:5]]
            if skor <= 0:
                continue
            sonuc.append((int(c), skor, x0 / w, y0 / h, x1 / w, y1 / h))
        return sonuc
