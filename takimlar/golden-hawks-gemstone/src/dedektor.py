"""Derlenmiş TI model paketini çalıştıran nesne dedektörü.

Paket yapısı, kartta /opt/model_zoo altındaki modellerle ve EdgeAI-ModelMaker'ın derleme çıktısıyla aynıdır:
    param.yaml      ön/son işleme ve oturum ayarları
    dataset.yaml    sınıf adları
    model/*.onnx    model
    artifacts/      TIDL derleme çıktısı (hızlandırıcıda çalışan kısım)

TIDL oturumu, Edge AI paketindeki edgeai_dl_inferer.py ile aynı biçimde açılır.
"""
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import yaml


def _boyut(deger):
    """param.yaml'daki resize/crop değeri: 416 ya da [yükseklik, genişlik]."""
    return (deger, deger) if isinstance(deger, int) else tuple(deger)


class Dedektor:
    def __init__(self, paket, hizlandirici="tidl", esik=0.3, iou=0.5, cekirdek=1):
        """hizlandirici: "tidl" (C7x/MMA) ya da "cpu". esik: en düşük güven skoru. iou: NMS eşiği."""
        self.iou = iou
        paket = Path(paket)
        p = yaml.safe_load((paket / "param.yaml").read_text())
        oturum, self.on = p["session"], p["preprocess"]
        son = p.get("postprocess") or {}
        model = paket / oturum["model_path"]

        if hizlandirici == "tidl":
            if "TIDLExecutionProvider" not in ort.get_available_providers():
                raise RuntimeError("TIDLExecutionProvider yok. Kartta root olun ve: source /opt/t3-edgeai-env")
            ayar = ort.SessionOptions()
            ayar.log_severity_level = 3
            secenek = {"tidl_tools_path": "null",
                       "artifacts_folder": str(paket / oturum.get("artifacts_folder", "artifacts")),
                       "core_number": cekirdek}
            self.oturum = ort.InferenceSession(str(model), providers=["TIDLExecutionProvider", "CPUExecutionProvider"],
                                               provider_options=[secenek, {}], sess_options=ayar)
        elif hizlandirici == "cpu":
            self.oturum = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])
        else:
            raise ValueError(f"Bilinmeyen hızlandırıcı: {hizlandirici}")
        self.saglayici = self.oturum.get_providers()[0]
        self.son_model_ms = 0.0

        giris = self.oturum.get_inputs()[0]
        self.giris_adi = giris.name
        self.nchw = oturum.get("input_data_layout", "NCHW") == "NCHW"
        self.h, self.w = (giris.shape[2:4] if self.nchw else giris.shape[1:3])
        self.tip = np.uint8 if giris.type == "tensor(uint8)" else np.float32
        self.ortalama = oturum.get("input_mean")
        self.olcek = oturum.get("input_scale")
        self.normalize_kutu = son.get("normalized_detections", False)
        self.esik = esik

        # Model etiketi -> veri seti sınıf numarası -> sınıf adı
        # label_offset_pred: sözlük (Model Zoo, COCO 80->91) ya da sayı (ModelMaker, örn. 1: etiket 0 -> id 1)
        kaydir = (p.get("metric") or {}).get("label_offset_pred") or {}
        if isinstance(kaydir, int):
            kaydir = {etiket: etiket + kaydir for etiket in range(1000)}
        kategoriler = yaml.safe_load((paket / "dataset.yaml").read_text())["categories"]
        adlar = {k["id"]: k["name"] for k in kategoriler}
        self.adlar = {etiket: adlar.get(kaydir.get(etiket, etiket), str(etiket)) for etiket in range(1000)}

    def on_isle(self, kare):
        """BGR kare -> (model girişi, x ölçeği, y ölçeği, sol, üst)."""
        H, W = kare.shape[:2]
        dolgu = self.on.get("resize_with_pad", False)
        if isinstance(dolgu, list):
            dolgu, konum = dolgu[0], dolgu[1]
        else:
            konum = "center"
        if dolgu:
            s = min(self.w / W, self.h / H)
            yw, yh = round(W * s), round(H * s)
            sol, ust = (0, 0) if konum == "corner" else ((self.w - yw) // 2, (self.h - yh) // 2)
            tuval = np.empty((self.h, self.w, 3), np.uint8)
            tuval[:] = self.on.get("pad_color", [114, 114, 114])
            tuval[ust:ust + yh, sol:sol + yw] = cv2.resize(kare, (yw, yh), interpolation=cv2.INTER_LINEAR)
            sx = sy = s
        else:
            tuval = cv2.resize(kare, (self.w, self.h), interpolation=cv2.INTER_LINEAR)
            sx, sy, sol, ust = self.w / W, self.h / H, 0, 0
        if self.on.get("reverse_channels", False):
            tuval = tuval[:, :, ::-1]
        x = tuval.astype(self.tip)
        if self.ortalama is not None and self.olcek is not None:
            x = (x.astype(np.float32) - np.float32(self.ortalama)) * np.float32(self.olcek)
            x = x.astype(self.tip)
        if self.nchw:
            x = x.transpose(2, 0, 1)
        return np.ascontiguousarray(x[None]), sx, sy, sol, ust

    def __call__(self, kare, sinif=None):
        """BGR kare -> [(x1, y1, x2, y2, skor, sınıf_adı), ...], kare pikselleri cinsinden.
        sinif verilirse yalnızca o sınıf döner."""
        H, W = kare.shape[:2]
        x, sx, sy, sol, ust = self.on_isle(kare)
        t = time.perf_counter()
        cikis = self.oturum.run(None, {self.giris_adi: x})
        self.son_model_ms = (time.perf_counter() - t) * 1000  # yalnızca model (TIDL ya da CPU), ön/son işleme hariç
        if len(cikis) < 2:
            raise RuntimeError("Model çıkışı desteklenmiyor: dets ve labels çıkışları bekleniyor (YOLOX, mmdet)")
        dets = np.asarray(cikis[0], dtype=np.float32).reshape(-1, 5)
        etiket = np.asarray(cikis[1]).reshape(-1).astype(int)
        sec = dets[:, 4] >= self.esik
        dets, etiket = dets[sec], etiket[sec]
        if len(dets):
            # Modelin çıkışında NMS yok: sınıf bazlı NMS (sınıflar birbirinden uzağa kaydırılarak).
            kutu = dets[:, :4].copy()
            kutu[:, 2:] -= kutu[:, :2]
            kutu[:, :2] += etiket[:, None] * 4.0 * max(self.w, self.h)
            kalan = np.array(cv2.dnn.NMSBoxes(kutu.tolist(), dets[:, 4].tolist(), 0.0, self.iou), dtype=int).reshape(-1)
            dets, etiket = dets[kalan], etiket[kalan]
        sonuc = []
        for (x1, y1, x2, y2, skor), e in zip(dets, etiket):
            ad = self.adlar.get(int(e), str(e))
            if sinif and ad != sinif:
                continue
            if self.normalize_kutu:
                x1, x2, y1, y2 = x1 * self.w, x2 * self.w, y1 * self.h, y2 * self.h
            x1, x2 = np.clip([(x1 - sol) / sx, (x2 - sol) / sx], 0, W)
            y1, y2 = np.clip([(y1 - ust) / sy, (y2 - ust) / sy], 0, H)
            if x2 > x1 and y2 > y1:
                sonuc.append((float(x1), float(y1), float(x2), float(y2), float(skor), ad))
        return sonuc


def ciz(kare, tespitler, renk=(60, 60, 255)):
    for x1, y1, x2, y2, skor, ad in tespitler:
        p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
        cv2.rectangle(kare, p1, p2, renk, 2)
        cv2.putText(kare, f"{'insan' if ad == 'person' else ad} {skor:.2f}", (p1[0], max(p1[1] - 5, 14)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, renk, 2)
    return kare
