"""Kart tarafi tespitci: onnxruntime + TIDL (C7x hizlandirici).

tespit.py'deki UltralyticsTespitci ile ayni arayuz:  kare -> list[Tespit]
Takip (takip.py) ve analiz (analiz.py) kodu degismez.

Kullanim:
    from tespit_tidl import TidlTespitci
    tespitci = TidlTespitci("../model/meta8_n", esik=0.25)
    tespitler = tespitci(kare)       # list[Tespit]

ROOT SART: hizlandirici /dev/mem uzerinden konusur.
    sudo su ; source /opt/t3-edgeai-env
"""
import glob
import os

import cv2
import numpy as np

from tespit import Tespit


def _adlar_onnx_metadata(sess):
    """Ultralytics ihracatinda ONNX metadata'sinda names = "{0: 'drone'}" durur."""
    try:
        import ast
        ham = sess.get_modelmeta().custom_metadata_map.get("names")
        if not ham:
            return None
        d = ast.literal_eval(ham)
        if isinstance(d, dict) and d:
            return {int(k): str(v) for k, v in d.items()}
    except Exception:
        pass
    return None


def _adlar_dataset_yaml(model_klasoru):
    """dataset.yaml'daki categories listesinden sinif adlari (model cikisi 0'dan baslar)."""
    yol = os.path.join(model_klasoru, "dataset.yaml")
    if not os.path.isfile(yol):
        return None
    try:
        import yaml
        with open(yol) as f:
            d = yaml.safe_load(f)
        kat = sorted(d.get("categories", []), key=lambda k: k.get("id", 0))
        if kat:
            return {i: str(k.get("name", i)) for i, k in enumerate(kat)}
    except Exception:
        pass
    return None


def _sinif_adlari(model_klasoru, sess=None):
    """Sinif adlari: once dataset.yaml, sonra ONNX metadata, en son varsayilan.

    meta8_n'de dataset.yaml yok ama ONNX metadata'sinda names={0: 'drone'} var;
    drone_v2 (TIDL ihracati) ikisini de tasimiyor, varsayilana duser.
    """
    return (_adlar_dataset_yaml(model_klasoru)
            or (_adlar_onnx_metadata(sess) if sess is not None else None)
            or {0: "drone"})


class TidlTespitci:
    """Derlenmis TIDL modeliyle tespit (TI YOLOX-lite ya da YOLOv8 meta-arch 8)."""

    def __init__(self, model_klasoru, esik=0.25, cpu=False, kanal="auto", imgsz=None):
        import onnxruntime as ort

        model_klasoru = str(model_klasoru).rstrip("/")
        onnxlar = sorted(glob.glob(os.path.join(model_klasoru, "model", "*.onnx")))
        if not onnxlar:
            raise FileNotFoundError(f"model bulunamadi: {model_klasoru}/model/*.onnx")
        artifacts = os.path.join(model_klasoru, "artifacts")

        if cpu:
            saglayici, secenek = ["CPUExecutionProvider"], [{}]
        else:
            if "TIDLExecutionProvider" not in ort.get_available_providers():
                raise RuntimeError(
                    "TIDLExecutionProvider yok. root musun ve "
                    "'source /opt/t3-edgeai-env' yapildi mi? "
                    f"Bulunanlar: {ort.get_available_providers()}")
            saglayici = ["TIDLExecutionProvider", "CPUExecutionProvider"]
            secenek = [{"artifacts_folder": artifacts, "platform": "J7", "debug_level": "0"}, {}]

        self.sess = ort.InferenceSession(onnxlar[0], providers=saglayici, provider_options=secenek)
        g = self.sess.get_inputs()[0]
        self.girdi_adi = g.name
        self.u8 = "uint8" in g.type
        self.S = imgsz or self._boyut(g.shape)
        self.cikislar = [o.name for o in self.sess.get_outputs()]
        self.tur = "yolox" if "dets" in self.cikislar else "meta8"
        # param.yaml -> preprocess.reverse_channels: true  (model RGB bekliyor)
        self.rgb = True if kanal == "auto" else (kanal == "rgb")
        self.esik = esik
        self.isimler = _sinif_adlari(model_klasoru, self.sess)
        self.model_yolu = onnxlar[0]
        self.hizlandirici = not cpu

    @staticmethod
    def _boyut(shape):
        for v in reversed(shape):
            if isinstance(v, int) and v > 1:
                return v
        return 416

    # ------------------------------------------------------------------ islem
    def _hazirla(self, kare):
        S = self.S
        h, w = kare.shape[:2]
        r = min(S / h, S / w)
        nh, nw = max(1, int(round(h * r))), max(1, int(round(w * r)))
        top, left = ((S - nh) // 2, (S - nw) // 2) if self.tur == "meta8" else (0, 0)
        pad = np.full((S, S, 3), 114, np.uint8)
        pad[top:top + nh, left:left + nw] = cv2.resize(kare, (nw, nh), interpolation=cv2.INTER_LINEAR)
        if self.rgb:
            pad = pad[:, :, ::-1]
        x = np.ascontiguousarray(pad.transpose(2, 0, 1)[None])
        if not self.u8:
            x = x.astype(np.float32)
            if self.tur == "meta8":
                x /= 255.0
        return x, r, left, top

    def _ham_coz(self, ham, nms_iou=0.45, en_cok=100):
        """YOLOv8 ham çıkışı (cx, cy, w, h, sınıf skorları) -> kutu, skor, sınıf. TIDL prototxt'teki
        ayarlarla aynı: sigmoid uygulanmış skor, NMS IoU 0,45, en çok 100 kutu (yalnızca CPU yolunda)."""
        p = ham.reshape(ham.shape[-2], ham.shape[-1]).T  # [N, 4 + sınıf]
        skor_tum = p[:, 4:]
        sinif = skor_tum.argmax(1)
        skor = skor_tum[np.arange(len(p)), sinif]
        sec = skor >= self.esik
        p, skor, sinif = p[sec], skor[sec], sinif[sec]
        xywh = np.c_[p[:, 0] - p[:, 2] / 2, p[:, 1] - p[:, 3] / 2, p[:, 2], p[:, 3]]
        tut = cv2.dnn.NMSBoxes(xywh.tolist(), skor.tolist(), self.esik, nms_iou, top_k=en_cok)
        tut = np.array(tut, dtype=int).reshape(-1)[:en_cok]
        kutu = np.c_[xywh[tut, 0], xywh[tut, 1], xywh[tut, 0] + xywh[tut, 2], xywh[tut, 1] + xywh[tut, 3]]
        return kutu.astype(np.float32), skor[tut], sinif[tut].astype(int)

    def __call__(self, kare):
        x, r, left, top = self._hazirla(kare)
        outs = self.sess.run(None, {self.girdi_adi: x})
        if self.tur == "meta8":
            ham = np.asarray(outs[0])
            if ham.shape[-1] == 6:  # C7x: kutu çözme + NMS hızlandırıcıda yapıldı -> [1, 100, 6]
                d = ham.reshape(-1, 6)
                d = d[d[:, 4] >= self.esik]
                kutular, skorlar, siniflar = d[:, :4].copy(), d[:, 4], d[:, 5].astype(int)
            else:  # CPU: ONNX'in ham çıkışı [1, 4 + sınıf, N] -> burada çözülür
                kutular, skorlar, siniflar = self._ham_coz(ham)
        else:
            o = dict(zip(self.cikislar, outs))
            d = np.asarray(o["dets"]).reshape(-1, 5)
            lb = np.asarray(o["labels"]).reshape(-1).astype(int)
            k = min(len(d), len(lb))
            d, lb = d[:k], lb[:k]
            sec = d[:, 4] >= self.esik
            kutular, skorlar, siniflar = d[sec, :4].copy(), d[sec, 4], lb[sec]
        if not len(kutular):
            return []
        kutular[:, [0, 2]] = (kutular[:, [0, 2]] - left) / r
        kutular[:, [1, 3]] = (kutular[:, [1, 3]] - top) / r
        kutular = kutular.astype(np.float32)
        return [Tespit(kutular[i], float(skorlar[i]), int(siniflar[i])) for i in range(len(skorlar))]
