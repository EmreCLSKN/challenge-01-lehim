"""Model sarmalayıcı: iki tür model aynı arayüzle kullanılır (meta.json 'tur').

- 'sinif': sabit kelime listesiyle eğitilmiş sınıflandırıcı (kws_cnn.onnx). Skor = softmax olasılığı.
- 'gomme': çok kelimeyle eğitilmiş gömme modeli (kws_gomme.onnx). Kelimeler sonradan birkaç örnekle
  kaydedilir (training/kelime_kaydet.py -> model/kelimeler.json); skor = kosinüs benzerliği.
  Yeni kelime için yeniden eğitim gerekmez.
Her iki durumda skorlar ilk K eleman (K = kelime sayısı) ve tek bir eşikle karar verilir.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

import dsp


def skor_ayarlari(meta, esik=None, yontem=None, hassas=False):
    """CLI > meta > eski max davranışı; toplam eşikleri ayrı tutulur."""
    yontem = yontem if yontem is not None else meta.get("skor_yontemi", "max")
    if yontem not in ("max", "toplam"):
        raise ValueError("skor_yontemi max veya toplam olmalı")
    if meta.get("tur", "sinif") == "gomme" and yontem != "max":
        raise ValueError("toplam skoru yalnız softmax sınıflandırıcı için kullanılabilir")
    if esik is None:
        if yontem == "toplam":
            alan = "esik_toplam_hassas" if hassas else "esik_toplam"
            esik = meta.get(alan, 0.809 if hassas else 0.859)
        else:
            esik = meta["esik"]
    esik = float(esik)
    if not np.isfinite(esik):
        raise ValueError("eşik sonlu bir sayı olmalı")
    return yontem, esik


def oturum_ac(model: Path, artifacts: Path, cpu=False):
    import onnxruntime as rt

    mevcut = rt.get_available_providers()
    if not cpu and "TIDLExecutionProvider" in mevcut and artifacts.is_dir() and any(artifacts.iterdir()):
        sess = rt.InferenceSession(
            str(model), providers=["TIDLExecutionProvider", "CPUExecutionProvider"],
            provider_options=[{"artifacts_folder": str(artifacts), "debug_level": 0}, {}],
            sess_options=rt.SessionOptions())
        return sess, 1
    if not cpu:
        print(f"UYARI: TIDL kullanılmıyor (sağlayıcılar: {mevcut}, artifacts: {artifacts})", file=sys.stderr)
    return rt.InferenceSession(str(model), providers=["CPUExecutionProvider"]), 0


class KelimeModeli:
    def __init__(self, dizin: Path | str, esik: float | None = None,
                 yontem: str | None = None, hassas: bool = False, cpu: bool = False):
        d = Path(dizin)
        self.meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        self.tur = self.meta.get("tur", "sinif")
        if self.tur == "gomme":
            k = json.loads((d / "kelimeler.json").read_text(encoding="utf-8"))
            self.kelimeler = list(k["kelimeler"])
            self.sablon = np.array([k["kelimeler"][w] for w in self.kelimeler], np.float32)
            self.esik = float(k.get("esik", 0.75))
        else:
            self.kelimeler = self.meta["siniflar"][: self.meta["kelime_sayisi"]]
            self.esik = float(self.meta["esik"])
        ayar = dict(self.meta, esik=self.esik)
        self.yontem, self.esik = skor_ayarlari(ayar, esik, yontem, hassas)
        self.sess, self.tidl = oturum_ac(d / self.meta.get("onnx", "kws_cnn.onnx"), d / "artifacts", cpu=cpu)
        self.ad = self.sess.get_inputs()[0].name
        self.K = len(self.kelimeler)
        self.siniflar = self.kelimeler + ["diger", "gurultu"]
        for _ in range(3):
            self.calistir(np.zeros((dsp.N_MEL, dsp.N_CERCEVE), np.float32))

    def calistir(self, mel: np.ndarray) -> np.ndarray:
        return self.sess.run(None, {self.ad: dsp.model_girdisi(mel)})[0][0]

    def skor(self, mel: np.ndarray) -> np.ndarray:
        """İlk K eleman kelime skorları."""
        z = self.calistir(mel)
        if self.tur == "gomme":
            e = z / (np.linalg.norm(z) + 1e-9)
            return self.sablon @ e
        return dsp.softmax(z)
