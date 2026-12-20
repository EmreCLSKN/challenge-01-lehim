"""T3 Gemstone O1 üzerinde ONNX Runtime (TIDL hızlandırıcısı veya CPU) çıkarım katmanı."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np

from on_isleme import SINIFLAR, SINIF_ETIKETLERI_TR, sinyal_oku, spektrogram_olustur


def softmax(logitler: np.ndarray) -> np.ndarray:
    x = np.asarray(logitler, dtype=np.float32).reshape(-1)
    x = x - float(np.max(x))
    ex = np.exp(x)
    return ex / float(np.sum(ex))


def oturum_olustur(model_yolu: Path, artifacts_dizini: Path, saglayici: str = "oto"):
    """ONNX Runtime oturumu açar.

    saglayici:
      - 'tidl': TIDLExecutionProvider zorunlu (yoksa hata verir; sessizce CPU'ya düşmez).
      - 'cpu' : Yalnızca CPUExecutionProvider.
      - 'oto' : TIDLExecutionProvider ve artifacts klasörü varsa 'tidl', yoksa 'cpu'.
    """
    import onnxruntime as ort

    mevcut = ort.get_available_providers()
    artifacts_hazir = artifacts_dizini.is_dir() and any(artifacts_dizini.iterdir())

    if saglayici == "oto":
        secilen = "tidl" if ("TIDLExecutionProvider" in mevcut and artifacts_hazir) else "cpu"
    else:
        secilen = saglayici

    if secilen not in ("tidl", "cpu"):
        raise ValueError(f"Geçersiz sağlayıcı: {secilen}")

    ayarlar = ort.SessionOptions()
    ayarlar.log_severity_level = 3

    if secilen == "tidl":
        if "TIDLExecutionProvider" not in mevcut:
            raise RuntimeError(
                f"TIDLExecutionProvider bulunamadı (mevcut: {mevcut}). "
                "Kartta root yetkisi ve 'source /opt/t3-edgeai-env' gereklidir."
            )
        if not artifacts_hazir:
            raise FileNotFoundError(
                f"TIDL derleme çıktıları bulunamadı: {artifacts_dizini}. "
                "Önce training/tidl_derle.py ile derleyin."
            )
        tidl_secenek = {
            "artifacts_folder": str(artifacts_dizini),
            "debug_level": 0,
        }
        if os.environ.get("TIDL_TOOLS_PATH"):
            tidl_secenek["tidl_tools_path"] = os.environ["TIDL_TOOLS_PATH"]
        oturum = ort.InferenceSession(
            str(model_yolu),
            providers=["TIDLExecutionProvider", "CPUExecutionProvider"],
            provider_options=[tidl_secenek, {}],
            sess_options=ayarlar,
        )
        return oturum, "tidl"

    oturum = ort.InferenceSession(
        str(model_yolu),
        providers=["CPUExecutionProvider"],
        sess_options=ayarlar,
    )
    return oturum, "cpu"


class TitresimSiniflandirici:
    """Ham titreşim penceresinden uçtan uca arıza sınıfı tahmini yapar."""

    def __init__(self, model_dizini: Path, saglayici: str = "oto"):
        self.model_dizini = Path(model_dizini)
        bilgi_yolu = self.model_dizini / "model_bilgisi.json"
        if not bilgi_yolu.is_file():
            raise FileNotFoundError(f"model_bilgisi.json bulunamadı: {bilgi_yolu}")

        self.bilgi: dict[str, Any] = json.loads(bilgi_yolu.read_text(encoding="utf-8"))
        self.siniflar: list[str] = list(self.bilgi.get("siniflar", SINIFLAR))
        self.log_ort: float = float(self.bilgi["log_ort"])
        self.log_std: float = float(self.bilgi["log_std"])

        model_yolu = self.model_dizini / self.bilgi["model_dosyasi"]
        artifacts_dizini = self.model_dizini / "artifacts"
        self.oturum, self.aktif_saglayici = oturum_olustur(model_yolu, artifacts_dizini, saglayici)
        self.giris_adi = self.oturum.get_inputs()[0].name
        self.cikis_adi = self.oturum.get_outputs()[0].name

        # Isınma çıkarımı (ilk çağrı bellek ayırma/graph hazırlık yükünü ayırmak için)
        sifir = np.zeros((1, 3, 64, 64), dtype=np.float32)
        self.oturum.run([self.cikis_adi], {self.giris_adi: sifir})

    def tahmin_et(self, sinyal: np.ndarray, duragan_esigi_g: float = 0.015) -> dict[str, Any]:
        """Tek bir 2048 örneklik pencere için uçtan uca ön işleme + çıkarım yapar."""
        t0 = time.perf_counter()
        x = np.asarray(sinyal, dtype=np.float32).reshape(-1)
        rms_g = float(np.std(x))
        spektrogram = spektrogram_olustur(x, self.log_ort, self.log_std)
        girdi = spektrogram[None, :, :, :]
        t_on_isleme_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        logitler = self.oturum.run([self.cikis_adi], {self.giris_adi: girdi})[0][0]
        t_model_ms = (time.perf_counter() - t1) * 1000.0

        olasiliklar = softmax(logitler)
        duragan = duragan_esigi_g > 0.0 and rms_g < duragan_esigi_g
        if duragan:
            sinif_no = self.siniflar.index("normal") if "normal" in self.siniflar else 0
            sinif_adi = self.siniflar[sinif_no]
            etiket_tr = "Normal (Durağan / Düşük Titreşim)"
            olasilik_haritasi = {ad: (0.99 if ad == sinif_adi else round(0.01 / max(len(self.siniflar) - 1, 1), 4)) for ad in self.siniflar}
            guven = 0.99
        else:
            sinif_no = int(np.argmax(olasiliklar))
            sinif_adi = self.siniflar[sinif_no]
            etiket_tr = SINIF_ETIKETLERI_TR.get(sinif_adi, sinif_adi)
            olasilik_haritasi = {ad: float(olasiliklar[i]) for i, ad in enumerate(self.siniflar)}
            guven = float(olasiliklar[sinif_no])

        toplam_ms = (time.perf_counter() - t0) * 1000.0

        return {
            "sinif_no": sinif_no,
            "sinif_adi": sinif_adi,
            "etiket_tr": etiket_tr,
            "guven": guven,
            "rms_g": rms_g,
            "duragan": duragan,
            "olasiliklar": olasilik_haritasi,
            "on_isleme_ms": t_on_isleme_ms,
            "model_ms": t_model_ms,
            "toplam_ms": toplam_ms,
            "saglayici": self.aktif_saglayici,
            "spektrogram": spektrogram[0],
        }

    def dosyadan_tahmin_et(self, dosya_yolu: Path) -> dict[str, Any]:
        sinyal = sinyal_oku(dosya_yolu)
        return self.tahmin_et(sinyal)
