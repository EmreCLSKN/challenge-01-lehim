"""Asama 1B: YOLOX-nano-lite / YOLOX-tiny-lite (ONNX / TIDL 11.0) arac tespit motoru.

Hedef COCO siniflari: bicycle (1), car (2), motorcycle (3), bus (5), truck (7).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from poz_motoru import letterbox_uint8

log = logging.getLogger("azizvision.arac_motoru")

ARAC_SINIFLARI: Dict[int, str] = {
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}


@dataclass
class AracTespiti:
    bbox: Tuple[float, float, float, float]  # x1, y1, x2, y2
    skor: float
    sinif_adi: str

    @property
    def taban_orta(self) -> Tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return (0.5 * (x1 + x2), float(y2))


class AracMotoru:
    """YOLOX arac tespiti ONNX/TIDL sarmalayicisi."""

    def __init__(
        self,
        onnx_yolu: Optional[str | Path] = None,
        tidl_dizin: Optional[str | Path] = None,
        girdi_boyut: int = 416,
        skor_esigi: float = 0.35,
        cpu_only: bool = False,
        c7x_cekirdek: Optional[int] = None,
    ) -> None:
        self.c7x_cekirdek = c7x_cekirdek  # TIDL core_number (1 veya 2); None -> varsayilan
        self.girdi_boyut = girdi_boyut
        self.skor_esigi = skor_esigi
        self.sess = None
        self.aktif_saglayici = "none"
        self.girdi_adi = ""
        self.girdi_dtype = np.uint8

        if onnx_yolu and Path(onnx_yolu).is_file():
            self._oturum_ac(Path(onnx_yolu), Path(tidl_dizin) if tidl_dizin else None, cpu_only)

    def _oturum_ac(self, onnx_yolu: Path, tidl_dizin: Optional[Path], cpu_only: bool) -> None:
        import onnxruntime as ort

        mevcut = set(ort.get_available_providers())
        providers: List[str] = []
        provider_options: List[dict] = []
        if not cpu_only and "TIDLExecutionProvider" in mevcut and tidl_dizin and tidl_dizin.is_dir():
            providers.append("TIDLExecutionProvider")
            secenek = {"tidl_tools_path": "", "artifacts_folder": str(tidl_dizin)}
            if self.c7x_cekirdek is not None:
                secenek["core_number"] = str(int(self.c7x_cekirdek))
            provider_options.append(secenek)
        providers.append("CPUExecutionProvider")
        provider_options.append({})
        so = ort.SessionOptions()
        if providers[0] == "TIDLExecutionProvider":
            # Tum dugumler C7x'te (283/283); bos CPU is parcacigi havuzu A53 cekirdeklerini calmasin.
            so.intra_op_num_threads = 1
            so.inter_op_num_threads = 1
            so.add_session_config_entry("session.intra_op.allow_spinning", "0")
        try:
            self.sess = ort.InferenceSession(
                str(onnx_yolu), sess_options=so, providers=providers, provider_options=provider_options
            )
        except Exception as hata:  # TIDL acilamadi (ornegin root degil): CPU'ya dus
            if providers[0] != "TIDLExecutionProvider":
                raise
            log.warning("TIDL oturumu acilamadi (%s); CPU'ya dusuluyor", str(hata)[:120])
            self.sess = ort.InferenceSession(str(onnx_yolu), providers=["CPUExecutionProvider"])
        self.aktif_saglayici = self.sess.get_providers()[0]
        inp = self.sess.get_inputs()[0]
        self.girdi_adi = inp.name
        self.girdi_dtype = np.uint8 if "uint8" in inp.type else np.float32
        log.info("AracMotoru aktif saglayici: %s (%s)", self.aktif_saglayici, onnx_yolu.name)

    def tespit_et(self, bgr_goruntu: np.ndarray) -> List[AracTespiti]:
        if self.sess is None:
            return []
        tuval, olcek, (px, py) = letterbox_uint8(bgr_goruntu, self.girdi_boyut)
        # TI YOLOX BGR bekler: RGB'ye cevirme.
        x = np.transpose(tuval, (2, 0, 1))[None, ...]
        x = x.astype(np.float32) if self.girdi_dtype == np.float32 else x.astype(np.uint8)

        ciktilar = self.sess.run(None, {self.girdi_adi: x})
        ham = np.asarray(ciktilar[0], dtype=np.float32)
        if ham.ndim == 3:
            ham = ham[0]
        etiketler: Optional[np.ndarray] = None
        if len(ciktilar) >= 2 and ham.ndim == 2 and ham.shape[1] == 5:
            et = np.asarray(ciktilar[1])
            if et.ndim == 2:
                et = et[0]
            etiketler = et
        elif ham.ndim != 2 or ham.shape[1] < 6:
            return []

        sonuclar: List[AracTespiti] = []
        # Esik ve sinif filtresi once vektorel: Python dongusu yalniz gecen birkac satiri gezer
        # (yuzlerce satirlik dongu GIL'i tutup canli hatti bekletiyordu). Sonuc eski donguyle ayni.
        sinif_sutun = np.asarray(etiketler, dtype=np.float64) if etiketler is not None else ham[:, 5].astype(np.float64)
        siniflar = np.rint(sinif_sutun).astype(np.int64)
        gecen = (ham[:, 4] >= self.skor_esigi) & np.isin(siniflar, list(ARAC_SINIFLARI.keys()))
        for idx in np.flatnonzero(gecen).tolist():
            satir = ham[idx]
            skor = float(satir[4])
            sinif_id = int(siniflar[idx])
            x1 = float((satir[0] - px) / olcek)
            y1 = float((satir[1] - py) / olcek)
            x2 = float((satir[2] - px) / olcek)
            y2 = float((satir[3] - py) / olcek)
            sonuclar.append(AracTespiti(bbox=(x1, y1, x2, y2), skor=skor, sinif_adi=ARAC_SINIFLARI[sinif_id]))
        return sonuclar
