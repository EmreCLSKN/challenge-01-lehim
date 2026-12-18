"""Karar katmanı: enerji skoru + DOA eşlemesi.

Model 4 sınıf görür; karar katmanı bunu kullanıcıya dönük kararlara çevirir:
  pet / cam / metal -> "DOA'ya uygun"
  kagit-karton      -> "mavi kutuya"
  enerji skoru eşiğin üstündeyse -> "emin değilim"
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

DOA_SINIFLARI = {"pet", "cam", "metal"}
KARAR_DOA = "DOA'ya uygun"
KARAR_MAVI = "mavi kutuya"
KARAR_EMIN_DEGIL = "emin değilim"
VARSAYILAN = {"T": 1.0, "esik": None}  # esik=None: belirsizlik reddi kapalı


def esik_yukle(yol) -> dict:
    ayar = dict(VARSAYILAN)
    yol = Path(yol)
    if yol.is_file():
        ayar.update(json.loads(yol.read_text(encoding="utf-8")))
    if not float(ayar["T"]) > 0:
        raise ValueError(f"esik.json: T pozitif olmalı, bulundu: {ayar['T']}")
    return ayar


def logsumexp(x: np.ndarray, eksen: int = -1) -> np.ndarray:
    m = np.max(x, axis=eksen, keepdims=True)
    return (m + np.log(np.sum(np.exp(x - m), axis=eksen, keepdims=True))).squeeze(eksen)


def enerji(logitler: np.ndarray, T: float = 1.0) -> np.ndarray:
    """E(x) = -T * logsumexp(logit/T). Düşük enerji = yüksek güven."""
    return -T * logsumexp(np.asarray(logitler, dtype=np.float64) / T)


def olasilik(logitler: np.ndarray, T: float = 1.0) -> np.ndarray:
    z = np.asarray(logitler, dtype=np.float64) / T
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def emin_degil_mi(e: float, esik) -> bool:
    # NaN enerjide (veya NaN eşikte) fail-closed ("emin değilim") sağlar (Issue #36);
    # önceki `e > esik` karşılaştırması NaN için False dönüp yanlış DOA kabulüne yol açabilirdi.
    # Not: `not (e <= esik)` yerine `math.isnan` kullanımı niyeti açıklar ve SonarCloud S1940'tan kaçınır.
    if esik is None:
        return False
    return bool(math.isnan(e) or math.isnan(esik) or e > esik)


def karar_ver(sinif_adi: str, e: float, esik) -> str:
    if emin_degil_mi(e, esik):
        return KARAR_EMIN_DEGIL
    return KARAR_DOA if sinif_adi in DOA_SINIFLARI else KARAR_MAVI
