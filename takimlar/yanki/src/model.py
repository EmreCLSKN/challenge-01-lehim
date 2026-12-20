"""Keyword model wrapper: two model types behind one interface (``meta.json`` "model_type").

- ``classifier``: classifier trained on a fixed keyword list (``kws_cnn.onnx``).
  Scores are softmax probabilities.
- ``embedding``: embedding model trained on many words (``kws_embedding.onnx``). Keywords
  are enrolled later from a few examples (``model/keywords.json``); the score is the
  cosine similarity, so a new keyword needs no retraining.

In both cases the first K scores (K = number of keywords) are compared with one threshold.
The submitted model is a ``classifier``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

import dsp

SCORE_METHODS = ("max", "sum")
DEFAULT_THRESHOLD_SUM = 0.859
DEFAULT_THRESHOLD_SUM_SENSITIVE = 0.809


def resolve_scoring(
    meta: dict[str, Any],
    threshold: float | None = None,
    method: str | None = None,
    sensitive: bool = False,
) -> tuple[str, float]:
    """Pick the score method and threshold: CLI > ``meta.json`` > legacy ``max``.

    The ``sum`` method keeps its own normal and sensitive thresholds.
    """
    method = method if method is not None else meta.get("score_method", "max")
    if method not in SCORE_METHODS:
        raise ValueError("score_method max veya sum olmalı")
    if meta.get("model_type", "classifier") == "embedding" and method != "max":
        raise ValueError("sum skoru yalnız softmax sınıflandırıcı için kullanılabilir")
    if threshold is None:
        if method == "sum":
            if sensitive:
                threshold = meta.get("threshold_sum_sensitive", DEFAULT_THRESHOLD_SUM_SENSITIVE)
            else:
                threshold = meta.get("threshold_sum", DEFAULT_THRESHOLD_SUM)
        else:
            threshold = meta["threshold_max"]
    threshold = float(threshold)
    if not np.isfinite(threshold):
        raise ValueError("eşik sonlu bir sayı olmalı")
    return method, threshold


def open_session(model_path: Path, artifacts_dir: Path, cpu: bool = False) -> tuple[Any, int]:
    """Open an ONNX Runtime session; return ``(session, 1 if TIDL is used else 0)``.

    The TIDL execution provider (C7x/MMA accelerator) is used when it is available and
    compiled artifacts exist; layers TIDL does not support fall back to the CPU provider.
    """
    import onnxruntime as rt

    available = rt.get_available_providers()
    has_artifacts = artifacts_dir.is_dir() and any(artifacts_dir.iterdir())
    if not cpu and "TIDLExecutionProvider" in available and has_artifacts:
        session = rt.InferenceSession(
            str(model_path),
            providers=["TIDLExecutionProvider", "CPUExecutionProvider"],
            provider_options=[{"artifacts_folder": str(artifacts_dir), "debug_level": 0}, {}],
            sess_options=rt.SessionOptions(),
        )
        return session, 1
    if not cpu:
        print(
            f"UYARI: TIDL kullanılmıyor (sağlayıcılar: {available}, artifacts: {artifacts_dir})",
            file=sys.stderr,
        )
    return rt.InferenceSession(str(model_path), providers=["CPUExecutionProvider"]), 0


class KeywordModel:
    """Load ``meta.json`` and the ONNX model from a model folder and score log-mel windows."""

    def __init__(
        self,
        model_dir: Path | str,
        threshold: float | None = None,
        method: str | None = None,
        sensitive: bool = False,
        cpu: bool = False,
    ) -> None:
        root = Path(model_dir)
        self.meta: dict[str, Any] = json.loads((root / "meta.json").read_text(encoding="utf-8"))
        self.model_type: str = self.meta.get("model_type", "classifier")
        if self.model_type == "embedding":
            enrolled = json.loads((root / "keywords.json").read_text(encoding="utf-8"))
            self.keywords: list[str] = list(enrolled["keywords"])
            self.templates = np.array(
                [enrolled["keywords"][word] for word in self.keywords], np.float32
            )
            self.threshold = float(enrolled.get("threshold", 0.75))
        else:
            self.keywords = self.meta["classes"][: self.meta["keyword_count"]]
            self.threshold = float(self.meta["threshold_max"])
        settings = dict(self.meta, threshold_max=self.threshold)
        self.method, self.threshold = resolve_scoring(settings, threshold, method, sensitive)
        onnx_file = root / self.meta.get("onnx_file", "kws_cnn.onnx")
        self.session, self.tidl = open_session(onnx_file, root / "artifacts", cpu=cpu)
        self.input_name: str = self.session.get_inputs()[0].name
        self.n_keywords = len(self.keywords)
        self.classes: list[str] = self.keywords + ["diger", "gurultu"]
        for _ in range(3):  # warm-up
            self.run(np.zeros((dsp.N_MELS, dsp.N_FRAMES), np.float32))

    @property
    def consecutive(self) -> int:
        """Windows in a row that must pass the threshold before an alarm (1 = no extra wait)."""
        return int(self.meta.get("consecutive", 1))

    def run(self, mel: np.ndarray) -> np.ndarray:
        """Run the network on one ``[N_MELS, N_FRAMES]`` log-mel and return its raw output."""
        return self.session.run(None, {self.input_name: dsp.model_input(mel)})[0][0]

    def scores(self, mel: np.ndarray) -> np.ndarray:
        """Return per-class scores; the first ``n_keywords`` entries are the keyword scores."""
        z = self.run(mel)
        if self.model_type == "embedding":
            e = z / (np.linalg.norm(z) + 1e-9)
            return self.templates @ e
        return dsp.softmax(z)
