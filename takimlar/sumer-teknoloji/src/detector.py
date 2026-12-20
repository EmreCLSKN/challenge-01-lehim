"""Live anomaly detection: per source IP, the feature sequence of the last T windows -> 1D CNN (ONNX).

Inference backends, in order of preference:
  1. onnxruntime + TIDLExecutionProvider (C7x/MMA accelerator; needs model/tidl_artifacts)
  2. onnxruntime + CPUExecutionProvider (no artifacts / TIDL could not be opened)
  3. No model at all: rule-based fallback in rules.py

Preprocessing (CPU): z = (log1p(x) - mean) / std, input NCHW [1, F, 1, T]. Identical to how sequences are
built for training (training/dataset.py): missing windows are zeros, one decision for every IP that has
traffic in the latest window.
"""
from __future__ import annotations

import json
import os
import time
from collections import deque

import numpy as np

from features import FEATURE_NAMES

MODEL_FILE = "ids_cnn.onnx"
PREPROCESSING_FILE = "preprocessing.json"


class Detector:
    def __init__(self, model_dir: str | None, threshold: float = 0.6, max_ips: int = 64, force_cpu: bool = False):
        self.threshold = threshold
        self.max_ips = max_ips
        self.history: dict[str, dict[int, np.ndarray]] = {}   # ip -> {window_index: features}
        self.last_seen: dict[str, int] = {}
        self.latency = deque(maxlen=2000)                     # ms, single inference
        self.inferences = 0
        self.session = None
        self.backend = "rules (no model)"
        self.classes = ["normal"]
        self.error = ""
        if not model_dir:
            return
        onnx_path = os.path.join(model_dir, MODEL_FILE)
        prep_path = os.path.join(model_dir, PREPROCESSING_FILE)
        if not (os.path.exists(onnx_path) and os.path.exists(prep_path)):
            self.error = f"model not found: {model_dir}"
            return
        prep = json.load(open(prep_path, encoding="utf-8"))
        if prep["features"] != FEATURE_NAMES:
            raise SystemExit(f"{PREPROCESSING_FILE} feature list does not match features.py; retrain the model")
        self.classes, self.T = prep["classes"], prep["T"]
        self.mean = np.array(prep["mean"], np.float32)
        self.std = np.array(prep["std"], np.float32)
        import onnxruntime as ort
        art = os.path.join(model_dir, "tidl_artifacts")
        if not force_cpu and "TIDLExecutionProvider" in ort.get_available_providers() and os.path.isdir(art):
            try:
                self.session = ort.InferenceSession(
                    onnx_path, providers=["TIDLExecutionProvider", "CPUExecutionProvider"],
                    provider_options=[{"artifacts_folder": art, "debug_level": 0}, {}],
                    sess_options=ort.SessionOptions())
                self.backend = "TIDL (C7x/MMA accelerator)"
            except Exception as e:  # noqa: BLE001
                self.error = f"could not open TIDL, fell back to CPU: {e!r}"[:300]
        if self.session is None:
            self.session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
            self.backend = "CPU (onnxruntime)"
        self.input_name = self.session.get_inputs()[0].name
        # warm-up (on TIDL the first call loads the graph)
        self.session.run(None, {self.input_name: np.zeros((1, len(FEATURE_NAMES), 1, self.T), np.float32)})

    def reset(self):
        """Clears per-IP history (in evaluation every sample is independent)."""
        self.history.clear(); self.last_seen.clear()

    # ------------------------------------------------------------------
    def _sequence(self, ip: str, n: int) -> np.ndarray:
        h = self.history[ip]
        x = np.zeros((self.T, len(FEATURE_NAMES)), np.float32)
        for k in range(self.T):
            v = h.get(n - self.T + 1 + k)
            if v is not None:
                x[k] = v
        z = (np.log1p(np.maximum(x, 0)) - self.mean) / self.std
        return np.ascontiguousarray(z.T[None, :, None, :], dtype=np.float32)

    def classify(self, w: dict, window_len: float = 1.0) -> list[dict]:
        """Adds label/conf/probs to every IP row of the window; returns the rows that raise an alert."""
        if self.session is None:
            from rules import classify
            out = []
            for r in w["ips"]:
                r["label"], r["conf"] = classify(r)
                if r["label"] != "normal":
                    out.append(r)
            return out
        n = int(round(w["t"] / window_len))
        for r in w["ips"]:
            self.history.setdefault(r["ip"], {})[n] = np.array([r[k] for k in FEATURE_NAMES], np.float32)
            self.last_seen[r["ip"]] = n
        for ip in [ip for ip, s in self.last_seen.items() if n - s >= self.T]:   # forget idle IPs
            self.history.pop(ip, None); self.last_seen.pop(ip, None)
        for h in self.history.values():
            for k in [k for k in h if k <= n - self.T]:
                del h[k]
        alerts = []
        for i, r in enumerate(w["ips"]):
            if i >= self.max_ips:                # only the busiest max_ips IPs are scored
                r["label"], r["conf"] = "unscored", 0.0
                continue
            t0 = time.perf_counter()
            logit = self.session.run(None, {self.input_name: self._sequence(r["ip"], n)})[0][0]
            self.latency.append((time.perf_counter() - t0) * 1000)
            self.inferences += 1
            p = np.exp(logit - logit.max()); p /= p.sum()
            k = int(p.argmax())
            label = self.classes[k]
            if label != "normal" and p[k] < self.threshold:
                label, k = "normal", self.classes.index("normal")
            r["label"] = label
            r["conf"] = round(float(p[k]), 3)
            r["probs"] = [round(float(v), 3) for v in p]
            if label != "normal":
                alerts.append(r)
        return alerts

    def status(self) -> dict:
        g = np.array(self.latency) if self.latency else np.zeros(1)
        return {"backend": self.backend, "classes": list(self.classes),
                "inferences": self.inferences, "latency_mean_ms": round(float(g.mean()), 3),
                "latency_p95_ms": round(float(np.percentile(g, 95)), 3), "threshold": self.threshold,
                "error": self.error}
