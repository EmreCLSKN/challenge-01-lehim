"""Verify TI artifacts and profile subgraph execution."""

import hashlib
import json
from pathlib import Path


def fingerprint(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def verify(model, root):
    model, root = Path(model), Path(root)
    manifest = root / "izge.json"
    if not manifest.is_file() or manifest.is_symlink():
        raise ValueError("Missing IZGE build manifest")
    data = json.loads(manifest.read_text())
    if data.get("onnx_sha256") != fingerprint(model) or not data.get("compiled"):
        raise ValueError("Incomplete build or mismatched model")
    if data.get("soc") != "am67a" or data.get("tensor_bits") != 16:
        raise ValueError("Expected AM67A INT16 artifacts")
    actual = {}
    for f in sorted(root.rglob("*.bin")):
        if (
            not f.is_file()
            or f.is_symlink()
            or not f.stat().st_size
            or not f.resolve().is_relative_to(root.resolve())
        ):
            raise ValueError("Invalid subgraph file")
        actual[f.relative_to(root).as_posix()] = fingerprint(f)
    if not actual or actual != data.get("binaries"):
        raise ValueError("TIDL binary digest mismatch")
    return data


def session(ort, options, model, root):
    ep = "TIDLExecutionProvider"
    if ep not in ort.get_available_providers():
        raise RuntimeError("TIDL provider unavailable")
    verify(model, root)
    args = dict(tidl_tools_path="/usr", artifacts_folder=str(Path(root).resolve()), debug_level=0)
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    runtime = ort.InferenceSession(
        str(model),
        sess_options=options,
        providers=[ep, "CPUExecutionProvider"],
        provider_options=[args, {}],
    )
    runtime.disable_fallback()
    if runtime.get_providers()[0] != ep or not hasattr(runtime, "get_TI_benchmark_data"):
        raise RuntimeError("Missing TIDL provider or timing data")
    return runtime


class Profile:
    def __init__(self):
        self.last = None
        self.calls = 0
        self.times = []

    def read(self, runtime):
        row = runtime.get_TI_benchmark_data()
        keys = sorted(k for k in row if k.startswith("ts:subgraph_") and k.endswith("_proc_start"))
        stamps = tuple(row[k] for k in keys)
        durations = [row[k[:-5] + "end"] - row[k] for k in keys]
        if (
            not keys
            or min(durations) <= 0
            or (
                self.last is not None
                and (
                    len(stamps) != len(self.last) or any(n <= p for n, p in zip(stamps, self.last))
                )
            )
        ):
            raise RuntimeError("No fresh TI subgraph execution detected")
        self.last = stamps
        self.calls += 1
        self.times.append(sum(durations) / 1e6)
        return self.times[-1]
