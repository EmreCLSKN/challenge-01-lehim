#!/usr/bin/env bash
# Only the disposable team copy is modified. No pip, system install or network.
set -euo pipefail
cd "${TAKIM_DIZINI:?}"
python3 -I -B - <<'PY'
import hashlib
import platform
import sys
import zipfile
from pathlib import Path

if (platform.system(), platform.machine(), sys.implementation.name, sys.version_info[:2]) != (
    "Linux", "aarch64", "cpython", (3, 10)
):
    import numpy
    import onnxruntime
    sys.exit(0)

wheels = {
    "numpy-1.26.4-cp310-cp310-manylinux_2_17_aarch64.manylinux2014_aarch64.whl":
        "d209d8969599b27ad20994c8e41936ee0964e6da07478d6c35016bc386b66ad4",
    "onnxruntime-1.18.1-cp310-cp310-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl":
        "fc706eb1df06ddf55776e15a30519fb15dda7697f987a2bbda4962845e3cec05",
}
target = Path(".jury-runtime")
target.mkdir(mode=0o700)
for name, expected in wheels.items():
    path = Path("runtime") / name
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise SystemExit(f"Wheel checksum mismatch for {name}")
    with zipfile.ZipFile(path) as archive:
        archive.extractall(target)
sys.path.insert(0, str(target.resolve()))
import numpy
import onnxruntime
print("Team runtime", numpy.__version__, onnxruntime.__version__)
PY
