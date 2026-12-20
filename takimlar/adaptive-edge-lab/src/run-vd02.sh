#!/usr/bin/env bash
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
[[ $# -ge 1 ]] || { echo "Usage: bash run-vd02.sh MODEL_PACKAGE.zip [--video input.mp4] [flags...]" >&2; exit 2; }
model="$(realpath -- "$1")"; shift
[[ "$(uname -m)" == aarch64 ]] || { echo "ERROR: run on AM67A O1 aarch64" >&2; exit 2; }
[[ -r /opt/t3-edgeai-env ]] || { echo "ERROR: SDK environment /opt/t3-edgeai-env missing" >&2; exit 2; }
if [[ "$(id -u)" == 0 ]]; then runner=(); else
  sudo -n true || { echo "ERROR: authorized noninteractive sudo unavailable. Do not change SDK." >&2; exit 2; }
  runner=(sudo -n)
fi
out="${GEMSTONE_OUTPUT_DIR:-$HOME/Gemstone_VD02_$(date +%Y%m%d_%H%M%S)}"
mkdir -- "$out"
if [[ -f "$model" ]]; then
  bundle="$out/model_bundle"
  python3 - "$model" "$bundle" <<'PY2'
import sys,zipfile
from pathlib import Path
a,b=map(Path,sys.argv[1:])
b.mkdir()
with zipfile.ZipFile(a) as z:
    for i in z.infolist():
        dst=(b/i.filename).resolve()
        if b.resolve() not in dst.parents and dst!=b.resolve():raise ValueError('Unsafe ZIP path')
    assert 'model/vd02_416_uint8.onnx' in z.namelist()
    z.extractall(b)
PY2
elif [[ -d "$model" ]]; then bundle="$model"
else echo 'ERROR: model ZIP or directory missing'; exit 2; fi
[[ -f "$bundle/model/vd02_416_uint8.onnx" && -d "$bundle/artifacts" ]] || { echo "ERROR: incomplete Colab bundle" >&2; exit 2; }
echo "OUTPUT_DIR $out"
"${runner[@]}" bash -c 'set -e; source /opt/t3-edgeai-env; export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1; exec timeout -k 10s "${GEMSTONE_TIMEOUT:-900}s" python3 -u "$@"' gemstone "$here/vd02_o1.py" --root "$bundle" --output "$out" --views three --io-mode pipeline --decode-mode grab --neighbors "$@" 2>&1 | tee "$out/board.log"
python3 "$here/verify_vd02.py" "$out" "$out.zip"
echo "Capture: $out.zip"
