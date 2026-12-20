#!/usr/bin/env bash
set -euo pipefail
: "${TAKIM_DIZINI:?}" "${TEST_SETI:?}" "${CIKTI_DIZINI:?}"
root="$TAKIM_DIZINI"
set -- --model "$root/model/durus.onnx" --test-seti "$TEST_SETI" --cikti "$CIKTI_DIZINI"
if [[ -d "$root/model/tidl" ]] && python3 -B -c 'import sys,numpy,onnxruntime as o; sys.exit(0 if "TIDLExecutionProvider" in o.get_available_providers() and hasattr(o.InferenceSession,"get_TI_benchmark_data") else 1)' 2>/dev/null; then
  if timeout 60 python3 -B "$root/src/evaluate.py" "$@" --tidl "$root/model/tidl"; then
    exit 0
  fi
  echo 'TIDL unavailable or incomplete. Repeating the entire evaluation on CPU.' >&2
fi
if [[ -d "$root/.jury-runtime" ]]; then
  export PYTHONPATH="$root/.jury-runtime"
fi
exec python3 -B "$root/src/evaluate.py" "$@"
