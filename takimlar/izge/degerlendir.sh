#!/usr/bin/env bash
# Use bundled weights and test data.
set -euo pipefail
: "${TAKIM_DIZINI:?}" "${TEST_SETI:?}" "${CIKTI_DIZINI:?}"
set -- --model "$TAKIM_DIZINI/model/durus.onnx" --test-seti "$TEST_SETI" --cikti "$CIKTI_DIZINI"
if [[ -d "$TAKIM_DIZINI/model/tidl" ]]; then
  set -- "$@" --tidl "$TAKIM_DIZINI/model/tidl"
fi
if [[ -d "$TAKIM_DIZINI/.jury-runtime" ]]; then
  export PYTHONPATH="$TAKIM_DIZINI/.jury-runtime"
fi
exec python3 "$TAKIM_DIZINI/src/evaluate.py" "$@"
