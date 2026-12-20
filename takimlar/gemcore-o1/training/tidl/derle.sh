#!/bin/bash
# v8 (g=16/24/32) -> TIDL 16 bit (2026-12-09). v7 ile ayni zincir: hazirla (esit olcek + ham + ArgMax) ->
# onnx sekil cikarimi + onnxsim -> ../v6c/derle.py (r1100 am67a 11.00 araclari; ~/tidl/tidl_tools ESKI, kullanma)
# -> tidl_dogrula benzeri PC emulasyonu. Kalibrasyon: O1 CM3W kareleri (20261209_103222, egitimde de var; yalniz olcek).
set -e
cd "$(dirname "$0")"
export TIDL_TOOLS_PATH=$HOME/tidl/r1100/tidl_tools
export LD_LIBRARY_PATH=$TIDL_TOOLS_PATH:${LD_LIBRARY_PATH:-}
KAL=$HOME/Masaüstü/mebSerit/veri/o1/20261209_103222
MINI_640=1 $HOME/.local/share/meb-egitim-venv/bin/python hazirla.py
for g in ${GLER:-16 24 32}; do
  m=model_v8_g${g}_esit_hamarg.onnx
  [ -f $m ] || { echo "yok: $m"; continue; }
  $HOME/tidl/venv/bin/python - "$m" <<'EOF'
import sys, onnx, onnxsim
from onnx import shape_inference
m = shape_inference.infer_shapes(onnx.load(sys.argv[1]))
m, ok = onnxsim.simplify(m)
assert ok, "onnxsim dogrulamasi gecmedi"
onnx.save(m, sys.argv[1]); print("sadelesti:", sys.argv[1])
EOF
  BIT=16 HAM=1 $HOME/tidl/venv/bin/python ../v6c/derle.py "$m" "$KAL" "art_g${g}_16" > "derle_g${g}_16.log" 2>&1
  tail -1 "derle_g${g}_16.log"
done
