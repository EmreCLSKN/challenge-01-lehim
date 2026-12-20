#!/usr/bin/env bash
set -euo pipefail
if [[ -f /opt/t3-edgeai-env ]]; then
  set +u
  # shellcheck disable=SC1091
  source /opt/t3-edgeai-env
  set -u
fi
takim_dizini="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
arsiv="$takim_dizini/model/person_yolox_s_lite_sdk11.tar.gz"
model_dizini="$takim_dizini/model/person_yolox_s_lite_sdk11"
beklenen='7c47818454d0d7ed1f9400643dfc0733f41d19692c5dc0dfc91f6ed579d94467'
test -s "$arsiv"
printf '%s  %s\n' "$beklenen" "$arsiv" | sha256sum -c -
if [[ ! -s "$model_dizini/model/person_yolox_s_lite.onnx" || ! -s "$model_dizini/artifacts/subgraph_0_tidl_net.bin" ]]; then
  tar -xzf "$arsiv" -C "$takim_dizini/model"
fi
test -s "$model_dizini/model/person_yolox_s_lite.onnx"
test -s "$model_dizini/artifacts/subgraph_0_tidl_net.bin"
test -s "$model_dizini/artifacts/subgraph_0_tidl_io_1.bin"
python3 -c 'import cv2, numpy, onnxruntime'
echo 'Model and runtime dependencies are ready.'
