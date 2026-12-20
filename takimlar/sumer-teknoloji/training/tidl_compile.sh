#!/bin/bash
# Compiles the ONNX model for TIDL (on the PC, in Docker). Tools matching the board's TIDL version: 11_00_06_00.
#
#   bash tidl_compile.sh <data.npz, path relative to the repo root> [container]
# Output: <repo>/model/tidl_artifacts/
#
# The container (default name: wireguardia-tidl, see docker/compose.yaml) must have the repo mounted at $WORKSPACE (default /workspace) and
# edgeai-tidl-tools + tidl_tools 11_00_06_00 installed; see docker/ for the image.
# (Run it with --shm-size=8g: TIDL calibration uses shared memory and fails with "Bus error" on the 64 MB default.)
set -euo pipefail
DATA=${1:?data.npz}
CONTAINER=${2:-wireguardia-tidl}
WORKSPACE=${WORKSPACE:-/workspace}
MSYS_NO_PATHCONV=1 docker exec -e WS="$WORKSPACE" -e DATA="$DATA" "$CONTAINER" bash -c '
  export SOC=am67a TIDL_TOOLS_PATH=${TIDL_TOOLS_PATH:-/opt/tt_11_00_06_00/tidl_tools}
  export LD_LIBRARY_PATH=$TIDL_TOOLS_PATH:/opt/edgeai-tidl-tools/tools/osrt_deps:/opt/edgeai-tidl-tools/tools/osrt_deps/opencv_4.2.0_x86_u22/opencv
  cd "$WS/model" && python3 -u "$WS/training/tidl_compile.py" --model ids_cnn.onnx --preprocessing preprocessing.json \
     --data "$WS/$DATA" --output "$WS/model/tidl_artifacts" > /tmp/tidl_compile.log 2>&1 || true
  grep -a compiled /tmp/tidl_compile.log && rm -rf "$WS/model/tidl_artifacts/tempDir" && ls -la "$WS/model/tidl_artifacts"'
