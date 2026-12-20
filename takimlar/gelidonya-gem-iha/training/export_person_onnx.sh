#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"

: "${TI_MMDET_ROOT:=$HOME/edgeai-tensorlab-r11.0/edgeai-mmdetection}"
: "${TI_MMDEPLOY_ROOT:=$HOME/edgeai-tensorlab-r11.0/edgeai-mmdeploy}"
: "${TI_MODELOPT_ROOT:=$HOME/edgeai-tensorlab-r11.0/edgeai-modeloptimization/torchmodelopt}"
: "${PERSON_WORK_DIR:=$HOME/training_runs/person-yolox-s-lite-20261218}"
: "${TRAIN_VENV:=$HOME/.venvs/gemstone-train}"
: "${CHECKPOINT:?Set CHECKPOINT to the selected best .pth checkpoint}"
: "${EXPORT_IMAGE:?Set EXPORT_IMAGE to a representative person image}"

TRAIN_CONFIG="$PERSON_WORK_DIR/person_resolved.py"
EXPORT_DIR="${EXPORT_DIR:-$PERSON_WORK_DIR/export/tidl}"
DEPLOY_CONFIG="$TI_MMDEPLOY_ROOT/configs/mmdet/detection/detection_onnxruntime_static.py"

for required in \
  "$TI_MMDET_ROOT/tools/torch2onnx.py" \
  "$DEPLOY_CONFIG" \
  "$TRAIN_CONFIG" \
  "$CHECKPOINT" \
  "$EXPORT_IMAGE"; do
  if [[ ! -f "$required" ]]; then
    echo "Required export input not found: $required" >&2
    exit 2
  fi
done
if [[ ! -x "$TRAIN_VENV/bin/python" ]]; then
  echo "Python virtual environment not found: $TRAIN_VENV" >&2
  exit 2
fi

source "$TRAIN_VENV/bin/activate"
mkdir -p "$EXPORT_DIR"
export ROAD_DAMAGE_EXPORT_MODE=1
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
# MMEngine 0.10 checkpoints contain Python metadata; PyTorch 2.6+ otherwise
# defaults to weights-only loading. Only pass checkpoints from trusted sources.
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD="${TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD:-1}"
export PYTHONPATH="$SCRIPT_DIR/ti_compat:$SCRIPT_DIR:$TI_MMDEPLOY_ROOT:$TI_MMDET_ROOT:$TI_MODELOPT_ROOT${PYTHONPATH:+:$PYTHONPATH}"

cd "$TI_MMDET_ROOT"
python -u tools/torch2onnx.py \
  "$DEPLOY_CONFIG" \
  "$TRAIN_CONFIG" \
  "$CHECKPOINT" \
  "$EXPORT_IMAGE" \
  --work-dir "$EXPORT_DIR" \
  --device cpu \
  --model-surgery 1

echo "Export complete. Inspect ONNX and TIDL metadata in: $EXPORT_DIR"
echo "This export still needs compilation for the exact Gemstone O1 software release."

