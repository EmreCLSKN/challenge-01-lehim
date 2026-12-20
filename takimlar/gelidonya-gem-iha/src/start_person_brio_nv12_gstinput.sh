#!/usr/bin/env bash
set -euo pipefail
if [[ $(id -u) -ne 0 ]]; then
  echo 'Run with sudo' >&2
  exit 1
fi
source /opt/t3-edgeai-env
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec python3 -u "$script_dir/live_person_brio_nv12_gstinput.py" --model "$script_dir/../model/person_yolox_s_lite_sdk11" "$@"
