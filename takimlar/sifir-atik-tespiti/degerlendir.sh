#!/usr/bin/env bash
# olcum/calistir.py tarafindan calistirilir (root, internetsiz). Cikarim C7x'te, CPU isleri 0. ve 1. cekirdekte.
set -euo pipefail
cd "$(dirname "$0")"
if [ -z "${SDK:-}${SOC:-}" ] && [ -f /opt/t3-edgeai-env ]; then set +u; source /opt/t3-edgeai-env; set -u; fi
taskset -c 0,1 python3 src/degerlendir.py --test-seti "${TEST_SETI:-test-seti}" --model model --sonuc "${CIKTI_DIZINI:-.}/sonuc.json" --cihaz c7x || {
  echo "[UYARI] C7x ile calistirilamadi; CPU yedegine geciliyor (sonuc hizlandirici olmadan olculdu)." >&2
  taskset -c 0,1 python3 src/degerlendir.py --test-seti "${TEST_SETI:-test-seti}" --model model --sonuc "${CIKTI_DIZINI:-.}/sonuc.json" --cihaz cpu
}
