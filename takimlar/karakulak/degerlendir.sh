#!/usr/bin/env bash
set -euo pipefail

TAKIM_DIZINI="${TAKIM_DIZINI:-$(cd "$(dirname "$0")" && pwd)}"
TEST_SETI="${TEST_SETI:-$TAKIM_DIZINI/test-seti}"
CIKTI_DIZINI="${CIKTI_DIZINI:-$TAKIM_DIZINI/cikti}"

EXTRA_ARGS=()
if [ -f /opt/t3-edgeai-env ]; then
    set -a
    # shellcheck disable=SC1091
    source /opt/t3-edgeai-env
    set +a
    if [ "${NOCTIS_ALLOW_CPU_FALLBACK:-0}" != "1" ]; then
        EXTRA_ARGS+=(--require-tidl)
    fi
elif [ "${NOCTIS_REQUIRE_TIDL:-0}" = "1" ]; then
    EXTRA_ARGS+=(--require-tidl)
fi

mkdir -p "$CIKTI_DIZINI"
exec python3 "$TAKIM_DIZINI/src/degerlendir.py" \
    --test-seti "$TEST_SETI" \
    --cikti-dizini "$CIKTI_DIZINI" \
    --model-dir "$TAKIM_DIZINI/model" \
    "${EXTRA_ARGS[@]}"
