#!/usr/bin/env bash
set -euo pipefail
: "${TAKIM_DIZINI:?Jüri çalışma dizini eksik}"
: "${TEST_SETI:?Jüri test dizini eksik}"
: "${CIKTI_DIZINI:?Jüri çıktı dizini eksik}"
exec python3 "$TAKIM_DIZINI/src/degerlendir.py" --team "$TAKIM_DIZINI" --data "$TEST_SETI" --output "$CIKTI_DIZINI"
