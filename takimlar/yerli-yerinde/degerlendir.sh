#!/usr/bin/env bash
set -euo pipefail
cd "${TAKIM_DIZINI:-$(dirname "$0")}"
python3 src/evaluate.py --test-seti "${TEST_SETI:-test-seti}" --sonuc "${CIKTI_DIZINI:-.}/sonuc.json"
