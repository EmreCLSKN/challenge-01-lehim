#!/usr/bin/env bash
set -euo pipefail

TAKIM_DIZINI="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

python3 "$TAKIM_DIZINI/src/degerlendir.py" \
  --test-seti "$TEST_SETI" \
  --sonuc "$CIKTI_DIZINI/sonuc.json" \
  --model-dir "$TAKIM_DIZINI/model"
