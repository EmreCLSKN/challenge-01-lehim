#!/usr/bin/env bash
set -euo pipefail

python3 src/degerlendir.py \
  --test-seti "$TEST_SETI" \
  --model-dizini "model" \
  --sonuc "$CIKTI_DIZINI/sonuc.json" \
  --saglayici "${BAKIMLI_SAGLAYICI:-oto}"
