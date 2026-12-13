#!/usr/bin/env bash
set -euo pipefail

python3 src/degerlendir.py \
  --test-seti "$TEST_SETI" \
  --sonuc "$CIKTI_DIZINI/sonuc.json" \
  --model-dir model
