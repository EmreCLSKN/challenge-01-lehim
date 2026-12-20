#!/usr/bin/env bash
# Degerlendirme betigi. olcum/calistir.py bu dosyayi takim klasorunde calistirir.
# Modeli test-seti/ uzerinde TIDL hizlandiricisiyla calistirip $CIKTI_DIZINI/sonuc.json yazar.
#   metrik: mAP@0.5 (6 sinif), ayrica FPS ve gecikme (ortalama / p95)
set -euo pipefail

TAKIM_DIZINI="${TAKIM_DIZINI:-$(cd "$(dirname "$0")" && pwd)}"
TEST_SETI="${TEST_SETI:-$TAKIM_DIZINI/test-seti}"
CIKTI_DIZINI="${CIKTI_DIZINI:-$TAKIM_DIZINI/cikti}"

python3 "$TAKIM_DIZINI/src/degerlendir.py" \
    --test-seti "$TEST_SETI" \
    --model "$TAKIM_DIZINI/model" \
    --sonuc "$CIKTI_DIZINI/sonuc.json"
