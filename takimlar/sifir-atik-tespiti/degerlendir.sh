#!/usr/bin/env bash
# Değerlendirme betiği: olcum/calistir.py tarafından takım klasöründe çalıştırılır.
# Ortam: TAKIM_DIZINI, TEST_SETI, CIKTI_DIZINI. Sonuç: $CIKTI_DIZINI/sonuc.json
set -euo pipefail
cd "${TAKIM_DIZINI:-$(dirname "$0")}"
TEST_SETI="${TEST_SETI:-test-seti}"
CIKTI_DIZINI="${CIKTI_DIZINI:-.}"
mkdir -p "$CIKTI_DIZINI"
python3 src/degerlendir.py --test-seti "$TEST_SETI" --model model --cikti "$CIKTI_DIZINI/sonuc.json"
