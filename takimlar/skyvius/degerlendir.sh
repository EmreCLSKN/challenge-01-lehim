#!/usr/bin/env bash
# Değerlendirme betiği: modeli test-seti/ ile çalıştırıp $CIKTI_DIZINI/sonuc.json yazar.
# olcum/calistir.py tarafından root olarak, /opt/t3-edgeai-env yüklü ve internetsiz çalıştırılır
# (ayrıntı: olcum/README.md). Ortam değişkenleri: TAKIM_DIZINI, TEST_SETI, CIKTI_DIZINI
set -euo pipefail

cd "${TAKIM_DIZINI:-.}"
mkdir -p "$CIKTI_DIZINI"

python3 src/degerlendir.py \
  --test-seti "$TEST_SETI" \
  --model-dizini model/meta8_n \
  --sonuc "$CIKTI_DIZINI/sonuc.json"
