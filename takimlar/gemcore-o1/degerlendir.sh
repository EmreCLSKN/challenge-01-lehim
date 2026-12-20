#!/usr/bin/env bash
# Değerlendirme betiği. olcum/calistir.py bu dosyayı takım klasöründe, internetsiz ve root olarak çalıştırır.
# Tanımlı ortam değişkenleri: TAKIM_DIZINI, TEST_SETI, CIKTI_DIZINI (olcum/README.md).
# Model kartta TIDL hızlandırıcısında çalışır; metrik mIoU (640x360, 255 = yok say).
set -euo pipefail

python3 src/degerlendir.py \
    --test-seti "$TEST_SETI" \
    --model model/v8_g24.onnx \
    --sonuc "$CIKTI_DIZINI/sonuc.json"
