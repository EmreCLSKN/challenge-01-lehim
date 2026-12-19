#!/usr/bin/env bash
# Değerlendirme betiği (olcum/calistir.py çağırır): SAM3'ü test-seti/ ile çalıştırıp sonuc.json yazar.
# Ortam değişkenleri: TAKIM_DIZINI, TEST_SETI, CIKTI_DIZINI (olcum/README.md)
# tahminler.json: görüntü başına tespitler; aynı sonucun yeniden üretildiğini karşılaştırmak için.
set -euo pipefail

python3 src/degerlendir.py --test-seti "$TEST_SETI" \
    --sonuc "$CIKTI_DIZINI/sonuc.json" --tahminler "$CIKTI_DIZINI/tahminler.json"
