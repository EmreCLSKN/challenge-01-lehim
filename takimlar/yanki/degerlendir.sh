#!/usr/bin/env bash
# Değerlendirme betiği. olcum/calistir.py bu dosyayı takım klasöründe, internetsiz ve root
# olarak çalıştırır (ayrıntılar: olcum/README.md).
#
# Tanımlı ortam değişkenleri:
#   TAKIM_DIZINI   takım klasörünün çalışma kopyası (betik bu klasörde başlar)
#   TEST_SETI      test-seti/ klasörünün yolu
#   CIKTI_DIZINI   sonuçların yazılacağı klasör
#
# Betik modeli TEST_SETI'ndeki veriyle çalıştırır; CIKTI_DIZINI altına sonuc.json,
# det.csv (eşik taraması) ve ornekler.csv (klip başına olasılıklar) yazar.
# Elle çalıştırıldığında ortam değişkenleri tanımlı değilse takım klasöründeki test-seti/
# kullanılır ve çıktılar cikti/ altına yazılır. Ek seçenekler src/evaluate.py'ye geçer
# (ör. --sensitive, --cpu).
set -euo pipefail

cd "${TAKIM_DIZINI:-$(dirname "$0")}"
TEST_SETI="${TEST_SETI:-test-seti}"
CIKTI_DIZINI="${CIKTI_DIZINI:-cikti}"

python3 src/evaluate.py \
  --test-set "$TEST_SETI" \
  --output-dir "$CIKTI_DIZINI" \
  --model-dir model \
  "$@"
