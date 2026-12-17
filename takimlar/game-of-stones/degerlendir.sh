#!/usr/bin/env bash
# Değerlendirme betiği. olcum/calistir.py bu dosyayı takım klasöründe çalıştırır
# (ayrıntılar: olcum/README.md). Internetsiz çalışır.
#
# Ortam değişkenleri (olcum/calistir.py tanımlar; yerel denemede boşsa varsayılanlar kullanılır):
#   TAKIM_DIZINI   takım klasörü            (varsayılan: bu betiğin klasörü)
#   TEST_SETI      test-seti/ klasörü       (varsayılan: $TAKIM_DIZINI/test-seti)
#   CIKTI_DIZINI   sonuc.json'ın yazılacağı klasör (varsayılan: $TAKIM_DIZINI/cikti)
#   ESIK_DOSYASI   isteğe bağlı: model/esik.json yolu (varsayılan: $TAKIM_DIZINI/model/esik.json)
set -euo pipefail

TAKIM_DIZINI="${TAKIM_DIZINI:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
TEST_SETI="${TEST_SETI:-$TAKIM_DIZINI/test-seti}"
CIKTI_DIZINI="${CIKTI_DIZINI:-$TAKIM_DIZINI/cikti}"
export TAKIM_DIZINI TEST_SETI CIKTI_DIZINI
mkdir -p "$CIKTI_DIZINI"

cd "$TAKIM_DIZINI"
exec python3 "$TAKIM_DIZINI/src/degerlendir.py"
