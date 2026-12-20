#!/usr/bin/env bash
# Değerlendirme betiği. olcum/calistir.py bu dosyayı takım klasöründe, internetsiz çalıştırır
# (ayrıntılar: olcum/README.md).
#
# Tanımlı ortam değişkenleri:
#   TAKIM_DIZINI   takım klasörünün çalışma kopyası (betik bu klasörde başlar)
#   TEST_SETI      test-seti/ klasörünün yolu
#   CIKTI_DIZINI   sonuçların yazılacağı klasör
#
# Model test-seti/'ndeki her görüntüde TIDL hızlandırıcısıyla (8 bit) çalıştırılır; görüntü AUROC'u,
# piksel AUROC'u, FPS ve gecikme $CIKTI_DIZINI/sonuc.json'a, görüntü skorları tahminler.csv'ye yazılır.
# Yerel deneme için isteğe bağlı: ORNEK_SINIRI=<n> (yalnız ilk n görüntü), YALNIZ_CPU=1 (hızlandırıcısız).
set -euo pipefail
cd "${TAKIM_DIZINI:-$(dirname "$0")}"

EK=()
[ -n "${ORNEK_SINIRI:-}" ] && EK+=(--sinir "$ORNEK_SINIRI")
[ "${YALNIZ_CPU:-0}" = 1 ] && EK+=(--cpu)

python3 src/degerlendir.py --test-seti "${TEST_SETI:-test-seti}" --model model \
    --sonuc "${CIKTI_DIZINI:-cikti}/sonuc.json" "${EK[@]}"
