#!/usr/bin/env bash
# Değerlendirme betiği: olcum/calistir.py bu dosyayı takım klasöründe, internetsiz çalıştırır.
# Model test-seti/ içindeki kare kesitlerini sınıflandırır; sonuç $CIKTI_DIZINI/sonuc.json'a yazılır.
# Kartta TIDL hızlandırıcısı kullanılır, aynı model CPU'da da çalıştırılıp ek_metrikler'e yazılır.
set -euo pipefail

TEST_SETI="${TEST_SETI:-test-seti}"
CIKTI_DIZINI="${CIKTI_DIZINI:-cikti}"

python3 src/degerlendir.py --test-seti "$TEST_SETI" --sonuc "$CIKTI_DIZINI/sonuc.json"
