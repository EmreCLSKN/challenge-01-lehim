#!/usr/bin/env bash
# Değerlendirme betiği. olcum/calistir.py bu dosyayı takım klasöründe, internetsiz ve root olarak
# çalıştırır (ayrıntılar: olcum/README.md). Gereken her şey repoda hazırdır: derlenmiş TIDL modeli
# model/ altında, ek Python paketi ya da indirme yoktur.
#
# Modeli test-seti/ ile TIDL hızlandırıcısında çalıştırır; $CIKTI_DIZINI/sonuc.json'a mAP@0.5, FPS ve
# gecikmeyi, $CIKTI_DIZINI/tahminler.json'a görüntü başına tespitleri yazar.
#
# Elle (repo kökünden olmadan, takım klasöründe):  sudo bash -c 'source /opt/t3-edgeai-env && ./degerlendir.sh'
# Yalnız CPU ile karşılaştırma için:                HIZLANDIRICI=cpu ./degerlendir.sh
set -euo pipefail

TAKIM_DIZINI="${TAKIM_DIZINI:-$(cd "$(dirname "$0")" && pwd)}"
TEST_SETI="${TEST_SETI:-$TAKIM_DIZINI/test-seti}"
CIKTI_DIZINI="${CIKTI_DIZINI:-$TAKIM_DIZINI/cikti}"
HIZLANDIRICI="${HIZLANDIRICI:-tidl}"

cd "$TAKIM_DIZINI"
python3 src/degerlendir.py --test-seti "$TEST_SETI" --cikti "$CIKTI_DIZINI" --hizlandirici "$HIZLANDIRICI"
