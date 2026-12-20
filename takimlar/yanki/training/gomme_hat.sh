#!/usr/bin/env bash
# Hedef dışı MSWC kelimeleriyle gömme ön eğitimi; çıktı kaynağı boş olmalı.
# MSWC=data/mswc/tr/tr SPLITS=data/mswc/tr/tr_splits.csv bash training/gomme_hat.sh
set -euo pipefail
cd "$(dirname "$0")/.."
: "${MSWC:?MSWC klasörü}"
: "${SPLITS:?MSWC tr_splits.csv}"
KAYNAK_GOMME="${KAYNAK_GOMME:-kaynak_gomme}"
VERI_GOMME="${VERI_GOMME:-training/veri_gomme}"
MODEL_GOMME="${MODEL_GOMME:-training/modeller/gomme}"
EN_AZ="${EN_AZ:-30}"
EN_COK="${EN_COK:-120}"
# Boş HARIC_KOKLER açıkça verilirse bütün kökler kabul edilir.
HARIC_KOKLER="${HARIC_KOKLER-yardım,acil,kaza,düştü,tehlike,kurtar,yangın}"

echo "== 1 MSWC gömme kaynağı"
python3 training/gomme_kaynak.py --mswc "$MSWC" --splits "$SPLITS" \
  --cikti "$KAYNAK_GOMME" --en-az "$EN_AZ" --en-cok "$EN_COK" \
  --haric-kokler "$HARIC_KOKLER" --is-sayisi 6

echo "== 2 gömme eğitim verisi"
# Kaynakta en az klip filtresi uygulandı; konuşmacı test ayrımından sonra tekrar 40 klip isteme.
python3 training/veri_hazirla.py --kaynak "$KAYNAK_GOMME" --tum-kelimeler \
  --tekrar 1 --egitim "$VERI_GOMME" --is-sayisi 6 --en-az 1 --sinif-en-cok "$EN_COK"

echo "== 3 gömme eğitimi"
OMP_NUM_THREADS=6 python3 training/egit_gomme.py --veri "$VERI_GOMME" \
  --model "$MODEL_GOMME" --agirlik-kaydet "$MODEL_GOMME/gomme.pt"

echo "bitti: $MODEL_GOMME/kws_gomme.onnx"
echo "ince ayar: --govde-agirlik $MODEL_GOMME/gomme.pt --dondur-donem 3"
