#!/usr/bin/env bash
# dosya: tidl_kart.sh — v1: kart parçalarını derler (WSL): bash tidl_kart.sh <dizi> <iş sayısı> <parçalar...>
# Çıktı: ~/sam3-tidl/<dizi>_hizli_11_00_00_00. 4 örnek, 1 tekrar: tam kalibrasyonla kartta aynı dB (19,5'e 19,3), kat kat hızlı.
# Çalışırken bu dosyayı değiştirmeyin: bash betiği satır satır okur
A=$HOME/edgeai-tensorlab/edgeai-benchmark/tools/tidl_tools_package/AM67A/11_00_00_00/tidl_tools; export D=/mnt/d/sam3-gemstone-veri TIDL_TOOLS_PATH=$A LD_LIBRARY_PATH=$A PY=$HOME/edgeai-tensorlab/.venv/.edgeai/bin/python3
export KOK=$(cd "$(dirname "$0")" && pwd) SET=$1 W=$HOME/sam3-tidl/$1_hizli_11_00_00_00; jobs=$2; shift 2; mkdir -p $W; cd $W
one() { started=$(date +%s); [ -f $1/tamam ] && { echo "$1 zaten var"; return; }; cp $D/$SET/$1.onnx $1.onnx
  nice -n 15 $PY $KOK/tidl_derle_kart.py $1.onnx $D/$SET/$1.npz $W/$1 "{$([ -f $D/$SET/$1.bit ] && echo "\"tensor_bits\":$(cat $D/$SET/$1.bit)" || echo "\"advanced_options:output_feature_16bit_names_list\":\"$(cat $D/$SET/$1.onalti)\""),\"advanced_options:calibration_iterations\":1}" > $1.log 2>&1
  code=$?; perf=$(grep -h 'total Network time' $1/tempDir/*_net/*DSP*.csv 2>/dev/null | sed 's/.*=//'); [ $code = 0 ] && grep -aq DERLEME_TAMAM $1.log && { rm -rf $W/$1/tempDir; touch $1/tamam; }
  echo "$1 cikis=$code $(( $(date +%s) - started )) sn perfsim_us=$perf $(grep -a -hE '^\| (C7x|CPU)' $1.log | awk '{printf "%s=%s ",$2,$4}')" | tee -a ozet.txt; }
export -f one; echo $* | tr ' ' '\n' | xargs -P $jobs -I{} bash -c 'one {}'
