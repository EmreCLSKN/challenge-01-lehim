#!/usr/bin/env bash
# dosya: 32_kurulum_dok.sh — v1: derlenmiş parçaların C7x kurulum verisini TI'ın benzeticisine döktürür (WSL); parça başına birkaç ms
# Kullanım: bash 32_kurulum_dok.sh <canli klasörü>      çıktı: <canli klasörü>/<alt klasör>/<parça>/kurulum.bin
A=$HOME/edgeai-tensorlab/edgeai-benchmark/tools/tidl_tools_package/AM67A/11_00_00_00/tidl_tools; export LD_LIBRARY_PATH=$A; W=$HOME/sam3-tidl/kurulum_gecici; mkdir -p $W; count=0
for net in $1/*/*/subgraph_0_tidl_net.bin; do
  folder=$(dirname $net); [ "$(od -An -tx4 -j72 -N4 $net | tr -d ' ')" = 00000000 ] || continue      # zaten gömülü
  rm -f $W/*; cp $net $W/net.bin; cp $folder/subgraph_0_tidl_io_1.bin $W/io.bin; head -c 4096 /dev/zero > $W/girdi.bin
  printf 'inFileFormat = 1\nnumFrames = -1\npostProcType = 0\npostProcDataId = 0\nquantRangeUpdateFactor = -1.000000\ninData = %s/girdi.bin\noutData = "%s/cikti.bin"\nnetBinFile = %s/net.bin\nioConfigFile = %s/io.bin\nwriteTraceLevel = 0\ndebugTraceLevel = 0\ntraceDumpBaseName = "%s/veri_\nflowCtrl = 0\ninitOnly = 1\ndumpNetInitBackupData = 1\n' $W $W $W $W $W > $W/ayar.txt
  (cd $A && ./PC_dsp_test_dl_algo.out s:$W/ayar.txt > $W/gunluk.txt 2>&1) && [ -s $W/veri__persistent_data_0 ] && cp $W/veri__persistent_data_0 $folder/kurulum.bin && count=$((count + 1)) || echo "DOKULEMEDI $folder: $(tail -1 $W/gunluk.txt | cut -c1-150)"
done; echo "$count parca dokuldu"
