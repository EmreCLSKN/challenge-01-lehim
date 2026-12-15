#!/usr/bin/env bash
# Kurulum adımı (olcum/calistir.py, model/indir.txt indirmesinden SONRA çağırır; çalışma dizini takım klasörü).
# indir.txt dosyaları model/ altına düz indirir (alt klasör adı verilemez). TIDL derleme çıktısı
# (subgraph_*, allowedNode.txt, onnxrtMetaData.txt) ise model/artifacts/ altında olmalı: src/cikarim.py
# hızlandırıcıyı oradan yükler. Bu betik yalnız o dosyaları taşır; internet kullanmaz, modeli derlemez.
set -euo pipefail

MODEL=model
ARTIFACTS="$MODEL/artifacts"
mkdir -p "$ARTIFACTS"

tasinan=0
for dosya in "$MODEL"/subgraph_* "$MODEL"/allowedNode.txt "$MODEL"/onnxrtMetaData.txt; do
    [ -e "$dosya" ] || continue
    mv -f "$dosya" "$ARTIFACTS"/
    tasinan=$((tasinan + 1))
done

for gerekli in "$MODEL/model.onnx" "$MODEL/model_bilgisi.json"; do
    if [ ! -f "$gerekli" ]; then
        echo "HATA: $gerekli yok (model/indir.txt indirmesi tamamlanmamış)" >&2
        exit 1
    fi
done
if ! ls "$ARTIFACTS"/subgraph_*_tidl_net.bin >/dev/null 2>&1; then
    echo "HATA: $ARTIFACTS/ altında TIDL ağı (subgraph_*_tidl_net.bin) yok" >&2
    exit 1
fi
echo "kurulum.sh: $tasinan TIDL dosyası $ARTIFACTS/ altına taşındı"
