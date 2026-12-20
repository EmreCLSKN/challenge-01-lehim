#!/usr/bin/env bash
# Karta gidecek takim klasorunu ve arsivi uretir.
# Kullanim: 06_paketle.sh <takim-adi> <model klasoru: model.onnx model.prototxt siniflar.txt artifacts/> <test-seti> <challenge-01 klonu> <cikti klasoru> [README.md]
set -euo pipefail
TAKIM=$1; M=$2; T=$3; C=$4; O=$5; R=${6:-}; P=$(cd "$(dirname "$0")/.." && pwd); H=$O/takimlar/$TAKIM
for f in model.onnx model.prototxt siniflar.txt artifacts/subgraph_0_tidl_net.bin artifacts/subgraph_0_tidl_io_1.bin artifacts/allowedNode.txt; do [ -s "$M/$f" ] || { echo "EKSIK: $M/$f"; exit 1; }; done
[ "$(od -An -tx4 -N4 "$M/artifacts/subgraph_0_tidl_net.bin" | tr -d ' ')" = 20250429 ] || { echo "artifacts firmware ile uyumsuz"; exit 1; }
[ "$(tr -d '\r' < "$M/siniflar.txt" | sed '/^$/d')" = "$(tr -d '\r' < "$T/siniflar.txt" | sed '/^$/d')" ] || { echo "model ve test-seti siniflari farkli"; exit 1; }
[ -n "$R" ] && grep -oE '\{\{[A-Z_]+\}\}' "$R" | sort -u | paste -sd' ' | sed 's/^/README doldurulmamis alanlar: /' | grep . && [ "${TASLAK:-0}" != 1 ] && { echo "TASLAK=1 ile taslak paket uretilebilir"; exit 1; }
[ -e "$H" ] && { echo "zaten var, uzerine yazilmadi: $H"; exit 1; }
mkdir -p "$H"/{src,model/artifacts,training,test-seti,docs}
cp "$C/sablon/LICENSE" "$H/"; cp "${R:-$C/sablon/README.md}" "$H/README.md"; cp "$P/kart/degerlendir.sh" "$H/"; cp "$P"/kart/src/*.py "$H/src/"
cp "$M"/{model.onnx,model.prototxt,siniflar.txt} "$H/model/"
# yalnizca calisma zamaninin okudugu dosyalar; derleme ara ciktilari (tempDir, svg/html) tasinmaz
find "$M/artifacts" -maxdepth 1 -type f \( -name '*_tidl_net.bin' -o -name '*_tidl_io_1.bin' -o -name 'allowedNode.txt' -o -name 'onnxrtMetaData.txt' \) -exec cp {} "$H/model/artifacts/" \;
cp -r "$T"/{siniflar.txt,goruntuler,etiketler} "$H/test-seti/"; cp "$P"/egitim/*.{py,sh,txt} "$H/training/"
echo "# Referans ortamdaki paketler yeterli; ek paket gerekmiyor." > "$H/requirements.txt"; echo "# Ek sistem paketi gerekmiyor." > "$H/apt.txt"
find "$H" -name __pycache__ -prune -exec rm -rf {} +
sed -i "s#$HOME/gemstone_cop_tespit#.#g" "$H"/training/*        # kisisel yol repoya girmesin
python3 "$C/olcum/kontrol.py" --takimlar-dizini "$O/takimlar" --takim "$TAKIM" || true
tar -C "$O/takimlar" -czf "$O/$TAKIM.tar.gz" "$TAKIM"; du -h "$O/$TAKIM.tar.gz"; sha256sum "$O/$TAKIM.tar.gz"
