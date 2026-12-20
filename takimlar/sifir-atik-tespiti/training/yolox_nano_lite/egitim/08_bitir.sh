#!/usr/bin/env bash
# Egitim sonrasi: en iyi agirlik -> ONNX -> PyTorch karsilastirma -> TIDL derleme -> float ve C7x emulasyonu ile test.
# Kullanim: 08_bitir.sh <agirlik.pth> <cikti klasoru> <derleme python (onnxruntime-tidl)> [kare=12] [iterasyon=12]
set -euo pipefail
W=$1; D=$2; V=$3; K=${4:-12}; I=${5:-12}; P=$(cd "$(dirname "$0")/.." && pwd); C=$P/egitim/yolox_nano_lite_cop.py; H=$P/veri/hazir; mkdir -p "$D"; cd "$P"
export SOC=am67a TIDL_TOOLS_PATH=$P/araclar/tidl_tools; T="env LD_LIBRARY_PATH=$TIDL_TOOLS_PATH $V"
cp "$W" "$D/agirlik.pth"; cp "$H/test-seti/siniflar.txt" "$D/"
ortam/bin/python egitim/04_disa_aktar.py "$C" "$D/agirlik.pth" model/coco/*model.onnx model/coco/*model.prototxt "$D/model.onnx" > "$D/04.log" 2>&1 || { tail -5 "$D/04.log"; exit 1; }
$T egitim/onnx_kontrol.py "$D/model.onnx"
dege() { $T kart/src/degerlendir.py --test-seti "$H/test-seti" --model "$D" --sonuc "$D/test_$1.json" --cihaz $1 > "$D/test_$1.log" 2>&1 || { echo "HATA test_$1"; tail -3 "$D/test_$1.log"; return 1; }; echo "$1 $(tr -d '\n ' < "$D/test_$1.json")"; }
# derlemeye bagli olmayan dogruluk testleri derlemeyle ayni anda (sureleri olcum sayilmaz)
dege cpu & T1=$!
( for b in test test_ic; do ortam/bin/python egitim/07_test.py "$C" "$D/agirlik.pth" $b.json > "$D/resmi_$b.log" 2>&1; grep '^SONUC' "$D/resmi_$b.log"; done ) & T2=$!
# kalibrasyon yalnizca egitim gorselleriyle
rm -rf "$D/kal"; mkdir "$D/kal"; python3 -I - "$H" "$D/kal" "$K" <<'Y'
import json,sys,random,os
h,d,n=sys.argv[1],sys.argv[2],int(sys.argv[3]);j=json.load(open(h+'/train.json'));f=sorted({a['image_id'] for a in j['annotations']});random.Random(1).shuffle(f);s=set(f[:n])
for i in j['images']:
    if i['id'] in s: os.link(f"{h}/gorsel/{i['file_name']}",f"{d}/{i['file_name']}")
Y
$T egitim/05_derle.py "$D/model.onnx" "$D/model.prototxt" "$D/kal" "$D/artifacts" "$K" "$I" > "$D/05.log" 2>&1 || { tail -5 "$D/05.log"; exit 1; }
grep -E 'UYUM|Compiled Succ' "$D/05.log"; rm -rf "$D/kal"
dege c7x; grep 'Final number' "$D/test_c7x.log"; wait $T1; wait $T2
