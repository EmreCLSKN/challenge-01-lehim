#!/usr/bin/env bash
# Var olan bir ONNX modelini TIDL'de 16 ve 8 bit derler, test setinde ölçer.
# (Adı ilk kullanıldığı 5x5 eşdeğer çekirdekli modelden gelir; her ONNX için çalışır.)
#
# Kullanım:  bash k5.sh [onnx_yolu]
# Ortam değişkenleri (isteğe bağlı):
#   T3_KOK      çalışma kökü                       varsayılan: ~/t3
#   KATEGORI    VisA kategorisi                    varsayılan: pcb1
#   EK          çıktı klasörü eki (tidl_<bit>bit<EK>) varsayılan: _k5
#   BITLER      derlenecek bit genişlikleri        varsayılan: "16 8"
#   KALIBRASYON / ITERASYON                        varsayılan: 10 / 3
#   SINIR       test örneği sınırı (0 = hepsi)     varsayılan: 0
#   PARALEL     ölçümde paralel süreç sayısı       varsayılan: 8
#   CPU_KATMAN  CPU'ya bırakılacak düğümler        varsayılan: gece.sh'teki özgün AE listesi
#   CIKTI       artifact'ların yazılacağı klasör   varsayılan: $T3_KOK/ciktilar/<kategori>
# Her derlemeden sonra sadakat.py ile TIDL ↔ FP32 karşılaştırması da yapılır (<artifact>/sadakat.json).
set -uo pipefail
SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
T=${T3_KOK:-$HOME/t3}
KATEGORI=${KATEGORI:-pcb1}
G=$T/gece
C=${CIKTI:-$T/ciktilar/$KATEGORI}
ONNX=${1:-$C/model_k5.onnx}
EK=${EK-_k5}
CPU_KATMAN=${CPU_KATMAN-/ae/ae.16/conv/Conv,/ae/ae.16/conv/Conv_slice_eksen2,/ae/ae.16/conv/Conv_slice_eksen3,/ae/ae.17/Relu,/ae/ae.24/conv/Conv,/ae/ae.24/conv/Conv_slice_eksen2,/ae/ae.24/conv/Conv_slice_eksen3,/ae/ae.25/Relu}
mkdir -p "$G"
source "$T/venv-tidl/bin/activate"
export SOC=am67a TIDL_TOOLS_PATH=$T/edgeai-tidl-tools/tools/AM67A/tidl_tools
export LD_LIBRARY_PATH=$TIDL_TOOLS_PATH:${LD_LIBRARY_PATH:-}
cd "$SRC"
for b in ${BITLER:-16 8}; do
    ad="tidl_${b}bit${EK}"
    log="$G/${KATEGORI}_$ad.log"
    t0=$SECONDS
    echo "[$(date '+%F %T')] $KATEGORI $ad başladı" >>"$G/zaman.log"
    python -u tidl_derle.py --onnx "$ONNX" --veri "$T/data/hazir/$KATEGORI" --cikti "$C/$ad" --bit "$b" \
        --kalibrasyon "${KALIBRASYON:-10}" --iterasyon "${ITERASYON:-3}" --sinir "${SINIR:-0}" \
        --paralel "${PARALEL:-8}" --cpu-katman "$CPU_KATMAN" >"$log" 2>&1
    rc=$?
    echo "[$(date '+%F %T')] $KATEGORI $ad bitti rc=$rc ($(( (SECONDS - t0) / 60 )) dk)" >>"$G/zaman.log"
    [ $rc -eq 0 ] && python -u sadakat.py --onnx "$ONNX" --veri "$T/data/hazir/$KATEGORI" --tidl "$C/$ad" \
        >>"$log" 2>&1
done
