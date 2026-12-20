#!/usr/bin/env bash
# Birden çok VisA kategorisini pcb1 ile aynı ayarlarla eğitir, TIDL'e derler ve ölçer
# (TIDL dostu AE, skor katmanları Arm'da, kalibrasyon 10 × 3). Kategoriye özel ayar yapılmaz.
#
# Kullanım:  bash kategoriler.sh pcb2 pcb3 pcb4
# Ortam değişkenleri: T3_KOK (~/t3), BITLER ("8"), PARALEL (6)
#
# Eğitimler (GPU) sırayla çalışır; bir kategorinin TIDL derleme + ölçümü (CPU) bir sonraki kategorinin
# eğitimiyle paralel yürür. Loglar: $T3_KOK/gece_<kategori>_tidl/ ve $T3_KOK/gece/<kategori>_tidl_*.log
set -uo pipefail
SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
T=${T3_KOK:-$HOME/t3}
SKOR_ARM="/Concat,/Add,/Add_1,/Mul,/toplayici/Conv"
mkdir -p "$T/gece"
not_() { echo "[$(date '+%F %T')] $*" >>"$T/gece/kategoriler.log"; }

for k in "$@"; do
    not_ "$k eğitim başladı"
    if ! KATEGORI=$k AE=tidl YALNIZ_EGITIM=1 OPERATOR_DENETIMI=0 bash "$SRC/gece.sh"; then
        not_ "$k eğitim HATA (log: $T/gece_${k}_tidl/)"; continue
    fi
    not_ "$k eğitim bitti; TIDL derleme arka planda"
    ( KATEGORI=$k CIKTI=$T/ciktilar/${k}_tidl BITLER=${BITLER:-8} EK=_skorarm CPU_KATMAN=$SKOR_ARM \
        PARALEL=${PARALEL:-6} bash "$SRC/k5.sh" "$T/ciktilar/${k}_tidl/model.onnx"
      not_ "$k TIDL bitti" ) &
done
wait
not_ "HEPSI BITTI"
