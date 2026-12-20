#!/usr/bin/env bash
# Egitimi baslatir; kesilirse GPU soguyunca son kayittan surdurur (en fazla 8 kez).
# Kullanim: egitimi_baslat.sh [cikti klasoru] [03_egit.py ek secenekleri]
P=$(cd "$(dirname "$0")/.." && pwd); D=${1:-$P/kayit/egitim}; shift; mkdir -p "$D"; cd "$P" || exit 1
for i in $(seq 1 8); do
  echo "== calisma $i $(date '+%F %T')" >> "$D/egitim.log"
  ortam/bin/python egitim/03_egit.py egitim/yolox_nano_lite_cop.py "$D" --resume "$@" >> "$D/egitim.log" 2>&1; r=$?
  [ $r = 0 ] && exit 0
  echo "== durdu (kod $r) $(date '+%F %T')" >> "$D/egitim.log"
  until t=$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader) && [ "$t" -lt 60 ]; do sleep 5; done
done
exit 1
