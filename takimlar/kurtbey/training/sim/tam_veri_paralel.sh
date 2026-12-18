#!/bin/bash
# tam_veri.sh'in paralel hali: her isci kendi Gazebo bolumunde (GZ_PARTITION) calisir, konular karismaz.
# Kullanim: tam_veri_paralel.sh <egitim_baslangic_odasi>   (yarida kalan uretimi surdurmek icin)
cd "$(dirname "$0")"
V=${VERI:-$HOME/t3/veri}
B=${1:-0}
isci() {  # bolum cikti baslangic sayi kare onek
  GZ_PARTITION=$1 python3 veri_uret.py --cikti "$2" --oda-baslangic $3 --oda-sayisi $4 --kare $5 --onek $6 > "$V/log_$1.txt" 2>&1
}
N=$(( (120 - B + 2) / 3 ))
isci p1 "$V/egitim" $B $N 30 egitim &
isci p2 "$V/egitim" $((B + N)) $N 30 egitim &
isci p3 "$V/egitim" $((B + 2 * N)) $((120 - B - 2 * N)) 30 egitim &
wait
rm -rf "$V/test"
isci p1 "$V/test" 10000 17 9 test &
isci p2 "$V/test" 10017 17 9 test &
isci p3 "$V/test" 10034 16 9 test &
wait
echo "egitim: $(ls "$V/egitim/goruntuler" | wc -l)  test: $(ls "$V/test/goruntuler" | wc -l)"
echo VERI_BITTI
