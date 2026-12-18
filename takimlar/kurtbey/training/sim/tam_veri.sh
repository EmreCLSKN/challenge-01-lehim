#!/bin/bash
# Tum egitim ve test verisini uretir (temiz RGB goruntu + boundingbox_camera kutulari).
# Egitim: oda tohumu 0-119, oda basina 30 kare. Test: oda tohumu 10000-10049, oda basina 9 kare.
# Egitim ve test odalari farkli tohumlardan uretildigi icin ayni oda iki kumede bulunmaz.
set -e
cd "$(dirname "$0")"
V=${VERI:-$HOME/t3/veri}
rm -rf "$V/egitim" "$V/test"
python3 veri_uret.py --cikti "$V/egitim" --oda-baslangic 0 --oda-sayisi 120 --kare 30 --onek egitim
python3 veri_uret.py --cikti "$V/test" --oda-baslangic 10000 --oda-sayisi 50 --kare 9 --onek test
echo "egitim: $(ls "$V/egitim/goruntuler" | wc -l)  test: $(ls "$V/test/goruntuler" | wc -l)"
echo VERI_BITTI
