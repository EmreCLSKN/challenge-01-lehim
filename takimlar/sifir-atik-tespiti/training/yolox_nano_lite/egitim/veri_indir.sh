#!/usr/bin/env bash
# Uc veri setini hatasiz bitene kadar indirir. Kullanim: veri_indir.sh <gecici klasor (ext/taco.json, ext/gsn)>
S=$1; P=$(cd "$(dirname "$0")/.." && pwd); cd "$S/ext" || exit 1
for tur in $(seq 1 40); do
  echo "== tur $tur $(date +%T)" >> "$P/kayit/indir.log"
  PYTHONUNBUFFERED=1 python3 -I "$P/egitim/01_indir.py" taco.json gsn "$P/veri/ham" > "$S/tur.log" 2>&1; cat "$S/tur.log" >> "$P/kayit/indir.log"
  if ! grep -q '^HATA' "$S/tur.log" && [ "$(grep -v 'TACO orijinal' "$S/tur.log" | grep -c 'hata 0 ')" = 3 ]; then echo "INDIRME BITTI" >> "$P/kayit/indir.log"; break; fi
  sleep 30
done
tail -8 "$P/kayit/indir.log"
