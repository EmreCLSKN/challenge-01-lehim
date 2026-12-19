#!/usr/bin/env bash
# dosya: beat.sh — v1: canlı uygulamayı açar (kur.sh bunu 'beat' komutuna bağlar): sudo beat [sam3_canli.py seçenekleri]
# Karta HDMI monitör bağlıysa görüntü monitöre çizilir; değilse tarayıcıdan izlenir.
[ "$(id -u)" = 0 ] || { echo "Şöyle yazın: sudo beat" >&2; exit 1; }
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
[ -f model/canli/336x336/zincir.json ] || { echo "Model kurulu değil. Önce: sudo bash $PWD/kur.sh" >&2; exit 1; }
source /opt/t3-edgeai-env > /dev/null || exit 1

if grep -qx connected /sys/class/drm/card*-HDMI*/status 2>/dev/null; then
    goruntu=(--ekran)
    echo "Görüntü monitöre geliyor, yaklaşık 10 saniye sürer. Durdurmak için Ctrl+C."
elif ip -4 -o addr show 2>/dev/null | grep -q ' 192\.168\.7\.2/'; then
    goruntu=(--adres 192.168.7.2)
    echo "Monitör yok: kartın USB kablosuyla bağlı olduğu bilgisayarda http://192.168.7.2:8080 adresini açın. Durdurmak için Ctrl+C."
else
    goruntu=()
    echo "Monitör ve USB bağlantısı yok: görüntü yalnız kartın kendisinde, http://127.0.0.1:8080. Ağdan izlemek için: sudo beat --adres <kartın adresi>"
fi
exec python3 src/sam3_canli.py "${goruntu[@]}" "$@"
