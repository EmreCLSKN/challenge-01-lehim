#!/usr/bin/env bash
# dosya: beat.sh — v2 (video dosyası): canlı uygulamayı açar (kur.sh bunu 'beat' komutuna bağlar)
#   sudo beat                    USB kamera
#   sudo beat video.mp4          kamera yerine video dosyası
#   sudo beat --boy 640x480      sam3_canli.py'nin bütün seçenekleri verilebilir
# Karta HDMI monitör bağlıysa görüntü monitöre çizilir; değilse tarayıcıdan izlenir.
[ "$(id -u)" = 0 ] || { echo "Şöyle yazın: sudo beat" >&2; exit 1; }

secenekler=() onceki=""
for deger in "$@"; do      # video yolu, klasör değişmeden önce tam yola çevrilir
    if [ "$onceki" = --kaynak ] || { [ ${#secenekler[@]} = 0 ] && [[ "$deger" != -* ]]; }; then
        [ "$onceki" = --kaynak ] || secenekler+=(--kaynak)
        if [ -f "$deger" ]; then deger=$(readlink -f "$deger")
        elif [[ ! "$deger" =~ ^(usb|[0-9]+)$ ]]; then echo "Video bulunamadı: $deger" >&2; exit 1; fi
    fi
    secenekler+=("$deger"); onceki=$deger
done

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
exec python3 src/sam3_canli.py "${goruntu[@]}" "${secenekler[@]}"
