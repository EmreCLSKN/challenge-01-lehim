#!/usr/bin/env bash
# dosya: kur.sh — v1: canlı uygulamayı tek komutla kurar: sudo bash kur.sh, sonra her zaman: sudo beat
#   1. model/indir.txt'deki modeli indirir (309 MB, yalnız ilk seferde) ve SHA256 özetini doğrular.
#   2. kurulum.sh'ı çalıştırır (modeli açar, üç küçük C kütüphanesini derler).
#   3. /usr/local/bin/beat komutunu bu klasöre bağlar. Klasörü taşırsanız kur.sh'ı yeniden çalıştırın.
# Yarışma ölçümü (olcum/calistir.py) bu dosyayı kullanmaz.
set -euo pipefail
KOMUT=/usr/local/bin/beat ORTAM=/opt/t3-edgeai-env
cd "$(dirname "$(readlink -f "$0")")"

[ "$(id -u)" = 0 ] || { echo "Şöyle çalıştırın: sudo bash kur.sh" >&2; exit 1; }
[ -f "$ORTAM" ] || { echo "t3-gem-o1-edgeai paketi kurulu değil. Önce: docs/kart-kurulum.md, bölüm 3" >&2; exit 1; }

if [ -f model/canli/336x336/zincir.json ]; then
    echo "Model zaten kurulu, yalnız C kütüphaneleri derleniyor."
    bash src/derle.sh
else
    while read -r ad adres ozet || [ -n "$ad" ]; do
        case "$ad" in ""|\#*) continue ;; esac
        if ! echo "$ozet  model/$ad" | sha256sum -c --status 2>/dev/null; then
            echo "İndiriliyor: $ad"
            curl -fL --retry 5 --retry-all-errors --progress-bar -o "model/$ad.yarim" "$adres" || { rm -f "model/$ad.yarim"; echo "İndirilemedi: kartın internet bağlantısını kontrol edin." >&2; exit 1; }
            echo "$ozet  model/$ad.yarim" | sha256sum -c --status || { rm -f "model/$ad.yarim"; echo "İndirilen dosya bozuk: yeniden çalıştırın." >&2; exit 1; }
            mv "model/$ad.yarim" "model/$ad"
        fi
    done < model/indir.txt
    bash kurulum.sh
fi

printf '#!/usr/bin/env bash\n# kur.sh tarafından yazıldı\nexec bash %q "$@"\n' "$PWD/src/beat.sh" > "$KOMUT"
chmod 755 "$KOMUT"
echo "Kurulum tamam. USB kamerayı takın ve şunu yazın: sudo beat"
