#!/usr/bin/env bash
# Kurulum adımı (olcum/calistir.py, model/indir.txt indirmesinden SONRA çağırır; çalışma dizini takım klasörü).
#   1. İndirilen model arşivini model/canli/ altına açar (C7x için derlenmiş SAM3 parçaları).
#   2. Üç küçük C kütüphanesini derler. Gereken derleyici ve başlıklar t3-gem-o1-edgeai paketiyle gelir; ek paket gerekmez.
# İnternet kullanmaz, modeli yeniden derlemez.
set -euo pipefail

ARSIV=$(ls model/sam3-336-tidl-*.tar.gz 2>/dev/null | head -1 || true)
if [ -n "$ARSIV" ]; then
    rm -rf model/canli
    tar xzf "$ARSIV" -C model --no-same-owner
    rm -f "$ARSIV"
fi
if [ ! -f model/canli/336x336/zincir.json ]; then
    echo "HATA: model/canli/336x336/zincir.json yok (model/indir.txt indirmesi tamamlanmamış)" >&2
    exit 1
fi
bash src/derle.sh
echo "kurulum.sh: $(ls model/canli/ortak model/canli/336x336 | grep -c -E '^(bas|son|[kdc][0-9]+[a-z]?)$') model parçası hazır"
