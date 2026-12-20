#!/usr/bin/env bash
# AFLA değerlendirme betiği. olcum/calistir.py bu betiği takım klasöründe, internetsiz ve root
# olarak çalıştırır. Model test-seti/ üzerindeki her görüntüyü "temiz" ya da "supheli" olarak
# sınıflandırır, metrikleri $CIKTI_DIZINI/sonuc.json'a, görüntü başına tahminleri
# $CIKTI_DIZINI/tahminler.csv'ye yazar.
#
# Önce TIDL hızlandırıcısıyla (C7x/MMA) ölçer, ardından aynı test setini yalnız CPU ile bir kez
# daha çalıştırıp hız kazanımını ve iki çalıştırmanın tahmin uyumunu ek metrik olarak yazar.
#
# Koruma: Hızlandırıcı yolu TIDL_SURE saniyede bitmezse ya da hata verirse (ör. C7x firmware'i
# yüklü TIDL kütüphanesiyle uyuşmuyorsa ilk çıkarımda cevap gelmez) süreç durdurulur ve aynı
# değerlendirme yalnız CPU ile tekrarlanır; sonuc.json yine geçerli olur ve
# ek_metrikler.tidl_denemesi_basarisiz = 1 yazılır.
set -euo pipefail

cd "${TAKIM_DIZINI:-$(dirname "$0")}"
TEST="${TEST_SETI:-test-seti}"
CIKTI="${CIKTI_DIZINI:-cikti}"
TIDL_SURE="${TIDL_SURE:-600}"

if timeout -k 15 "$TIDL_SURE" python3 src/degerlendir.py --test-seti "$TEST" --cikti "$CIKTI" --cpu-karsilastir; then
    exit 0
else
    kod=$?
fi

echo "UYARI: hızlandırıcı yolu başarısız (çıkış kodu $kod; 124 = ${TIDL_SURE} sn zaman aşımı). Yalnız CPU ile tekrarlanıyor." >&2
rm -f "$CIKTI/sonuc.json"
python3 src/degerlendir.py --test-seti "$TEST" --cikti "$CIKTI" --cpu
python3 - "$CIKTI/sonuc.json" "$kod" <<'PY'
import json, sys
yol, kod = sys.argv[1], int(sys.argv[2])
with open(yol, encoding="utf-8") as f:
    sonuc = json.load(f)
sonuc.setdefault("ek_metrikler", {})["tidl_denemesi_basarisiz"] = 1
sonuc["ek_metrikler"]["tidl_cikis_kodu"] = kod
with open(yol, "w", encoding="utf-8") as f:
    json.dump(sonuc, f, ensure_ascii=False, indent=2)
PY
