#!/usr/bin/env bash
# Yanlış alarmı azaltma: uzun MSWC akışları + yarım-kelime negatifleri + düşük C/N + zor negatif turları
# + ardışık pencere şartı ve ayar akışında 1 yanlış alarm/saat eşiği. pc_calistir.sh'ı ve model/'i değiştirmez.
#
#   MSWC=data/mswc/tr/tr SPLITS=data/mswc/tr/tr_splits.csv bash training/yanlis_alarm_azalt.sh
#   (önce pc_calistir.sh ile kaynak/ hazırlanmış olmalı; aynı KELIMELER)
#
# Konuşmacı grupları (akis_kur.py): test (ölçüm), ayar (eşik), egitim (zor negatif). Çakışmaz.
# Çıktılar: training/akislar/, training/veri_v2/, training/zor/turN.npz, training/modeller/v2_turN/,
#           $DINLE/turN/ (dinlemek için yanlış alarm klipleri, yalnız MSWC)
set -euo pipefail
cd "$(dirname "$0")/.."
: "${MSWC:?MSWC klasörü}"; : "${SPLITS:?MSWC tr_splits.csv}"
KELIMELER="${KELIMELER:-yardım,türkiye,hükümet,polis,seçim}"
TUR="${TUR:-3}"; ARDISIK="${ARDISIK:-2}"; HEDEF_FA="${HEDEF_FA:-1}"
DINLE="${DINLE:-dinle}"; AK="${AK:-training/akislar}"; MOD=training/modeller
# KAYNAK: veri_hazirla kaynağı; VERI: eğitim npz klasörü; KELIME_KAYNAK: yakalama akışının hedef kelime klipleri
# (boş: MSWC'deki tam kelime). Acil durum seti için: KAYNAK=kaynak_acil KELIME_KAYNAK=kaynak_acil AK=... VERI=...
KAYNAK="${KAYNAK:-kaynak}"; VERI="${VERI:-training/veri_v2}"; KELIME_KAYNAK="${KELIME_KAYNAK:-}"
KK=(); [ -n "$KELIME_KAYNAK" ] && KK=(--kelime-kaynak "$KELIME_KAYNAK")
# TTS_ONEK boşsa eski ayrım korunur; tts verilirse sentetik sesler yalnız eğitimdedir.
TTS_ONEK="${TTS_ONEK:-}"
TTS_EK=(); [ -n "$TTS_ONEK" ] && TTS_EK=(--sadece-egitim-onek "$TTS_ONEK")
# IS_SAYISI: akış kurma, veri hazırlama ve zor negatif işçi sayısı (boş: bütün çekirdekler); bellek darsa küçült
IS=(); [ -n "${IS_SAYISI:-}" ] && IS=(--is-sayisi "$IS_SAYISI")
# AYAR_HARIC: eşik ayarı konuşmacıları eğitimden de çıkarılır (vars: kelime kaynağı verilmişse 10, eski akışta 0)
AYAR_HARIC="${AYAR_HARIC:-$([ -n "$KELIME_KAYNAK" ] && echo 10 || echo 0)}"
# torch varsayılanı bütün çekirdekler; karma (P+E) çekirdekli işlemcide bu ~8 kat yavaş (ölçüldü: 16 iş
# parçacığı 443 ms/adım, 6 iş parçacığı 54 ms/adım). EGIT_IP ile değiştirilebilir.
EGIT_IP="${EGIT_IP:-6}"
ASCII=$(python3 -c "import sys; sys.path.insert(0,'training'); from mswc_hazirla import ascii_ad; print(','.join(ascii_ad(k) for k in sys.argv[1].split(',')))" "$KELIMELER")
ORT=(--mswc "$MSWC" --splits "$SPLITS" --kelimeler "$KELIMELER")
mkdir -p "$AK" training/zor "$MOD"

echo "== 1 akışlar"
[ -f $AK/test_60dk.wav ]        || python3 training/akis_kur.py "${ORT[@]}" --grup test --dk 60 --tohum 11 --cikti $AK/test_60dk.wav "${IS[@]}" "${TTS_EK[@]}"
[ -f $AK/test_kelime_20dk.wav ] || python3 training/akis_kur.py "${ORT[@]}" --grup test --dk 20 --kelime-orani 0.15 --tohum 12 --cikti $AK/test_kelime_20dk.wav "${KK[@]}" "${IS[@]}" "${TTS_EK[@]}"
[ -f $AK/ayar_120dk.wav ]       || python3 training/akis_kur.py "${ORT[@]}" --grup ayar --dk 120 --haric "$KAYNAK" --tohum 13 --cikti $AK/ayar_120dk.wav "${IS[@]}" "${TTS_EK[@]}"
[ -f $AK/egitim_120dk.wav ]     || python3 training/akis_kur.py "${ORT[@]}" --grup egitim --dk 120 --cn aralik:3:35 --tohum 14 --cikti $AK/egitim_120dk.wav "${IS[@]}" "${TTS_EK[@]}"
[ "${YALNIZ_AKIS:-0}" = 1 ] && exit 0

echo "== 2 eğitim verisi: yarım-kelime negatifleri + 3-6 dB örnekleri"
[ -f "$VERI/egitim.npz" ] || python3 training/veri_hazirla.py --kaynak "$KAYNAK" --kelimeler "$ASCII" --tekrar "${TEKRAR:-3}" --yarim-ek "${YARIM_EK:-1}" \
  --dusuk-cn-orani "${DUSUK_CN:-0.3}" --egitim "$VERI" --test-yok --ayar-haric "$AYAR_HARIC" "${IS[@]}" "${TTS_EK[@]}"

# SURUM: model adları ($MOD/${SURUM}_turN). ZOR_ESIK: zor negatif toplama eşiği (boş: her turda modelin
# kendi doğrulama eşiği; o eşik turlarla yükseldiği için toplama tıkanabiliyor). AGIRLIK_TABAN=1: sınıf
# ağırlıkları yalnız temel veriden (ek zor negatifler 'diger' ağırlığını sulandırmaz).
SURUM="${SURUM:-v2}"; ZOR_ESIK="${ZOR_ESIK:-}"; AGIRLIK_TABAN="${AGIRLIK_TABAN:-0}"
ON=""; [ "$SURUM" != v2 ] && ON="${SURUM}_"
EGIT_EK=(); [ "$AGIRLIK_TABAN" = 1 ] && EGIT_EK=(--agirlik-taban)
ZOR_EK=(); [ -n "$ZOR_ESIK" ] && ZOR_EK=(--esik "$ZOR_ESIK")
# GOVDE: her turda gömme ağırlıklarıyla başlat; DONDUR: ilk N dönem gövdeyi sabit tut.
# Boş bırakılırsa eski eğitim ve madencilik seçenekleri aynen korunur.
GOVDE_EK=()
if [ -n "${GOVDE:-}" ]; then
  GOVDE_EK=(--govde-agirlik "$GOVDE")
  if [ -n "${DONDUR:-}" ]; then
    GOVDE_EK+=(--dondur-donem "$DONDUR")
  fi
fi
if [ -n "${ZAMAN_CONV:-}" ]; then GOVDE_EK+=(--zaman-conv "$ZAMAN_CONV"); fi
if [ -n "${ZOR_EN_COK:-}" ]; then
  ZOR_EK+=(--en-cok "$ZOR_EN_COK")
fi

echo "== 3 tur 0 ($SURUM)"
[ -f $MOD/${SURUM}_tur0/meta.json ] || OMP_NUM_THREADS=$EGIT_IP python3 training/egit.py --veri "$VERI" --model $MOD/${SURUM}_tur0 "${GOVDE_EK[@]}"
EK=""
for i in $(seq 1 "$TUR"); do
  echo "== 3.$i zor negatif turu $i ($SURUM, toplama eşiği ${ZOR_ESIK:-model})"
  python3 training/zor_negatif.py --model $MOD/${SURUM}_tur$((i - 1)) "${ORT[@]}" --akis $AK/egitim_120dk.wav \
    --cikti training/zor/${ON}tur$i.npz --dinle "$DINLE/${ON}tur$i" --tohum "$i" "${ZOR_EK[@]}" "${IS[@]}"
  EK="${EK:+$EK,}training/zor/${ON}tur$i.npz"
  OMP_NUM_THREADS=$EGIT_IP python3 training/egit.py --veri "$VERI" --model $MOD/${SURUM}_tur$i --ek-veri "$EK" "${EGIT_EK[@]}" "${GOVDE_EK[@]}"
done

echo "== 4 eşik: ayar akışında $HEDEF_FA yanlış alarm/saat, ardışık $ARDISIK pencere"
rm -rf $MOD/${SURUM}_son && cp -a $MOD/${SURUM}_tur$TUR $MOD/${SURUM}_son
python3 training/akis_olc.py --model $MOD/${SURUM}_son --akis $AK/ayar_120dk.wav --ayarla --hedef-fa "$HEDEF_FA" --ardisik "$ARDISIK"
echo "bitti: $MOD/${SURUM}_son (model/'e kopyalamak ve TIDL derlemek ayrı adım)"
