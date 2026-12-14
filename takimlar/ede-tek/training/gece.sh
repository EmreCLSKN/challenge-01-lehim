#!/usr/bin/env bash
# Uçtan uca zincir: veri hazırlama -> operatör denetimi -> eğitim -> ONNX -> TIDL 8/16 bit -> özet.
#
# Kullanım (WSL / Ubuntu, pc_kurulum.sh ve veri_indir.sh sonrası):
#   bash gece.sh
# Ortam değişkenleri (hepsi isteğe bağlı):
#   T3_KOK      çalışma kökü (venv'ler, veri, çıktılar)         varsayılan: ~/t3
#   KATEGORI    VisA kategorisi                                  varsayılan: pcb1
#   ADIM        eğitim adımı                                     varsayılan: 70000
#   AE          otokodlayıcı: tidl (tamamı C7x) | ozgun        varsayılan: tidl
#   CIKTI       çıktı klasörü                                     varsayılan: $T3_KOK/ciktilar/<kategori>_<ae>
#   GUNLUK      log ve adım işaretleri klasörü                    varsayılan: $T3_KOK/gece_<kategori>_<ae>
#   CPU_KATMAN  TIDL'de CPU'ya bırakılacak düğümler (virgülle)  varsayılan: AE türüne göre
#   BEKLE_LOG   bu dosyada "HEPSI BITTI" görünene kadar bekle (arka plan indirmesi için)
#   EGITIM_EK   egit.py'ye eklenecek seçenekler (ör. --artirma)
#
# Her adım $G/<adim>.log'a yazar, bitince <adim>.tamam bırakır; yeniden çalıştırılınca biten adımlar
# atlanır. Hata olursa $G/HATA dosyasına adım adı yazılır ve betik durur. Her şey bitince $G/BITTI.
set -uo pipefail
SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
T=${T3_KOK:-$HOME/t3}
KATEGORI=${KATEGORI:-pcb1}
AE=${AE:-tidl}
G=${GUNLUK:-$T/gece_${KATEGORI}_$AE}
VERI=$T/data/hazir/$KATEGORI
CIK=${CIKTI:-$T/ciktilar/${KATEGORI}_$AE}
ADIM=${ADIM:-70000}
if [ "$AE" = ozgun ]; then
    # Özgün otokodlayıcıda 4x4 çekirdekler 5x5 eşdeğerine çevrilir (ortak.py); kırpma sonrası tek sayılı
    # boyut üreten iki evrişim TIDL bellek planlayıcısını çökerttiği için CPU'da çalışır.
    CPU_KATMAN=${CPU_KATMAN-/ae/ae.16/conv/Conv,/ae/ae.16/conv/Conv_slice_eksen2,/ae/ae.16/conv/Conv_slice_eksen3,/ae/ae.17/Relu,/ae/ae.24/conv/Conv,/ae/ae.24/conv/Conv_slice_eksen2,/ae/ae.24/conv/Conv_slice_eksen3,/ae/ae.25/Relu}
else
    # Skor katmanları (kare, toplama) Arm'da: 8 bit nicemleme sadakati için
    CPU_KATMAN=${CPU_KATMAN-/Concat,/Add,/Add_1,/Mul,/toplayici/Conv}
fi
mkdir -p "$G" "$CIK"
rm -f "$G/HATA"

zaman() { date '+%F %T'; }
not_() { echo "[$(zaman)] $*" >>"$G/zaman.log"; }

adim() {  # adim <ad> <komut...>
    local ad=$1; shift
    [ -f "$G/$ad.tamam" ] && return 0
    not_ "$ad başladı"
    local t0=$SECONDS
    if ( cd "$SRC" && "$@" ) >"$G/$ad.log" 2>&1; then
        echo $((SECONDS - t0)) >"$G/$ad.tamam"
        not_ "$ad bitti ($(( (SECONDS - t0) / 60 )) dk)"
    else
        echo "$ad" >"$G/HATA"
        not_ "$ad HATA verdi (log: $G/$ad.log)"
        exit 1
    fi
}

egitim_py() { "$T/venv-egitim/bin/python" -u "$@"; }
tidl_py() {
    ( source "$T/venv-tidl/bin/activate"
      export SOC=am67a TIDL_TOOLS_PATH=$T/edgeai-tidl-tools/tools/AM67A/tidl_tools
      export LD_LIBRARY_PATH=$TIDL_TOOLS_PATH:${LD_LIBRARY_PATH:-}
      python -u "$@" )
}

if [ -n "${BEKLE_LOG:-}" ]; then
    not_ "indirmeler bekleniyor ($BEKLE_LOG)"
    until grep -q "HEPSI BITTI" "$BEKLE_LOG" 2>/dev/null; do sleep 60; done
    not_ "indirmeler bitti"
fi

# VisA kök klasörü (split_csv'nin bulunduğu yer)
VISA=$(dirname "$(find "$T/data/visa" -maxdepth 3 -type d -name split_csv | head -1)")

adim 00_ortam      egitim_py -c "import torch; assert torch.cuda.is_available(), 'CUDA yok'; print(torch.__version__, torch.cuda.get_device_name(0))"
adim 01_veri       egitim_py visa_hazirla.py --visa "$VISA" --kategori "$KATEGORI" --cikti "$T/data/hazir"
if [ "${OPERATOR_DENETIMI:-1}" = 1 ]; then
adim 02_rastgele_onnx egitim_py onnx_aktar.py --rastgele --ae "$AE" --cikti "$T/ciktilar/rastgele_$AE/model.onnx"
fi
# Operatör/alt grafik denetimi (kategoriden bağımsız; OPERATOR_DENETIMI=0 ile atlanır):
# hata verse bile eğitime devam edilir (sonuç loga yazılır)
if [ "${OPERATOR_DENETIMI:-1}" = 1 ] && [ ! -f "$G/03_rastgele_tidl.tamam" ]; then
    not_ "03_rastgele_tidl başladı"
    if ( cd "$SRC" && tidl_py tidl_derle.py --onnx "$T/ciktilar/rastgele_$AE/model.onnx" --veri "$VERI" \
            --cikti "$T/ciktilar/rastgele_$AE/tidl_8bit" --bit 8 --sinir 10 --kalibrasyon 5 --iterasyon 1 \
            --cpu-katman "$CPU_KATMAN" ) >"$G/03_rastgele_tidl.log" 2>&1; then
        touch "$G/03_rastgele_tidl.tamam"; not_ "03_rastgele_tidl bitti"
    else
        touch "$G/03_rastgele_tidl.tamam"; not_ "03_rastgele_tidl HATA (eğitime devam ediliyor)"
    fi
fi
adim 04_egitim     egitim_py egit.py --veri "$VERI" --ogretmen "$T/EfficientAD/models/teacher_small.pth" \
                       --cikti "$CIK" --adim "$ADIM" --ae "$AE" ${EGITIM_EK:-}
adim 05_onnx       egitim_py onnx_aktar.py --paket "$CIK/paket.pt" --cikti "$CIK/model.onnx"
if [ "${YALNIZ_EGITIM:-0}" = 1 ]; then
    not_ "YALNIZ_EGITIM=1: TIDL adımları atlandı"; touch "$G/BITTI"; exit 0
fi
# Kartta yanlış hesaplanan evrişimleri eşdeğerine çevir (kart_uyumlu.py); TIDL bu modelle derlenir.
# $CIK/kart/ klasörü (model.onnx + tidl_8bit/) olduğu gibi model/'e kopyalanır.
adim 05b_kart      tidl_py kart_uyumlu.py --onnx "$CIK/model.onnx" --cikti "$CIK/kart/model.onnx" \
                       --cpu-katman "$CPU_KATMAN"
# Dönüştürülmüş modelde 1'den fazla kalibrasyon karesi 11_00_06_00 derleyicisini çökertiyor (segfault)
KAL="--kalibrasyon ${KALIBRASYON:-1} --iterasyon ${ITERASYON:-3}"
KART_CPU=$(cat "$CIK/kart/cpu_katman.txt")
adim 06_tidl_8bit  tidl_py tidl_derle.py --onnx "$CIK/kart/model.onnx" --veri "$VERI" --cikti "$CIK/kart/tidl_8bit" \
                       --bit 8 $KAL --cpu-katman "$KART_CPU"
adim 07_tidl_16bit tidl_py tidl_derle.py --onnx "$CIK/kart/model.onnx" --veri "$VERI" --cikti "$CIK/kart/tidl_16bit" \
                       --bit 16 $KAL --cpu-katman "$KART_CPU"

# Özet
egitim_py - "$CIK" >"$G/ozet.json" <<'EOF'
import json, sys
from pathlib import Path
c = Path(sys.argv[1])
oku = lambda p: json.loads(p.read_text()) if p.exists() else None
print(json.dumps({'fp32': oku(c / 'metrikler_fp32.json'),
                  'tidl_8bit': oku(c / 'kart' / 'tidl_8bit' / 'metrikler.json'),
                  'tidl_16bit': oku(c / 'kart' / 'tidl_16bit' / 'metrikler.json')}, indent=2, ensure_ascii=False))
EOF
not_ "HEPSI BITTI"
touch "$G/BITTI"
