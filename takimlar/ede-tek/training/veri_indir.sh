#!/usr/bin/env bash
# Kıyaslama veri setini ve EfficientAD referans kodunu indirir.
#   VisA (Amazon, CC BY 4.0): PCB1–PCB4 kategorileri dahil 12 kategori, ~1,8 GB
#   EfficientAD (nelson1425, Apache-2.0): ön-eğitilmiş öğretmen ağırlıkları için
#
# Kullanım:  bash training/veri_indir.sh [CALISMA_DIZINI]   (varsayılan ~/t3)
set -euo pipefail

ROOT="${1:-$HOME/t3}"
mkdir -p "$ROOT/data"
cd "$ROOT"

if [ ! -d EfficientAD ]; then
    git clone -q https://github.com/nelson1425/EfficientAD.git
fi

cd data
if [ ! -f VisA_20220922.tar ]; then
    curl -sSL -o VisA_20220922.tar.part \
        https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar
    mv VisA_20220922.tar.part VisA_20220922.tar
fi
if [ ! -d visa/pcb1 ]; then
    mkdir -p visa
    tar -xf VisA_20220922.tar -C visa
fi
ls visa
du -sh visa
