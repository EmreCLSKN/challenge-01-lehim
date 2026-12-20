#!/usr/bin/env bash
# Ubuntu bilgisayarda: kare kesitlerini Model Maker formatına çevirir, distrobox kutusunda eğitir ve
# AM67A için INT8 TIDL'e derler. Çıktı paketi model/ klasörüne kopyalanır.
#
#   bash training/egit.sh [kare kökü ...]      (varsayılan: ~/veri/kareler)
#   İnce ayar: BASLANGIC=<checkpoint.pth> EPOK=8 LR=0.001 SINIF_BASINA_EN_FAZLA=400 bash training/egit.sh kök1 kök2
#
# Kendi verimizi eklemek için birden çok kök verilebilir: bash training/egit.sh ~/veri/kareler ~/veri/kendi
set -euo pipefail
TAKIM="$(cd "$(dirname "$0")/.." && pwd)"
TENSORLAB="${TENSORLAB:-$HOME/edgeai-tensorlab}"
MM="$TENSORLAB/edgeai-modelmaker"
KOKLER=("${@:-$HOME/veri/kareler}")
SINIR="${SINIF_BASINA_EN_FAZLA:-1500}"
# Eğitim artırma: kesit küçük olduğu için rastgele kırpma alanı en az %50; TrivialAugment (ışık, renk, döndürme)
EK_ARGS="${MM_EK_ARGS:---auto-augment ta_wide}"
RRC="${RRC_MIN_SCALE:-0.5}"

python3 "$TAKIM/training/modelmaker_veri.py" --kaynak "${KOKLER[@]}" \
    --sinif-basina-en-fazla "$SINIR" --cikti "$MM/data/projects/satranc/dataset"
cp "$TAKIM/training/config.yaml" "$MM/config_satranc.yaml"
# İnce ayar: BASLANGIC=<checkpoint.pth> verilirse ImageNet yerine o ağırlıklardan başlanır.
# EPOK ve LR ile epok sayısı ve öğrenme oranı değiştirilebilir.
python3 - "$MM/config_satranc.yaml" <<'EOF'
import os, shutil, sys, yaml
p = sys.argv[1]; c = yaml.safe_load(open(p))
t = c["training"]
if os.environ.get("EPOK"): t["training_epochs"] = int(os.environ["EPOK"])
if os.environ.get("LR"): t["learning_rate"] = float(os.environ["LR"])
if os.environ.get("BASLANGIC"):
    mm = os.path.dirname(p)
    hedef = os.path.join(mm, "data", "projects", "satranc", "baslangic.pth")
    if os.path.abspath(os.environ["BASLANGIC"]) != hedef:
        shutil.copy(os.environ["BASLANGIC"], hedef)
    t["pretrained_checkpoint_path"] = "/home/workdir/edgeai-modelmaker/data/projects/satranc/baslangic.pth"
    t["pretrained_weight_state_dict_name"] = "model"
yaml.safe_dump(c, open(p, "w"), sort_keys=False, allow_unicode=True)
print("eğitim ayarı:", t)
EOF

cd "$TENSORLAB"
# Model Maker yaması (giriş boyutu train.py'ye aktarılsın, artırma ayarlanabilsin); bir kez uygulanır
if ! git apply --reverse --check "$TAKIM/training/modelmaker.patch" 2>/dev/null; then
    git apply "$TAKIM/training/modelmaker.patch"
fi
export PATH="$PWD/.devbox/nix/profile/default/bin:$PATH"
sg docker -c "distrobox-enter --name gemstone-edgeai --no-workdir -- bash -lc 'export PYTHONUNBUFFERED=1 MM_EK_ARGS=\"$EK_ARGS\" RRC_MIN_SCALE=$RRC && source /home/workdir/.venv/.edgeai/bin/activate && cd /home/workdir/edgeai-modelmaker && ./run_modelmaker.sh AM67A config_satranc.yaml'"

PAKET=$(ls -t "$MM"/data/projects/satranc/run/*/mobilenet_v2_lite/compilation/pkg/*_onnxrt_AM67A.tar.gz | head -1)
echo "Derlenmiş paket: $PAKET"
rm -rf "$TAKIM/model/artifacts" "$TAKIM/model/model"
tar xzf "$PAKET" -C "$TAKIM/model"
# Model Maker param.yaml'a önişleme olarak varsayılan 256/224 yazıyor; derlemede kullanılan asıl değerleri yaz
python3 - "$TAKIM/model/param.yaml" "$TAKIM/training/config.yaml" <<'EOF'
import sys, yaml
p, c = yaml.safe_load(open(sys.argv[1])), yaml.safe_load(open(sys.argv[2]))["training"]
p["preprocess"]["resize"], p["preprocess"]["crop"] = c["input_resize"], c["input_cropsize"]
yaml.safe_dump(p, open(sys.argv[1], "w"), sort_keys=False)
EOF
ls -la "$TAKIM/model"
