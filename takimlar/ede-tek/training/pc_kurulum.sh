#!/usr/bin/env bash
# Geliştirme bilgisayarında (x86_64 Linux / WSL2) TIDL derleme ortamını kurar.
# sudo gerektirmez: Python 3.10 uv ile kurulur, TIDL araçları kullanıcı dizinine iner.
#
# Kullanım:  bash training/pc_kurulum.sh [CALISMA_DIZINI]
# Varsayılan çalışma dizini: ~/t3
#
# TIDL sürümü kartla eşleşmelidir: T3 Gemstone O1 referans ortamı Edge AI 11.0
# (Processor SDK 11.00). TI uyumluluk tablosuna göre AM67A için 11_00_06_00.
set -euo pipefail

TIDL_TAG="${TIDL_TAG:-11_00_06_00}"
ROOT="${1:-$HOME/t3}"
export SOC=am67a

mkdir -p "$ROOT"
cd "$ROOT"

if ! command -v uv >/dev/null 2>&1; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
fi

# 1) TIDL araçları (TI resmi deposu, kartla eşleşen etiket)
if [ ! -d edgeai-tidl-tools ]; then
    git clone --depth 1 --branch "$TIDL_TAG" https://github.com/TexasInstruments/edgeai-tidl-tools.git
fi

# 2) Python 3.10 sanal ortamı (TI tekerlekleri cp310)
if [ ! -d venv-tidl ]; then
    uv venv --seed -p 3.10 venv-tidl
fi
# shellcheck disable=SC1091
source venv-tidl/bin/activate

# 3) Yalnızca derleme için gereken Python paketleri. TI'nin requirements_pc.txt dosyası
#    sürümsüz torch/timm/gluoncv da kurduğu (birkaç GB) için onu atlayıp gerekenleri sabit sürümle kuruyoruz.
pip install -q numpy==1.23.0 protobuf==3.20.3 onnx==1.14.0 pillow==10.4.0 pyyaml==6.0.2 \
    flatbuffers==1.12.0 pybind11==2.13.6

# 4) TI kurulum betiği: TIDL araçları + onnxruntime_tidl tekerleği.
#    C++ bağımlılıkları, ARM derleyicisi, model optimizer ve requirements_pc atlanır (sudo/apt gerekmez).
cd edgeai-tidl-tools
bash ./setup.sh --skip_cpp_deps --skip_arm_gcc_download --skip_x86_python_install --skip_model_optimizer

cd "$ROOT"
deactivate

# 5) Eğitim ortamı (Python 3.11, CUDA 12.4). onnxsim 0.4.36'ya sabit: daha yeni sürümler ml_dtypes
#    isteyip içe aktarılamadığında grafik sessizce sadeleştirilmeden kalıyor (TIDL içe aktaramıyor).
if [ ! -d venv-egitim ]; then
    uv venv -p 3.11 venv-egitim
fi
uv pip install -q -p venv-egitim/bin/python --index-url https://download.pytorch.org/whl/cu124 \
    torch==2.5.1 torchvision==0.20.1
uv pip install -q -p venv-egitim/bin/python onnx==1.16.2 onnxsim==0.4.36 onnxruntime==1.19.2 \
    numpy==1.26.4 pillow==13.0.0 tqdm==4.70.1

echo
echo "Kurulum bitti."
echo "Ortam için:"
echo "  source $ROOT/venv-tidl/bin/activate"
echo "  export SOC=am67a TIDL_TOOLS_PATH=$ROOT/edgeai-tidl-tools/tools/AM67A/tidl_tools"
echo "  export LD_LIBRARY_PATH=\$TIDL_TOOLS_PATH:\${LD_LIBRARY_PATH:-}"
