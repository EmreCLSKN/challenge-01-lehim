#!/usr/bin/env bash
# mmcv 2.2.0'ı Colab'da CUDA 12.x nvcc ile derler (torch 2.4+cu124 ile uyumlu olması için).
# Colab'ın varsayılan nvcc'si 13.x ise NVIDIA deposundan 12.6 derleyicisini kurar.
set +e
source /content/mm310/bin/activate
export MPLBACKEND=Agg
echo "--- varsayılan nvcc ---"; nvcc --version 2>&1 | tail -2
python -c "import torch;print('torch cuda', torch.version.cuda)"
pip install -q ninja

ANA=$(nvcc --version 2>/dev/null | sed -n 's/.*release \([0-9]*\)\..*/\1/p')
if [ "$ANA" != "12" ]; then
  echo "--- nvcc 12.x değil ($ANA); CUDA 12.6 derleyicisi kuruluyor (birkaç dakika) ---"
  . /etc/os-release
  DAGITIM="ubuntu$(echo $VERSION_ID | tr -d .)"
  wget -q https://developer.download.nvidia.com/compute/cuda/repos/$DAGITIM/x86_64/cuda-keyring_1.1-1_all.deb -O /tmp/k.deb && dpkg -i /tmp/k.deb > /dev/null
  apt-get -qq update > /dev/null 2>&1
  apt-get -qq install -y cuda-nvcc-12-6 cuda-cudart-dev-12-6 libcublas-dev-12-6 libcusparse-dev-12-6 \
      libcusolver-dev-12-6 libcurand-dev-12-6 libcufft-dev-12-6 cuda-nvrtc-dev-12-6 > /content/cuda_apt.log 2>&1 \
      || { echo "apt kurulumu başarısız:"; tail -5 /content/cuda_apt.log; }
  export CUDA_HOME=/usr/local/cuda-12.6
else
  export CUDA_HOME=/usr/local/cuda
fi
export PATH=$CUDA_HOME/bin:$PATH
echo "CUDA_HOME=$CUDA_HOME"; $CUDA_HOME/bin/nvcc --version 2>&1 | tail -2

export FORCE_CUDA=1 MMCV_WITH_OPS=1 TORCH_CUDA_ARCH_LIST="7.5" MAX_JOBS=4
echo "--- mmcv derleniyor (20-40 dk) ---"
pip install --no-input --no-build-isolation -v mmcv==2.2.0 > /content/mmcv_build.log 2>&1
echo "--- hata satırları ---"
grep -n -iE "error|unsupported|mismatch|fatal|No such file" /content/mmcv_build.log | grep -v -iE "warning|Werror" | head -15
echo "=== kontrol ==="
python -c "import mmcv, mmdet, edgeai_benchmark; from mmcv.ops import nms; print('mmcv', mmcv.__version__, 'mmdet', mmdet.__version__, 'TAMAM')" 2>&1 | tail -3
