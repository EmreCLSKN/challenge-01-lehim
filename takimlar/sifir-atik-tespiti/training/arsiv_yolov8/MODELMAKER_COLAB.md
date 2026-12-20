# YOLOX-S-lite: ModelMaker ile eğitim ve TIDL derleme (Colab)

1. Veriyi COCO'ya çevir: `python yolo_to_coco.py --veri /content/veri --cikti /content/dataset` (4 sınıf için `--sinif-sayisi 4`)
2. ModelMaker kurulumu: Python 3.10 ortamı + `git clone --depth 1 -b r11.0 https://github.com/t3gemstone/edgeai-tensorlab.git`,
   `cd edgeai-tensorlab/edgeai-modelmaker && ./setup_gpu.sh`
3. `modelmaker_config.yaml` dosyasını kopyala, `./run_modelmaker.sh AM67A /content/modelmaker_config.yaml` ile çalıştır.
4. Çıktı (`data/projects/sifir_atik/run/<tarih>/yolox_s_lite/`): `training/` (ONNX), `compilation/` (artifacts). Bunlar karta kopyalanır.

## Kurulum düzeltmesi + kontrol + eğitimi arka planda başlat (tek hücre)
`setup_gpu.sh`'ın son adımı (`pip install -r requirements_freeze.txt`) openxlab (setuptools~=60) ile setuptools==73 çakışmasından düşer; bu adım yalnızca sürüm sabitlemedir, çakışan satırlar çıkarılarak tekrarlanır.
```
%%bash
source /content/mm310/bin/activate
cd /content/edgeai-tensorlab/edgeai-modelmaker
grep -v -i -E "^(openxlab|opendatalab|setuptools|pip)==" requirements_freeze.txt > /content/freeze_duzgun.txt
pip install --no-input -r /content/freeze_duzgun.txt 2>&1 | tail -3
echo "=== kontrol ==="
python - <<'PY'
import torch, onnxruntime
print("torch", torch.__version__, "cuda:", torch.cuda.is_available())
print("ort", onnxruntime.get_available_providers())
import mmdet, edgeai_benchmark
print("mmdet", mmdet.__version__, "| edgeai_benchmark tamam")
PY
ls ../edgeai-benchmark/tools/tidl_tools_package 2>&1 | head
cp /content/challenge-01/takimlar/sifir-atik-tespiti/training/modelmaker_config.yaml /content/
setsid nohup ./run_modelmaker.sh AM67A /content/modelmaker_config.yaml > /content/mm.log 2>&1 &
sleep 90; tail -25 /content/mm.log
```

## mmcv'yi CUDA ile kaynaktan derle (`--no-build-isolation`) + matplotlib düzeltmesi + eğitimi başlat
mmcv 2.2.0 için torch 2.4'e uygun hazır wheel yok; `mim`/pip yalıtılmış ortamda derlerken torch'u göremediği için düşer.
```
%%bash
source /content/mm310/bin/activate
export MPLBACKEND=Agg
which nvcc || ls /usr/local/cuda*/bin/nvcc
python -c "import torch;print('torch cuda', torch.version.cuda)"
pip install -q ninja
export CUDA_HOME=$(dirname $(dirname $(which nvcc || echo /usr/local/cuda/bin/nvcc)))
export FORCE_CUDA=1 MMCV_WITH_OPS=1 TORCH_CUDA_ARCH_LIST="7.5" MAX_JOBS=4
pip install --no-input --no-build-isolation mmcv==2.2.0 2>&1 | tail -40
echo "=== kontrol ==="
python -c "import mmcv, mmdet, edgeai_benchmark; from mmcv.ops import nms; print('mmcv', mmcv.__version__, 'mmdet', mmdet.__version__, 'TAMAM')"
```
