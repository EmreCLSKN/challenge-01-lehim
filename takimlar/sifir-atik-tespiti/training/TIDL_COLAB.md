# TIDL derlemesi (Colab, x86)

TIDL araçları Ubuntu 22.04 + Python 3.10 ister; Colab'ın Python'u daha yeni olduğu için aşağıda ayrı bir Python 3.10 ortamı kurulur. Araç sürümü kartla aynı olmalıdır (`11_00_08_00`, SoC `am67a`); sürüm uyuşmazsa kartta "network version mismatch" hatası alınır.

Hücre 1: kurulum (~5 dk)
```
%%bash
pip -q install uv
uv venv --python 3.10 /content/tidl310
uv pip install --python /content/tidl310/bin/python "numpy==1.23.0" "onnx==1.14.0" "protobuf==3.20.3" pillow pyyaml "opencv-python-headless==4.9.0.80"
R=https://software-dl.ti.com/jacinto7/esd/tidl-tools/11_00_08_00
uv pip install --python /content/tidl310/bin/python $R/OSRT_TOOLS/X86_64_LINUX/UBUNTU_22_04/onnxruntime_tidl-1.15.0-cp310-cp310-linux_x86_64.whl
mkdir -p /content/tidl && cd /content/tidl
wget -q $R/TIDL_TOOLS/AM67A/tidl_tools.tar.gz && tar xzf tidl_tools.tar.gz
cd tidl_tools && ln -sf libvx_tidl_rt.so libvx_tidl_rt.so.1.0
```

Hücre 2: kalibrasyon görüntüleri (eğitim dışı, 50 adet) ve model
```
%%bash
mkdir -p /content/kalib && ls /content/veri/images/val/*.jpg | head -50 | xargs -I{} cp {} /content/kalib/
cp /content/challenge-01/takimlar/sifir-atik-tespiti/training/runs/detect/runs/sifir_atik/weights/best.onnx /content/sifir_atik_320.onnx
```

Hücre 3: derleme (tek hücre; hata verirse çıktısını gönderin)
```
%%bash
set +e
cat /etc/os-release | grep PRETTY
apt-get -qq install -y libyaml-cpp-dev libglib2.0-dev > /dev/null 2>&1
R=https://software-dl.ti.com/jacinto7/esd/tidl-tools/11_00_08_00/OSRT_TOOLS/X86_64_LINUX/UBUNTU_22_04
mkdir -p /content/tidl/osrt_deps/opencv_4.2.0_x86_u22 && cd /content/tidl/osrt_deps
[ -d opencv_4.2.0_x86_u22/opencv ] || (wget -q $R/opencv_4.2.0_x86_u22.tar.gz && tar xf opencv_4.2.0_x86_u22.tar.gz -C opencv_4.2.0_x86_u22 --strip-components 1)
export TIDL_TOOLS_PATH=/content/tidl/tidl_tools
export LD_LIBRARY_PATH=$TIDL_TOOLS_PATH:/content/tidl/osrt_deps:/content/tidl/osrt_deps/opencv_4.2.0_x86_u22/opencv:$LD_LIBRARY_PATH
echo "--- eksik kütüphaneler (boşsa iyi) ---"
ldd $TIDL_TOOLS_PATH/libtidl_onnxrt_EP.so | grep "not found"
echo "--- derleme ---"
cd /content/challenge-01 && git pull -q origin claude/project-thread-rv7098
cd takimlar/sifir-atik-tespiti/training
rm -rf /content/artifacts
# 5x5 MaxPool -> 2x(3x3) ve DFL/kodlama kısmını kes (altı ham çıktı; kodlama CPU'da)
/content/tidl310/bin/python onnx_tidl_hazirla.py /content/sifir_atik_320.onnx /content/sifir_atik_320_tidl.onnx
/content/tidl310/bin/python tidl_derle.py --model /content/sifir_atik_320_tidl.onnx --kalibrasyon-klasor /content/kalib --artifacts /content/artifacts --debug-level 1 --cikti-16bit 2>&1 | tail -80
ls /content/artifacts
```

Hücre 4: çıktıyı paketle
```
!cd /content && zip -rq artifacts.zip artifacts && ls -la artifacts.zip && ls artifacts
from google.colab import files; files.download('/content/artifacts.zip'); files.download('/content/sifir_atik_320_tidl.onnx')
```
Repoda: `artifacts.zip` içeriğini `model/artifacts/` altına, `sifir_atik_320_tidl.onnx` dosyasını `model/` altına koyun (artifacts bu modele aittir).

## Teşhis hücresi (üç deneme tek seferde)
```
%%bash
set +e
export TIDL_TOOLS_PATH=/content/tidl/tidl_tools
export LD_LIBRARY_PATH=$TIDL_TOOLS_PATH:/content/tidl/osrt_deps:/content/tidl/osrt_deps/opencv_4.2.0_x86_u22/opencv:$LD_LIBRARY_PATH
cd /content/challenge-01 && git pull -q origin claude/project-thread-rv7098
cd takimlar/sifir-atik-tespiti/training
PY=/content/tidl310/bin/python
oz() { grep -E "Bitti|HATA|LayerIndex|Derlenmiş|CPU'ya|Unknown|not supported" ; }
$PY ortam_testi_onnx.py /content/test_kucuk.onnx
echo "=== A: küçük model ==="
$PY tidl_derle.py --model /content/test_kucuk.onnx --kalibrasyon-klasor /content/kalib --artifacts /content/art_A 2>&1 | oz
echo "=== B: asıl model ==="
$PY tidl_derle.py --model /content/sifir_atik_320_tidl.onnx --kalibrasyon-klasor /content/kalib --artifacts /content/art_B 2>&1 | oz
echo "=== C: asıl model, Sigmoid/Mul CPU'da ==="
$PY tidl_derle.py --model /content/sifir_atik_320_tidl.onnx --kalibrasyon-klasor /content/kalib --artifacts /content/art_C --deny-tur "Sigmoid,Mul" 2>&1 | oz
```

## ReLU ile yeniden eğitim + derleme (tek hücre)
```
%%bash
set +e
export TIDL_TOOLS_PATH=/content/tidl/tidl_tools
export LD_LIBRARY_PATH=$TIDL_TOOLS_PATH:/content/tidl/osrt_deps:/content/tidl/osrt_deps/opencv_4.2.0_x86_u22/opencv:$LD_LIBRARY_PATH
cd /content/challenge-01 && git pull -q origin claude/project-thread-rv7098
cd takimlar/sifir-atik-tespiti/training
python egit_colab.py --data /content/veri/data.yaml --epochs 60 --relu --cikti-klasor /content/relu 2>&1 | grep -E "mAP|BİLGİ|HATA|ONNX kaydedildi|Error"
PY=/content/tidl310/bin/python
$PY onnx_tidl_hazirla.py /content/relu/sifir_atik_320.onnx /content/sifir_atik_320_tidl.onnx
rm -rf /content/artifacts
$PY tidl_derle.py --model /content/sifir_atik_320_tidl.onnx --kalibrasyon-klasor /content/kalib --artifacts /content/artifacts --cikti-16bit 2>&1 | tail -15
ls /content/artifacts
cd /content && zip -rq artifacts.zip artifacts && ls -la artifacts.zip
```

## Kalan SiLU'ları ReLU yap + ince ayar (15 epoch) + derleme (tek hücre)
```
%%bash
set +e
export TIDL_TOOLS_PATH=/content/tidl/tidl_tools
export LD_LIBRARY_PATH=$TIDL_TOOLS_PATH:/content/tidl/osrt_deps:/content/tidl/osrt_deps/opencv_4.2.0_x86_u22/opencv:$LD_LIBRARY_PATH
cd /content/challenge-01 && git pull -q origin claude/project-thread-rv7098
cd takimlar/sifir-atik-tespiti/training
BEST=$(ls -t $(find /content -name best.pt) | head -1); echo "başlangıç ağırlığı: $BEST"; cp $BEST /content/relu_baslangic.pt
python egit_colab.py --data /content/veri/data.yaml --agirlik /content/relu_baslangic.pt --epochs 15 --relu --cikti-klasor /content/relu 2>&1 | grep -E "mAP@0.5 \(val\)|BİLGİ|HATA|ONNX kaydedildi|Error"
PY=/content/tidl310/bin/python
$PY onnx_tidl_hazirla.py /content/relu/sifir_atik_320.onnx /content/sifir_atik_320_tidl.onnx
rm -rf /content/artifacts
$PY tidl_derle.py --model /content/sifir_atik_320_tidl.onnx --kalibrasyon-klasor /content/kalib --artifacts /content/artifacts --cikti-16bit 2>&1 | tail -15
ls /content/artifacts
cd /content && zip -rq artifacts.zip artifacts && ls -la artifacts.zip
```

## Split->Slice + hatalı düğümü bul (tek hücre)
```
%%bash
set +e
export TIDL_TOOLS_PATH=/content/tidl/tidl_tools
export LD_LIBRARY_PATH=$TIDL_TOOLS_PATH:/content/tidl/osrt_deps:/content/tidl/osrt_deps/opencv_4.2.0_x86_u22/opencv:$LD_LIBRARY_PATH
cd /content/challenge-01 && git pull -q origin claude/project-thread-rv7098
cd takimlar/sifir-atik-tespiti/training
PY=/content/tidl310/bin/python
$PY onnx_split_slice.py /content/sifir_atik_320_tidl.onnx /content/sifir_atik_320_tidl_ss.onnx
rm -rf /content/artifacts
$PY tidl_derle.py --model /content/sifir_atik_320_tidl_ss.onnx --kalibrasyon-klasor /content/kalib --artifacts /content/artifacts 2>&1 | grep -E "Derlenmiş|Subgraph Compiled|LayerIndex|HATA"
if [ -n "$(ls /content/artifacts/*.bin 2>/dev/null)" ]; then echo "=== SPLIT->SLICE ÇÖZDÜ ==="; cd /content && zip -rq artifacts.zip artifacts && ls -la artifacts.zip; else echo "=== ÇÖZMEDİ, hatalı düğüm aranıyor ==="; $PY tidl_bisect.py --model /content/sifir_atik_320_tidl_ss.onnx --kalibrasyon-klasor /content/kalib; fi
```

## TI model zoo: hazır YOLOX-S-lite (COCO, 640) derlemesi (mmcv gerekmez)
```
%%bash
set +e
export TIDL_TOOLS_PATH=/content/tidl/tidl_tools
export LD_LIBRARY_PATH=$TIDL_TOOLS_PATH:/content/tidl/osrt_deps:/content/tidl/osrt_deps/opencv_4.2.0_x86_u22/opencv:$LD_LIBRARY_PATH
cd /content/challenge-01 && git pull -q origin claude/project-thread-rv7098
mkdir -p /content/zoo && cd /content/zoo
Z=http://software-dl.ti.com/jacinto7/esd/modelzoo/latest/models/vision/detection/coco/edgeai-mmdet
wget -q $Z/yolox_s_lite_640x640_20220221_model.onnx $Z/yolox_s_lite_640x640_20220221_model.prototxt
ls -la /content/zoo
cd /content/challenge-01/takimlar/sifir-atik-tespiti/training
/content/tidl310/bin/python tidl_derle.py --model /content/zoo/yolox_s_lite_640x640_20220221_model.onnx --meta-prototxt /content/zoo/yolox_s_lite_640x640_20220221_model.prototxt --onisleme yolox --girdi-boyutu 640 --kalibrasyon-klasor /content/kalib --artifacts /content/art_zoo 2>&1 | tail -25
ls /content/art_zoo
```
