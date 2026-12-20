# training/

Eğitim kartta yapılmaz. Eğitim verisi repoda değildir (bkz. ana README, "Eğitim verisi").

| Betik | Ne yapar | Ortam |
|---|---|---|
| `egit.py` | Etiketli fotoğrafları YOLO biçimine çevirir, YOLO26n'i eğitir, ayrılmış incirlerde ölçer | Python 3.11, `ultralytics` 8.4, PyTorch 2.6 (CUDA 12.4) |
| `disa_aktar.py` | `model/afla_yolo26n.pt` → ONNX (TIDL'e uygun 3 ham çıktı) | aynı + `onnx`, `onnxslim` |
| `tidl_derle.py` | ONNX → `model/artifacts*/` | `Dockerfile` (Ubuntu 22.04, Python 3.10) |
| `zemin_sinamasi.py` | Modelin incire mi zemine mi baktığını sınar | `egit.py` ile aynı |
| `onceki_mobilenetv2/` | Yalnızca sentetik veriyle eğitilen önceki modelin betikleri; artık kullanılmıyor | — |

## TIDL derlemesi

```bash
BASE=https://software-dl.ti.com/jacinto7/esd/tidl-tools/11_00_06_00
mkdir tidl && cd tidl && cp ../training/Dockerfile .
wget $BASE/OSRT_TOOLS/X86_64_LINUX/UBUNTU_22_04/onnxruntime_tidl-1.15.0-cp310-cp310-linux_x86_64.whl
wget $BASE/TIDL_TOOLS/AM67A/tidl_tools.tar.gz && tar xzf tidl_tools.tar.gz
docker build -t afla-tidl . && cd ..
# takım klasöründe; son iki bağımsız değişken: klasör adı ve bit
docker run --rm --shm-size 8g --security-opt seccomp=unconfined -v $PWD/tidl/tidl_tools:/tidl_tools:ro \
    -v $PWD:/w -v /kalibrasyon/klasoru:/k:ro -w /w afla-tidl python3 training/tidl_derle.py /k artifacts 8
```
