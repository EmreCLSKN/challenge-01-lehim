#!/usr/bin/env bash
# Egitim ortamini kurar. Buyuk paketler tek tek, kaldigi yerden surerek iner ve SHA256 ile dogrulanir.
# triton listede yok: yalnizca torch.compile icin gerekir, burada kullanilmaz.
# Kullanim: 00_ortam_kur.sh <uv yolu> <paket indirme klasoru>
UV=$1; D=$2; P=$(cd "$(dirname "$0")/.." && pwd); PY=$P/ortam/bin/python; mkdir -p "$D"; cd "$P/araclar"
export UV_HTTP_TIMEOUT=1800 UV_CONCURRENT_DOWNLOADS=1 UV_PYTHON_INSTALL_DIR=$P/araclar/python VIRTUAL_ENV=$P/ortam
g() { echo "[$(date +%T)] $*"; }
dene() { for i in $(seq 1 60); do "$@" > "$D/son.log" 2>&1 && return 0; g "tekrar $i: $(tail -1 "$D/son.log" | cut -c1-120)"; sleep 10; done; g BASARISIZ; tail -5 "$D/son.log"; exit 1; }
[ -x "$PY" ] || dene $UV venv --python 3.10 --python-preference only-managed "$P/ortam"
dene $UV pip install "setuptools==73.0.0" wheel ninja cython "numpy==1.26.4" pip
while read -r url sha ad; do
  for i in $(seq 1 400); do
    [ -f "$D/$ad" ] && { [ "$sha" = - ] || echo "$sha  $D/$ad" | sha256sum -c --quiet 2>/dev/null; } && { g "tamam $ad"; break; }
    curl -fsSL --connect-timeout 30 --speed-limit 500 --speed-time 60 -C - -o "$D/$ad" "$url"; r=$?
    if [ $r = 0 ] && [ "$sha" != - ] && ! echo "$sha  $D/$ad" | sha256sum -c --quiet 2>/dev/null; then g "bozuk, bastan: $ad"; rm -f "$D/$ad"; fi
    [ $r = 33 ] && rm -f "$D/$ad"; [ $r = 0 ] || { [ $((i % 10)) = 0 ] && g "$ad deneme $i (curl $r) $(stat -c %s "$D/$ad" 2>/dev/null) bayt"; sleep 5; }
  done
  [ -f "$D/$ad" ] || { g "BASARISIZ $ad"; exit 1; }
done < "$P/egitim/tekerlek_listesi.txt"
dene $UV pip install --no-index --no-deps "$D"/*.whl
dene $UV pip install "mmcv==2.2.0" --find-links https://download.openmmlab.com/mmcv/dist/cu121/torch2.4.0/index.html --only-binary mmcv
dene $UV pip install torchinfo pydot mmengine "opencv-python-headless<4.12" matplotlib pycocotools scipy shapely six terminaltables tqdm loguru einops "protobuf==3.20.3" onnx==1.14.0 onnxsim psutil pillow tabulate colorama PyYAML "numpy==1.26.4"
dene $UV pip install --no-build-isolation --no-deps -e ./edgeai-mmdetection -e ./torchmodelopt
g KURULUM BITTI
