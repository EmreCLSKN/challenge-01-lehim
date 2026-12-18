#!/bin/bash
# T3 Gemstone O1 uzerinde: (1) resmi degerlendirme, (2) canli demo.
# Repo kok dizininden root olarak calistirin:  sudo bash takimlar/kurtbey/kart_demo.sh <px4_demo_klasoru>
# <px4_demo_klasoru>: icinde drone/ ve takip/ bulunan simulasyon ucus kareleri (training/sim/px4/demo_ucuslari.sh ciktisi)
set -e
DEMO=${1:-$HOME/px4_demo}
[ -f /opt/t3-edgeai-env ] && source /opt/t3-edgeai-env
python3 -c "import onnxruntime as o; print('onnxruntime', o.__version__, o.get_available_providers())"
echo "=== 1) resmi degerlendirme (test-seti -> sonuc.json)"
python3 olcum/calistir.py --takim kurtbey
echo "=== 2) canli demo: tarayicida http://localhost:8080 (Ctrl+C ile durur)"
exec python3 takimlar/kurtbey/src/canli_demo.py --model takimlar/kurtbey/model \
    --kareler "$DEMO/drone" --takip "$DEMO/takip" --dongu
