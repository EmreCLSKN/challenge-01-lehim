#!/usr/bin/env bash
# Uzak T3 Gemstone O1 oturumunun ilk dakikasında çalıştırın: ortamın referans ortamla aynı olup olmadığını ve
# TIDL hızlandırıcısının görünüp görünmediğini yazar. Çıktıyı olduğu gibi takıma iletin.
#   sudo bash src/kart_kontrol.sh
set -u
echo "== Kart ve işletim sistemi"
uname -a
grep PRETTY_NAME /etc/os-release
cat /proc/device-tree/model 2>/dev/null; echo
echo "== Edge AI paketleri"
dpkg-query -W -f='${Package} ${Version}\n' t3-gem-o1-edgeai t3-edgeai-dev arm-tidl-j722s t3-onnxruntime 2>&1
grep -o 'k3-am67a-t3-gem-o1-edgeai-apps.dtbo' /boot/uEnv.txt || echo "UYARI: edgeai overlay uEnv.txt'de yok"
echo "== Python"
# shellcheck disable=SC1091
[ -f /opt/t3-edgeai-env ] && source /opt/t3-edgeai-env
python3 - <<'PY'
import sys
print("python", sys.version.split()[0])
for ad in ("numpy", "cv2", "onnxruntime"):
    try:
        m = __import__(ad)
        print(ad, getattr(m, "__version__", "?"))
    except Exception as e:
        print(ad, "YOK:", e)
try:
    import onnxruntime as ort
    print("saglayicilar", ort.get_available_providers())
except Exception:
    pass
try:
    import cv2
    print("cv2 GUI:", "GTK" if "GTK" in cv2.getBuildInformation() else "yok (pencere yerine --http kullanin)")
except Exception:
    pass
PY
echo "== Bellek / disk"
free -h | head -2
df -h "$HOME" | tail -1
echo "== Kamera aygıtları"
ls /dev/video* 2>/dev/null || echo "yok (uzak kartta beklenen durum)"
