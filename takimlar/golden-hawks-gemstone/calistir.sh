#!/usr/bin/env bash
# Kartta: sudo ./calistir.sh [--kaydet] [--kaynak csi0|3|/dev/videoN ...]
# Varsayılan kaynak: CSI0'daki IMX219 (Raspberry Pi Camera V2), donanım ISP'si ile.
# Mac'ten tek komutla çalıştırmak ve http://localhost:8000 adresinde izlemek için: mac-izle.sh
set -euo pipefail
[ "$(id -u)" = 0 ] || { echo "sudo ile çalıştırın: sudo $0 $*"; exit 1; }
cd "$(dirname "$0")"
[ -f /opt/t3-edgeai-env ] || { echo "/opt/t3-edgeai-env yok: kartta t3-gem-o1-edgeai paketi kurulu değil."; exit 1; }

# Hangi kaynak seçildi? (--kaynak verilmezse csi0)
KAYNAK=csi0
ARGS=("$@")
for ((i = 0; i < ${#ARGS[@]}; i++)); do
  if [ "${ARGS[$i]}" = "--kaynak" ]; then KAYNAK="${ARGS[$((i + 1))]:-}"; fi
done

eski_kopyayi_kapat() {
  # Açık kalan kopya portu, kamerayı ve hızlandırıcıyı tutar. Düzgün kapat (asla kill -9 değil:
  # -9 hızlandırıcıyla iletişimi yarım bırakıyor, sonra kart yeniden başlatılmadan model açılmıyor).
  local desen="src/canli_tespit.py"
  pgrep -f "$desen" > /dev/null || return 0
  echo ">>> Çalışan eski kopya bulundu, düzgün kapatılıyor..."
  pkill -CONT -f "$desen" || true   # Ctrl+Z ile duraklatılmışsa önce devam ettir
  pkill -TERM -f "$desen" || true
  for _ in $(seq 1 20); do
    pgrep -f "$desen" > /dev/null || { echo ">>> Eski kopya kapandı."; return 0; }
    sleep 1
  done
  echo ">>> Eski kopya 20 sn'de kapanmadı. Kartı yeniden başlatın: sudo reboot"
  exit 1
}

kamera_hazirla() {
  # Sürücü açılışta kamerayı bulamadıysa bir kez daha bağla (asla unbind yapma: sürücü çöküyor).
  if [ ! -e /sys/bus/i2c/drivers/imx219/5-0010 ]; then
    echo ">>> IMX219 sürücüsü bağlı değil, bir kez bağlanıyor"
    echo 5-0010 > /sys/bus/i2c/drivers/imx219/bind 2> /dev/null || true
    sleep 2
  fi
  if [ ! -e /sys/bus/i2c/drivers/imx219/5-0010 ]; then
    cat << 'MESAJ'
>>> Kamera (IMX219) cevap vermiyor. Kontrol listesi:
    1. Kart KAPALIYKEN kabloyu takın: sudo poweroff, USB-C'yi çıkarın.
    2. Kablo "Camera Cable" olmalı ("Display Cable" değil).
    3. Kart tarafı J11 soketi (Ethernet'e UZAK olan, CSI0). Bakır uçlar soketin beyaz kısmına baksın.
    4. Kamera tarafında da sonuna kadar takın; kilitleri iki yandan eşit kapatın.
    5. Kameradaki küçük sensör konnektörüne bastırın.
    6. Kartı açın, 2 dk bekleyin, tekrar deneyin.
    Ayrıntı: dmesg | grep imx219
MESAJ
    exit 1
  fi
  /usr/local/bin/gem-camera-setup > /dev/null 2>&1 || true
  # TI CSI alıcısının formatı kameraya uymazsa akış "Broken pipe" ile başlamıyor.
  media-ctl -V '"30102000.ticsi2rx":0/0 [fmt:SRGGB8_1X8/1920x1080 field:none]' || true
  # Kamerayı uyku moduna sokma (akış başlangıcındaki I2C hatalarını azaltır).
  echo on > /sys/bus/i2c/devices/5-0010/power/control 2> /dev/null || true
  [ -e /dev/video-imx219-cam0 ] || { echo ">>> /dev/video-imx219-cam0 oluşmadı. Kartı yeniden başlatın."; exit 1; }
  echo ">>> Kamera hazır: /dev/video-imx219-cam0"
}

eski_kopyayi_kapat
# shellcheck disable=SC1091
source /opt/t3-edgeai-env
if [ "$KAYNAK" = "csi0" ]; then kamera_hazirla; fi
exec python3 src/canli_tespit.py "$@"
