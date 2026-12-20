#!/bin/bash
# 2026-12-09 takim: "g24 yapalim" -> acilista v8 g24 (CM3W mIoU 0,636, kartta 17,8 ms); M ile v7 / YOLO
# 2026-12-08 takim: v7 daha iyi -> acilista v7 (M ile v6c / YOLO)
# O1 serit surusu (MEB surus.py portu). Kartta: ~/meb/otonom/baslat.sh  -> laptop: ssh -L 8094:127.0.0.1:8084
cd "$(dirname "$0")"
# Varsayilan model: teslim reposundaki model/v8_g24.onnx (+ model/v8_g24_tidl/). Kartta baska dosya: MODELLER=yol.onnx ./baslat.sh
./durdur.sh >/dev/null 2>&1
[ -x ../durdur.sh ] && ../durdur.sh >/dev/null 2>&1   # elle_surus da PCA9685'e yazar; ikisi ayni anda calismaz
if [ -e /dev/video-imx708-cam0 ]; then   # 2026-12-09 CM3 Wide (IMX708): tam gorus 2304x1296, 56 fps (takim: "genis aci olsun")
  sudo -n ./imx708_kip.sh 2304 1296 40 >/dev/null || echo "UYARI: imx708 kipi kurulamadi"
else
sudo -n env IMX219_CAM_FMT="[fmt:SRGGB10_1X10/1640x1232]" /usr/local/bin/gem-camera-setup >/dev/null 2>&1
sudo -n media-ctl -V '"30102000.ticsi2rx":0/0 [fmt:SRGGB10_1X10/1640x1232 field:none]'
fi
# 2026-12-15: onceki gunluk silinmesin (13 Ara yesil isik arizasinin gunlugu yeniden baslatmada ezildi); son 10 saklanir
[ -s surus.log ] && mv surus.log "surus.log.$(date -r surus.log +%Y%m%d_%H%M%S)"
ls -1t surus.log.2* 2>/dev/null | tail -n +11 | xargs -r rm -f
# 2026-12-15 13:5x olcum (DUR, MASKE, 30'ar sn): KAMERA_OKUYUCU 0 -> 1: kare_yas 543 -> 188 ms, pts_yas 387 -> 22 ms,
# fps 16,9 -> 15,8, Python CPU %163 -> %184; kamera 54 ornek/sn veriyor. Geri: KAMERA_OKUYUCU=0 ./baslat.sh
# 2026-12-15 olcum (DUR, 30 sn): OpenCV 4 is parcacigindan 3u bos donuyordu (Python %243 -> %195 CPU);
# cizim 20 -> seyrek: fps 12,6 -> 14,4. Geri: OPENCV_FOR_THREADS_NUM=4 CIZIM_ARALIK=0.05 ./baslat.sh
sudo -n setsid env KAMERA_CEVIR=0 ORT_IPLIK="${ORT_IPLIK-1}" OPENCV_FOR_THREADS_NUM="${OPENCV_FOR_THREADS_NUM:-1}" CIZIM_ARALIK="${CIZIM_ARALIK:-0.2}" KAMERA_OKUYUCU="${KAMERA_OKUYUCU:-1}" SUNUCU_ADRES="${SUNUCU_ADRES-0.0.0.0}" PYTHONPATH=/home/gemstone/.local/lib/python3.10/site-packages \
  python3 surus_o1.py "${MODELLER:-../../model/v8_g24.onnx}" 8084 > surus.log 2>&1 < /dev/null &
echo $! > surus.pid
sleep 12
curl -s 127.0.0.1:8084/durum | head -c 600; echo
