#!/bin/bash
# 2026-12-16 pist oncesi hizli kontrol (yalniz okur, hicbir seyi degistirmez). Kartta: ./kontrol.sh
# Surus calisiyorsa (baslat.sh) panelden fps / kamera gecikmesi / enkoder kuyrugunu da gosterir.
echo "== Islemci =="
for c in /sys/devices/system/cpu/cpu[0-9]*; do
  f=$c/cpufreq
  [ -d "$f" ] && echo "$(basename $c): $(cat $f/scaling_governor) $(( $(cat $f/scaling_cur_freq) / 1000 )) MHz (en cok $(( $(cat $f/cpuinfo_max_freq) / 1000 )))"
done
if grep -qv performance /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor 2>/dev/null; then
  echo "  -> governor 'performance' degil. Tam hiza sabitlemek icin:"
  echo "     echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor"
fi
echo "== Sicaklik =="
for z in /sys/class/thermal/thermal_zone*; do
  echo "$(cat $z/type): $(( $(cat $z/temp) / 1000 )) C"
done
echo "== C7x / TIDL =="
if [ -r /opt/vision_apps/vx_app_arm_remote_log.out ]; then
  grep -c "Init ... Done" /opt/vision_apps/vx_app_arm_remote_log.out | sed 's/^/"Init ... Done" satiri: /'
else
  sudo -n tail -c 4000 /opt/vision_apps/vx_app_arm_remote_log.out 2>/dev/null | grep -c "Init ... Done" | sed 's/^/"Init ... Done" satiri: /' \
    || echo "uzak cekirdek gunlugu okunamadi"
fi
echo "== Surus (panel :8084) =="
D=$(curl -s -m 3 127.0.0.1:8084/durum)
if [ -z "$D" ]; then
  echo "surus calismiyor (once ./baslat.sh)"
  exit 0
fi
echo "$D" | python3 -c '
import json, sys
d = json.load(sys.stdin)
o = d.get("odo") or {}
print("fps", d.get("fps"), "| kare yasi", d.get("kare_yas_ms"), "ms | kamera damgasi yasi", d.get("pts_yas_ms"), "ms")
print("model", d.get("model"), "| hiz", d.get("hiz_otonom"))
print("enkoder kuyrugu", o.get("kuyruk"), "| atilan", o.get("atilan"), "| paket/sn", o.get("hz"))
if (d.get("pts_yas_ms") or 0) > 250:
    print("  -> kamera gecikmesi yuksek: hiz 50 benzetimde ancak ~200 ms altinda virajda kaliyor; 35 daha guvenli")
'
top -b -n 1 -p "$(cat surus.pid 2>/dev/null || pgrep -f surus_o1.py | head -1)" 2>/dev/null | tail -2
