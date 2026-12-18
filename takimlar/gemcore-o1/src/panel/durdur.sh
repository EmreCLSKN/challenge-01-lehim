#!/bin/bash
# Programi durdurur: yalniz python surecine SIGTERM (sudo'ya da gonderilirse sinyal iki kez gelir).
# Program motorlara 965 yollar, TIDL oturumunu birakir, sonra cikar. PID dosyasindan; pgrep -f kullanmaz.
cd "$(dirname "$0")"
[ -f surus.pid ] || { echo "pid dosyasi yok"; exit 0; }
P=$(cat surus.pid)
if [ "$(cat /proc/$P/comm 2>/dev/null)" = "sudo" ]; then C=$(pgrep -P "$P" -x python3); [ -n "$C" ] && P=$C; fi
sudo -n kill "$P" 2>/dev/null
for i in $(seq 1 40); do [ -d "/proc/$P" ] || break; sleep 0.5; done
[ -d "/proc/$P" ] && echo "UYARI: surec 20 sn'de kapanmadi ($P)"
rm -f surus.pid
grep -a kapanis surus.log || echo "uyari: kapanis satiri yok"
