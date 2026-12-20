#!/bin/bash
# Demo videosu icin 4 farkli odada (egitim/testte olmayan tohumlar 20001-20004) PX4 ucusu yapar
# ve kareleri tek klasorde toplar: ~/t3/veri/px4_demo/{drone,takip}
B=$(cd "$(dirname "$0")" && pwd)
K=$HOME/t3/veri/px4_ucus
for t in 20001 20002 20003 20004; do
  rm -rf "$K/oda_$t"
  bash "$B/px4_ev_ucus.sh" $t "$K/oda_$t" 2>&1 | grep -E "^->|indi|drone kareleri|HATA|Error|Traceback"
done
python3 "$B/demo_hazirla.py" --kayitlar $K/oda_20001 $K/oda_20002 $K/oda_20003 $K/oda_20004 --cikti $HOME/t3/veri/px4_demo
echo DEMO_BITTI
