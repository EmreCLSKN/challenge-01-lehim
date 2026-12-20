#!/bin/bash
# Sanal evde PX4 x500 drone'u otonom ucurur ve kayit alir.
# Kullanim: px4_ev_ucus.sh <oda_tohumu> <cikti_klasoru>
# DUNYA=vitrin_evi.py ile rastgele oda yerine dokulu vitrin evi kullanilir.
# Gereken: PX4-Autopilot (px4_sitl_default derlenmis), Gazebo Harmonic, MAVSDK-Python.
set -u
TOHUM=${1:-20001}
CIKTI=${2:-$HOME/t3/veri/px4_ucus/oda_$TOHUM}
BURASI=$(cd "$(dirname "$0")" && pwd)
SIM=$(cd "$BURASI/.." && pwd)
PX4=${PX4_KOK:-$HOME/kurtbey/PX4-Autopilot}
# MAVSDK-Python (klasik gRPC API, mavsdk<4) kurulu Python
PYMAV=${PYMAV:-$HOME/t3/venv-ucus/bin/python}
CALISMA=$HOME/t3/px4_ev
mkdir -p "$CALISMA" "$CIKTI"
rm -f "$CIKTI/dur"

# 1) dunya + model
python3 "$SIM/${DUNYA:-ev_dunyasi.py}" --px4 --tohum "$TOHUM" --cikti "$CALISMA/ev.sdf" --bilgi "$CIKTI/oda.json" > /dev/null
rm -rf "$PX4/Tools/simulation/gz/models/x500_ev"
cp -r "$SIM/modeller/x500_ev" "$PX4/Tools/simulation/gz/models/"

# 2) PX4 icin ayri calisma klasoru (onceki projelerin parametrelerine dokunmamak icin)
ROOT=$CALISMA/rootfs
rm -rf "$ROOT"; mkdir -p "$ROOT"
ln -s "$PX4/build/px4_sitl_default/etc" "$ROOT/etc"
cp "$PX4/build/px4_sitl_default/rootfs/gz_env.sh" "$ROOT/"

ortak="HOME=$HOME USER=$USER PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin GZ_IP=127.0.0.1 GZ_DISTRO=harmonic"

# 3) Gazebo (ekransiz, sensorler render edilir)
( cd "$ROOT" && exec env -i $ortak bash -c "source ./gz_env.sh && exec gz sim -r -s --headless-rendering $CALISMA/ev.sdf" ) \
    > "$CIKTI/gz.log" 2>&1 &
GZ=$!
for _ in $(seq 1 40); do
  env -i $ortak gz topic -l 2>/dev/null | grep -q "^/world/ev/clock$" && break
  sleep 1
done
echo "gazebo hazir"

# 4) PX4 SITL (x500 hava araci ayarlari, kameralı x500_ev govdesi, sarj istasyonunun ustunde)
( cd "$ROOT" && exec env -i $ortak HEADLESS=1 PX4_GZ_STANDALONE=1 PX4_GZ_WORLD=ev PX4_SYS_AUTOSTART=4001 \
    PX4_SIM_MODEL=gz_x500_ev PX4_GZ_MODEL_POSE="0,0,0.08,0,0,0" PX4_GZ_NO_FOLLOW=1 \
    bash -c "source ./gz_env.sh && exec $PX4/build/px4_sitl_default/bin/px4 -d" ) > "$CIKTI/px4.log" 2>&1 &
PX=$!
for _ in $(seq 1 60); do
  grep -q "Ready for takeoff\|home set" "$CIKTI/px4.log" 2>/dev/null && break
  sleep 1
done
echo "px4: $(grep -m1 -o 'Ready for takeoff\|home set' "$CIKTI/px4.log" || echo 'hazir mesaji yok')"

# 5) kayit + otonom ucus
python3 "$BURASI/kaydedici.py" --cikti "$CIKTI" --bilgi "$CIKTI/oda.json" > "$CIKTI/kayit.log" 2>&1 &
KY=$!
sleep 3
timeout 400 "$PYMAV" "$BURASI/ucus.py" --bilgi "$CIKTI/oda.json" --kayit "$CIKTI/ucus.json" 2>&1 | tee "$CIKTI/ucus.log"

# 6) kapat
touch "$CIKTI/dur"; sleep 2
kill $KY 2>/dev/null
kill $PX 2>/dev/null; sleep 2
pkill -f "gz sim -r -s --headless-rendering $CALISMA/ev.sdf" 2>/dev/null
kill $GZ 2>/dev/null; sleep 2
pkill -9 -f "$CALISMA/ev.sdf" 2>/dev/null
tail -1 "$CIKTI/kayit.log"
echo "drone kareleri: $(ls "$CIKTI/drone" 2>/dev/null | grep -c jpg), takip: $(ls "$CIKTI/takip" 2>/dev/null | wc -l)"
echo UCUS_BITTI
