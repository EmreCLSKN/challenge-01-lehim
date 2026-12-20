#!/usr/bin/env bash
# Merlin stereo 3B harita + YOLOX insan tespiti/takibi: 2x Raspberry Pi Camera v2 (IMX219).
#   SOL = CSI0 (imx219 5-0010), SAG = CSI1 (imx219 3-0010). Sensor 1640x1232 (2x2 binning, tam gorus acisi).
#   ISP (VPAC VISS) -> MSC -> LDC (VPAC) -> SDE (DMPAC) derinlik; sol 640x480 -> YOLOX-S (C7x) + H.264 (Wave5).
# Servis: merlin-stereo.service (merlin-v2-camera / merlin-insan-takip ile cakisir). Durdurma: TEK SIGINT.
# Eski IMX296 surumu: git gecmisi (63e1fab).
set -Eeuo pipefail
HERE="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
FPS="${FPS:-20}"  # 20 fps: SDE + sag duzeltme + YOLO 3 cekirdege rahat sigsin (25te SDE ~17-20 fps dalgalaniyordu)
MODEL="${MODEL:-s}"
DISP_MAX="${DISP_MAX:-63}"  # 4 cm tabanda 63 px ~ 0,55 m en yakin. 127 DENENDI (2026-12-20): bu eklenti surumunde SDE cikisi dikey cizgili cop, KULLANMA
PORT="${PORT:-8090}"
RTSP_PORT="${RTSP_PORT:-8554}"
MAVLINK_PORT="${MAVLINK_PORT:-14550}"
C7X_CORE="${C7X_CORE:-2}"
CALIB="${CALIB:-$HERE/kalibrasyon/stereo.yaml}"
CW=1640; CH=1232
# Kalibrasyonsuz hizalama: kalibrasyon/hizala.py sag kamera icin afin duzeltme yazar (2026-12-20: sag kamera
# solun 57 px altinda ve 1,4 derece yatik). Motor sag goruntuyu SDE'den once CPU'da duzeltir.
# Motor calisirken surekli oz-hizalama yapar ve sonucu dakikada bir ALIGN_SAVE'e yazar; sonraki acilis oradan baslar.
ALIGN_SAVE="${ALIGN_SAVE:-/var/lib/merlin-stereo/hiza.yaml}"
if [ -z "${ALIGN:-}" ]; then
  ALIGN="$HERE/kalibrasyon/hiza.yaml"
  [ -s "$ALIGN_SAVE" ] && ALIGN="$ALIGN_SAVE"
fi
mkdir -p "$(dirname "$ALIGN_SAVE")" 2>/dev/null || true
# Kameralar drone onundeki levhada 45 derece one-asagi egik (kullanici, 2026-12-20). Negatif = asagi.
CAM_PITCH="${CAM_PITCH:--45}"
DCC=/opt/imaging/imx219/linear
SENSOR=SENSOR_SONY_IMX219_RPI

source /opt/t3-edgeai-env >/dev/null 2>&1 || true
[ -f /etc/default/merlin-stereo ] && source /etc/default/merlin-stereo
# Sistem tiovx eklentisi (IMX219 + ae-mode destekli); camera/v2 ile ayni kayit dosyasi
unset GST_PLUGIN_PATH
export GST_REGISTRY_1_0=/var/tmp/merlin-v2-gst-registry.bin
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

ORTAK=(--calib "$CALIB" --model "$MODEL" --fps "$FPS" --disparity-max "$DISP_MAX" --port "$PORT"
       --rtsp-port "$RTSP_PORT" --mavlink-port "$MAVLINK_PORT" --web-dir "$HERE/web" --c7x-core "$C7X_CORE"
       --sensor-name "$SENSOR" --cam-width "$CW" --cam-height "$CH"
       --dcc-viss "$DCC/dcc_viss_10b_${CW}x${CH}.bin" --dcc-2a "$DCC/dcc_2a_10b_${CW}x${CH}.bin"
       --align "$ALIGN" --align-save "$ALIGN_SAVE" --camera-pitch "$CAM_PITCH" --all-classes)

for a in "$@"; do
  [ "$a" = "--synthetic-nv12" ] && exec "$HERE/engine/merlin_stereo" "${ORTAK[@]}" "$@"
done

kamera_kur() {   # $1 = varlik adi ("imx219 5-0010"); cikti: subdev|video
  local ent="$1" m out bridge ticsi subdev video
  for m in /dev/media*; do
    out="$(media-ctl -d "$m" -p 2>/dev/null || true)"
    echo "$out" | grep -q "entity [0-9]*: $ent (" || continue
    bridge="$(echo "$out" | sed -n 's/^- entity [0-9]*: \([^ (]*csi-bridge[^ (]*\) (.*/\1/p' | head -n1)"
    ticsi="$(echo "$out" | sed -n 's/^- entity [0-9]*: \([^ (]*ticsi2rx\) (.*/\1/p' | head -n1)"
    subdev="$(media-ctl -d "$m" -p -e "$ent" | awk '/device node name/ {print $4; exit}')"
    video="$(media-ctl -d "$m" -p -e "$ticsi context 0" | awk '/device node name/ {print $4; exit}')"
    local fmt="[fmt:SRGGB10_1X10/${CW}x${CH} field:none]"
    media-ctl -d "$m" -V "\"$ent\":0 $fmt" >&2
    for p in "\"$bridge\":0" "\"$bridge\":1" "\"$ticsi\":0" "\"$ticsi\":1"; do media-ctl -d "$m" -V "$p $fmt" >&2 || true; done
    v4l2-ctl -d "$video" --set-fmt-video=width=$CW,height=$CH,pixelformat=RG10 >&2
    local pr hb vb
    pr="$(v4l2-ctl -d "$subdev" --get-ctrl=pixel_rate | awk '{print $2}')"
    hb="$(v4l2-ctl -d "$subdev" --get-ctrl=horizontal_blanking | awk '{print $2}')"
    vb="$(awk -v p="$pr" -v w="$CW" -v hb="$hb" -v h="$CH" -v f="$FPS" 'BEGIN { v = int(p / ((w + hb) * f) + 0.5) - h; if (v < 4) v = 4; print v }')"
    v4l2-ctl -d "$subdev" --set-ctrl=vertical_blanking="$vb",test_pattern=0,digital_gain=256 >&2
    echo "$subdev|$video"
    return 0
  done
  return 1
}

L="$(kamera_kur "imx219 5-0010" || true)"
R="$(kamera_kur "imx219 3-0010" || true)"
if [ -z "$L" ] || [ -z "$R" ]; then
  echo "HATA: iki IMX219 bulunamadi: SOL(CSI0)=${L:-YOK} SAG(CSI1)=${R:-YOK}" >&2
  exit 1
fi
IFS='|' read -r L_SUB L_VID <<< "$L"
IFS='|' read -r R_SUB R_VID <<< "$R"
echo "Merlin stereo: SOL($L_VID $L_SUB) SAG($R_VID $R_SUB) ${CW}x${CH} @ ${FPS} fps, C7x core $C7X_CORE"
[ "${KUR_SADECE:-0}" = 1 ] && { echo "L_VID=$L_VID L_SUB=$L_SUB R_VID=$R_VID R_SUB=$R_SUB"; exit 0; }
exec "$HERE/engine/merlin_stereo" "${ORTAK[@]}" \
  --left-dev "$L_VID" --left-subdev "$L_SUB" --right-dev "$R_VID" --right-subdev "$R_SUB" "$@"
