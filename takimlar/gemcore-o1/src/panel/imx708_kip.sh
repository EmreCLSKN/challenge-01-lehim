#!/bin/sh
# kullanim: kip.sh GEN YUK VBLANK   (gecici, imx708-setup'a dokunmaz)
W=$1; H=$2; VB=$3; m=/dev/media0
s=$(cat /sys/class/video4linux/$(basename $(readlink -f /dev/v4l-imx708-subdev0))/name)
t="[fmt:SRGGB10_1X10/${W}x${H} field:none]"
for e in "$s" cdns_csi2rx.30101000.csi-bridge 30102000.ticsi2rx; do media-ctl -d $m --set-v4l2 "\"$e\":0 $t" || exit 1; done
v4l2-ctl -d /dev/v4l-imx708-subdev0 --set-ctrl=vertical_blanking=$VB || exit 1
v4l2-ctl -d /dev/video-imx708-cam0 --set-fmt-video=width=$W,height=$H,pixelformat=RG10 || exit 1
v4l2-ctl -d /dev/v4l-imx708-subdev0 -C vertical_blanking,horizontal_blanking,exposure,pixel_rate 2>/dev/null | tr '\n' ' '; echo
