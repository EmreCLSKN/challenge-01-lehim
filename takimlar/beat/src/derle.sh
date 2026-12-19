#!/usr/bin/env bash
# dosya: derle.sh — v1: kartta çalışan küçük C kütüphanelerini derler (birkaç saniye): bash src/derle.sh
set -euo pipefail
cd "$(dirname "$0")"
chain="-O3 -mcpu=cortex-a53 -ffast-math -shared -fPIC -I/usr/include/arm-tidl/rt/inc"
pool="-O2 -fno-builtin -fno-tree-loop-distribute-patterns -shared -fPIC"
for folder in . yedek_motor; do
    gcc $chain -o $folder/c7x_zincir.so $folder/c7x_zincir.c -lvx_tidl_rt -ltivision_apps -lpthread -lm
    gcc $pool -o $folder/c7x_havuz.so $folder/c7x_havuz.c -ldl -lpthread
done
gcc -O2 -shared -fPIC -o usb_kamera.so usb_kamera.c -lpthread -ljpeg
echo "derlendi: $(ls *.so yedek_motor/*.so | tr '\n' ' ')"
