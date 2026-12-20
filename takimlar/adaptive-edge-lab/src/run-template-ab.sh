#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
[[ $# == 1 ]] || { echo 'Usage: bash run-template-ab.sh E30_MODEL.zip' >&2; exit 2; }
model="$(realpath -- "$1")"
bash build.sh "$PWD"
g++ -std=c++17 -O3 -fPIC -shared -ffp-contract=off template.cpp -o gemstone_template.so
tag="$HOME/Gemstone_E30_Agac_AB_$(date +%s)_$$"
args=(--headless --frames 330 --opencv-threads 4 --e30-dedup --tree-demo --native-geom "$PWD/geom_fast.so" --qw-map --qw-fusion)
GEMSTONE_OUTPUT_DIR="${tag}_OFF" bash run-vd02.sh "$model" "${args[@]}"
GEMSTONE_OUTPUT_DIR="${tag}_ON" bash run-vd02.sh "$model" "${args[@]}" --template-relink
python3 report-ab.py "${tag}_OFF" "${tag}_ON"
