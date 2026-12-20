#!/usr/bin/env bash
# Offline evaluation entry point: runs the model on test-set/ and writes results.json and predictions.csv.
#   TEAM_DIR     working directory of the project (defaults to this script's directory)
#   TEST_SET     path of the test-set/ folder
#   OUTPUT_DIR   folder where results are written
#
# Each test-set/samples/*.pcap is a ~10 s header-only network capture. Every sample goes through the same path
# as the live system (1 s windows -> 23 features per source IP -> sequence of the last 10 windows -> 1D CNN) and
# gets a sample-level class decision. The model runs on the C7x/MMA accelerator via TIDL; the same test is run
# once more on the CPU for comparison (extra_metrics: cpu_*).
# Outputs: $OUTPUT_DIR/results.json and $OUTPUT_DIR/predictions.csv
set -euo pipefail
cd "${TEAM_DIR:-$(dirname "$(readlink -f "$0")")}"
python3 src/evaluate.py \
    --test-set "${TEST_SET:-test-set}" \
    --result "${OUTPUT_DIR:-results}/results.json" \
    --model model
