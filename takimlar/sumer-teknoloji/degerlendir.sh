#!/usr/bin/env bash
# Değerlendirme betiği (olcum/calistir.py tarafından çalıştırılır).
# Projenin kendi evaluate.sh betiğini çalıştırır ve results.json çıktısını şartnamedeki sonuc.json biçimine çevirir.
#   TAKIM_DIZINI  takım klasörü   TEST_SETI  test-seti/ yolu   CIKTI_DIZINI  sonuçların yazılacağı klasör
set -euo pipefail
cd "${TAKIM_DIZINI:-$(dirname "$(readlink -f "$0")")}"
TEST_SETI="${TEST_SETI:-test-seti}"
CIKTI_DIZINI="${CIKTI_DIZINI:-sonuclar}"
mkdir -p "$CIKTI_DIZINI"
TEAM_DIR="$PWD" TEST_SET="$TEST_SETI" OUTPUT_DIR="$CIKTI_DIZINI" bash evaluate.sh
python3 - "$CIKTI_DIZINI/results.json" "$CIKTI_DIZINI/sonuc.json" <<'PY'
import json, sys
r = json.load(open(sys.argv[1], encoding="utf-8"))
s = {"metrik_adi": "makro-F1", "metrik_degeri": r["metric_value"]}
for a, b in (("fps", "fps"), ("latency_mean_ms", "gecikme_ort_ms"), ("latency_p95_ms", "gecikme_p95_ms"),
             ("sample_count", "ornek_sayisi"), ("extra_metrics", "ek_metrikler")):
    if r.get(a) is not None:
        s[b] = r[a]
json.dump(s, open(sys.argv[2], "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print(json.dumps(s, ensure_ascii=False, indent=2))
PY
