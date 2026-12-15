#!/usr/bin/env bash
set -Eeuo pipefail
RES="${1:?Usage: run_smoke.sh 512|640|768}"
[[ "$RES" =~ ^(512|640|768)$ ]] || { echo "Unsupported resolution: $RES" >&2; exit 2; }
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATASET="${DATASET:-/home/pi/rknn-benchmark/dataset/test_scenarios}"
RUNTIME="${RKNN_RUNTIME:-/home/pi/railway-monitoring/vendor/librknnrt.so}"
IMAGES="${SMOKE_IMAGES:-$DATASET/afternoon/images}"
OUTPUT="$ROOT/results/03_resolution/$RES/smoke"
LOG="$ROOT/logs/smoke_${RES}.log"
if [[ -f "$OUTPUT/smoke_results.json" ]] && grep -q '"errors": \[\]' "$OUTPUT/smoke_results.json"; then echo "Already complete: $OUTPUT"; exit 0; fi
[[ ! -e "$OUTPUT" ]] || { echo "Partial output exists; preserve and inspect it: $OUTPUT" >&2; exit 3; }
mkdir -p "$(dirname "$OUTPUT")" "$ROOT/logs"
"$ROOT/.venv/bin/python" "$ROOT/core/smoke_test.py" --config "$ROOT/configs/resolution_${RES}.json" \
  --models-dir "$ROOT/models" --images "$IMAGES" --runtime "$RUNTIME" --output "$OUTPUT" \
  --model yolov8s --warmup 10 --limit "${SMOKE_LIMIT:-10}" 2>&1 | tee "$LOG"
