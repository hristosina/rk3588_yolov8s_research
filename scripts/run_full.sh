#!/usr/bin/env bash
set -Eeuo pipefail
RES="${1:?Usage: run_full.sh 512|640|768}"
[[ "$RES" =~ ^(512|640|768)$ ]] || { echo "Unsupported resolution: $RES" >&2; exit 2; }
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATASET="${DATASET:-/home/pi/rknn-benchmark/dataset/test_scenarios}"
RUNTIME="${RKNN_RUNTIME:-/home/pi/railway-monitoring/vendor/librknnrt.so}"
OUTPUT="$ROOT/results/03_resolution/$RES/benchmark"
LOG="$ROOT/logs/benchmark_${RES}.log"
if [[ -f "$OUTPUT/manifest.json" ]] && grep -q '"status": "complete"' "$OUTPUT/manifest.json"; then echo "Already complete: $OUTPUT"; exit 0; fi
[[ ! -e "$OUTPUT" ]] || { echo "Partial/failed output preserved; move it before retry: $OUTPUT" >&2; exit 3; }
mkdir -p "$(dirname "$OUTPUT")" "$ROOT/logs"
"$ROOT/.venv/bin/python" "$ROOT/core/benchmark.py" --config "$ROOT/configs/resolution_${RES}.json" \
  --models-dir "$ROOT/models" --dataset "$DATASET" --runtime "$RUNTIME" --model yolov8s \
  --output "$OUTPUT" --warmup 10 --quality-confidence 0.001 --performance-confidence 0.25 \
  --nms-iou 0.70 --max-detections 300 --core-mask 7 --progress-every 100 2>&1 | tee "$LOG"
