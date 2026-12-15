#!/usr/bin/env bash
set -Eeuo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/preprocessing_common.sh"
METHOD="${1:?Usage: run_preprocessing_full.sh baseline|gamma|clahe|dcp}"
validate_preprocessing_method "$METHOD"; require_project_python
DATASET="${DATASET:-/home/pi/rknn-benchmark/dataset/test_scenarios}"
OUTPUT="$ROOT/results/02_preprocessing/$METHOD/benchmark"
LOG="$ROOT/logs/preprocessing_benchmark_${METHOD}.log"
if [[ -f "$OUTPUT/manifest.json" ]] && grep -q '"status": "complete"' "$OUTPUT/manifest.json"; then echo "Already complete: $OUTPUT"; exit 0; fi
[[ ! -e "$OUTPUT" ]] || { echo "Partial/failed output preserved; rename it before retry: $OUTPUT" >&2; exit 4; }
mkdir -p "$(dirname "$OUTPUT")" "$ROOT/logs"
"$ROOT/.venv/bin/python" "$ROOT/core/benchmark.py" --config "$(preprocessing_config "$METHOD")" \
  --models-dir "$ROOT/models" --dataset "$DATASET" \
  --runtime "${RKNN_RUNTIME:-/home/pi/railway-monitoring/vendor/librknnrt.so}" --model yolov8s \
  --output "$OUTPUT" --warmup 10 --quality-confidence 0.001 --performance-confidence 0.25 \
  --nms-iou 0.70 --max-detections 300 --core-mask 7 --progress-every 100 2>&1 | tee "$LOG"
