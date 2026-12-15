#!/usr/bin/env bash
set -Eeuo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATASET="${DATASET:-/home/pi/rknn-benchmark/dataset/test_scenarios}"
INPUT="${ROI_PREDICTIONS:-$ROOT/results/03_quantization/int8/benchmark/predictions.jsonl}"
CONFIG="${ROI_CONFIG:-$ROOT/configs/roi_train_dynamic.json}"
[[ -f "$INPUT" ]] || { echo "Missing saved INT8 predictions: $INPUT" >&2; exit 3; }
for MODE in baseline hard soft; do
  OUT="$ROOT/results/04_roi/$MODE"
  if [[ -f "$OUT/metrics/metrics.json" && ( "$MODE" == baseline || -f "$OUT/fixed_threshold.json" ) ]]; then echo "Already complete: $MODE"; continue; fi
  [[ ! -e "$OUT" ]] || { echo "Partial output preserved: $OUT" >&2; exit 4; }
  mkdir -p "$ROOT/results/04_roi" "$ROOT/logs"
  "$ROOT/.venv/bin/python" "$ROOT/tools/apply_roi.py" --input "$INPUT" --config "$CONFIG" --mode "$MODE" --output "$OUT" 2>&1 | tee "$ROOT/logs/roi_apply_${MODE}.log"
  "$ROOT/.venv/bin/python" "$ROOT/core/evaluate_predictions.py" --predictions "$OUT/predictions.jsonl" --dataset "$DATASET" --output "$OUT/metrics" --max-detections 300 2>&1 | tee "$ROOT/logs/roi_evaluate_${MODE}.log"
  if [[ "$MODE" != baseline ]]; then
    "$ROOT/.venv/bin/python" "$ROOT/tools/analyze_roi_fixed_threshold.py" --baseline "$INPUT" --decisions "$OUT/decisions.jsonl" --dataset "$DATASET" --mode "$MODE" --confidence 0.25 --iou 0.50 --output "$OUT/fixed_threshold.json" 2>&1 | tee "$ROOT/logs/roi_fixed_${MODE}.log"
  fi
done
"$ROOT/.venv/bin/python" "$ROOT/tools/summarize_roi.py" --root "$ROOT" --force
echo "ROI QUALITY COMPLETE"
