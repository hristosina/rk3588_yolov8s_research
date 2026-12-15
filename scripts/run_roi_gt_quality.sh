#!/usr/bin/env bash
set -Eeuo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATASET="${DATASET:-/home/pi/rknn-benchmark/dataset/test_scenarios}"
INPUT="${ROI_PREDICTIONS:-$ROOT/results/03_quantization/int8/benchmark/predictions.jsonl}"
CONFIG="$ROOT/configs/roi_train_gt.json"

[[ -f "$INPUT" ]] || { echo "Missing saved INT8 predictions: $INPUT" >&2; exit 3; }
[[ -d "$DATASET" ]] || { echo "Missing dataset: $DATASET" >&2; exit 3; }
for REQUIRED in baseline hard soft; do
  [[ -f "$ROOT/results/04_roi/$REQUIRED/metrics/metrics.json" ]] || {
    echo "Missing completed dynamic result: results/04_roi/$REQUIRED" >&2; exit 3;
  }
done

mkdir -p "$ROOT/results/04_roi_gt" "$ROOT/logs"
for SPEC in "gt_hard:hard" "gt_soft:soft"; do
  NAME="${SPEC%%:*}"; MODE="${SPEC##*:}"; OUT="$ROOT/results/04_roi_gt/$NAME"
  if [[ -f "$OUT/metrics/metrics.json" && -f "$OUT/fixed_threshold.json" ]]; then
    echo "Already complete: $NAME"; continue
  fi
  [[ ! -e "$OUT" ]] || { echo "Partial output preserved: $OUT" >&2; exit 4; }
  "$ROOT/.venv/bin/python" "$ROOT/tools/apply_roi.py" \
    --input "$INPUT" --config "$CONFIG" --dataset "$DATASET" \
    --mode "$MODE" --output "$OUT" 2>&1 | tee "$ROOT/logs/roi_gt_apply_${MODE}.log"
  "$ROOT/.venv/bin/python" "$ROOT/core/evaluate_predictions.py" \
    --predictions "$OUT/predictions.jsonl" --dataset "$DATASET" \
    --output "$OUT/metrics" --max-detections 300 2>&1 | tee "$ROOT/logs/roi_gt_evaluate_${MODE}.log"
  "$ROOT/.venv/bin/python" "$ROOT/tools/analyze_roi_fixed_threshold.py" \
    --baseline "$INPUT" --decisions "$OUT/decisions.jsonl" --dataset "$DATASET" \
    --mode "$MODE" --confidence 0.25 --iou 0.50 \
    --output "$OUT/fixed_threshold.json" 2>&1 | tee "$ROOT/logs/roi_gt_fixed_${MODE}.log"
done
"$ROOT/.venv/bin/python" "$ROOT/tools/summarize_roi_gt.py" --root "$ROOT" --force
echo "ROI GT DIAGNOSTIC COMPLETE"
