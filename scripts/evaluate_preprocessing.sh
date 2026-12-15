#!/usr/bin/env bash
set -Eeuo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/preprocessing_common.sh"
METHOD="${1:?Usage: evaluate_preprocessing.sh baseline|gamma|clahe|dcp}"
validate_preprocessing_method "$METHOD"; require_project_python
DATASET="${DATASET:-/home/pi/rknn-benchmark/dataset/test_scenarios}"
INPUT="$ROOT/results/02_preprocessing/$METHOD/benchmark/predictions.jsonl"
OUTPUT="$ROOT/results/02_preprocessing/$METHOD/metrics"
LOG="$ROOT/logs/preprocessing_evaluate_${METHOD}.log"
[[ -f "$INPUT" ]] || { echo "Missing predictions: $INPUT" >&2; exit 3; }
if [[ -f "$OUTPUT/metrics.json" ]]; then echo "Already complete: $OUTPUT"; exit 0; fi
[[ ! -e "$OUTPUT" ]] || { echo "Partial metrics preserved: $OUTPUT" >&2; exit 4; }
"$ROOT/.venv/bin/python" "$ROOT/core/evaluate_predictions.py" --predictions "$INPUT" \
  --dataset "$DATASET" --output "$OUTPUT" --max-detections 300 2>&1 | tee "$LOG"
