#!/usr/bin/env bash
set -Eeuo pipefail
RES="${1:?Usage: evaluate.sh 512|640|768}"
[[ "$RES" =~ ^(512|640|768)$ ]] || { echo "Unsupported resolution: $RES" >&2; exit 2; }
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATASET="${DATASET:-/home/pi/rknn-benchmark/dataset/test_scenarios}"
INPUT="$ROOT/results/03_resolution/$RES/benchmark/predictions.jsonl"
OUTPUT="$ROOT/results/03_resolution/$RES/metrics"
LOG="$ROOT/logs/evaluate_${RES}.log"
[[ -f "$INPUT" ]] || { echo "Missing predictions: $INPUT" >&2; exit 3; }
if [[ -f "$OUTPUT/metrics.json" ]]; then echo "Already complete: $OUTPUT"; exit 0; fi
[[ ! -e "$OUTPUT" ]] || { echo "Partial metrics preserved; move them before retry: $OUTPUT" >&2; exit 4; }
"$ROOT/.venv/bin/python" "$ROOT/core/evaluate_predictions.py" --predictions "$INPUT" \
  --dataset "$DATASET" --output "$OUTPUT" --max-detections 300 2>&1 | tee "$LOG"
