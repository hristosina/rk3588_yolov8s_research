#!/usr/bin/env bash
set -Eeuo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; DATASET="${DATASET:-/home/pi/rknn-benchmark/dataset/test_scenarios}"; OUT="$ROOT/results/04_roi/comparisons"
[[ ! -e "$OUT" ]] || { echo "Output exists: $OUT" >&2; exit 3; }
"$ROOT/.venv/bin/python" "$ROOT/tools/visualize_roi.py" --baseline "$ROOT/results/04_roi/baseline/predictions.jsonl" --hard "$ROOT/results/04_roi/hard/predictions.jsonl" --soft "$ROOT/results/04_roi/soft/predictions.jsonl" --hard-decisions "$ROOT/results/04_roi/hard/decisions.jsonl" --dataset "$DATASET" --output "$OUT" --limit 10 --confidence 0.25
