#!/usr/bin/env bash
set -Eeuo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATASET="${DATASET:-/home/pi/rknn-benchmark/dataset/test_scenarios}"
OUT="$ROOT/results/04_roi_gt/comparisons"
[[ ! -e "$OUT" ]] || { echo "Refusing to overwrite $OUT" >&2; exit 4; }
"$ROOT/.venv/bin/python" "$ROOT/tools/visualize_roi_gt.py" --root "$ROOT" --dataset "$DATASET" --output "$OUT" --limit 15
