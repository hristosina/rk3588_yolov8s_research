#!/usr/bin/env bash
set -Eeuo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUTPUT="$ROOT/results/03_quantization/comparisons"
[[ ! -e "$OUTPUT" ]] || { echo "Refusing to overwrite $OUTPUT" >&2; exit 3; }
"$ROOT/.venv/bin/python" "$ROOT/tools/compare_quantization_detections.py" \
  --smoke "$ROOT/results/03_quantization/smoke" \
  --controls "$ROOT/results/02_preprocessing/control_set/manifest.json" \
  --output "$OUTPUT"
