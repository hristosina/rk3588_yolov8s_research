#!/usr/bin/env bash
set -Eeuo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/preprocessing_common.sh"
METHOD="${1:?Usage: run_preprocessing_smoke.sh baseline|gamma|clahe|dcp}"
validate_preprocessing_method "$METHOD"; require_project_python
CONTROLS="$ROOT/results/02_preprocessing/control_set"
OUTPUT="$ROOT/results/02_preprocessing/smoke/$METHOD"
LOG="$ROOT/logs/preprocessing_smoke_${METHOD}.log"
[[ -f "$CONTROLS/manifest.json" ]] || { echo "Run scripts/prepare_preprocessing_controls.sh first" >&2; exit 3; }
if [[ -f "$OUTPUT/smoke_results.json" ]] && grep -q '"errors": \[\]' "$OUTPUT/smoke_results.json"; then echo "Already complete: $OUTPUT"; exit 0; fi
[[ ! -e "$OUTPUT" ]] || { echo "Partial smoke output preserved: $OUTPUT" >&2; exit 4; }
mkdir -p "$(dirname "$OUTPUT")" "$ROOT/logs"
"$ROOT/.venv/bin/python" "$ROOT/core/smoke_test.py" --config "$(preprocessing_config "$METHOD")" \
  --models-dir "$ROOT/models" --images "$CONTROLS/images" --labels "$CONTROLS/labels" \
  --runtime "${RKNN_RUNTIME:-/home/pi/railway-monitoring/vendor/librknnrt.so}" --output "$OUTPUT" \
  --model yolov8s --warmup 10 --limit "${SMOKE_LIMIT:-20}" 2>&1 | tee "$LOG"
