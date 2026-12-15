#!/usr/bin/env bash
set -Eeuo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUNTIME="${RKNN_RUNTIME:-/home/pi/railway-monitoring/vendor/librknnrt.so}"
CONTROLS="${CONTROL_SET:-$ROOT/results/02_preprocessing/control_set}"
OUTPUT="$ROOT/results/03_quantization/smoke"
LOG="$ROOT/logs/quantization_smoke.log"
[[ -d "$CONTROLS/images" && -d "$CONTROLS/labels" ]] || { echo "Missing control set: $CONTROLS" >&2; exit 2; }
if [[ -f "$OUTPUT/smoke_results.json" ]] && grep -q '"errors": \[\]' "$OUTPUT/smoke_results.json"; then
    echo "Already complete: $OUTPUT"; exit 0
fi
[[ ! -e "$OUTPUT" ]] || { echo "Partial smoke output preserved: $OUTPUT" >&2; exit 3; }
mkdir -p "$(dirname "$OUTPUT")" "$ROOT/logs"
"$ROOT/.venv/bin/python" "$ROOT/core/smoke_test.py" \
  --config "$ROOT/configs/quantization_models.json" --models-dir "$ROOT/models" \
  --images "$CONTROLS/images" --labels "$CONTROLS/labels" --runtime "$RUNTIME" \
  --output "$OUTPUT" --warmup 10 --limit 5 --confidence 0.001 \
  --visual-confidence 0.25 --nms-iou 0.70 --max-detections 300 --core-mask 7 2>&1 | tee "$LOG"
"$ROOT/.venv/bin/python" "$ROOT/tools/analyze_quantization_smoke.py" \
  --input "$OUTPUT/smoke_results.json" --output "$OUTPUT/tensor_comparison.json"
