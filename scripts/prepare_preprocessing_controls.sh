#!/usr/bin/env bash
set -Eeuo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/preprocessing_common.sh"
require_project_python
DATASET="${DATASET:-/home/pi/rknn-benchmark/dataset/test_scenarios}"
OUTPUT="$ROOT/results/02_preprocessing/control_set"
if [[ -f "$OUTPUT/manifest.json" ]]; then echo "Control set already exists: $OUTPUT"; exit 0; fi
[[ ! -e "$OUTPUT" ]] || { echo "Partial control set exists; preserve and inspect it: $OUTPUT" >&2; exit 4; }
"$ROOT/.venv/bin/python" "$ROOT/tools/select_control_images.py" --dataset "$DATASET" --output "$OUTPUT" --per-scenario "${PER_SCENARIO:-1}"
