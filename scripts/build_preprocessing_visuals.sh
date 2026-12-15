#!/usr/bin/env bash
set -Eeuo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/preprocessing_common.sh"
require_project_python
CONTROLS="$ROOT/results/02_preprocessing/control_set"
PREVIEW="$ROOT/results/02_preprocessing/comparisons/preprocessing"
DETECTIONS="$ROOT/results/02_preprocessing/comparisons/detections"
[[ -f "$CONTROLS/manifest.json" ]] || { echo "Missing control set" >&2; exit 3; }
if [[ ! -e "$PREVIEW" ]]; then "$ROOT/.venv/bin/python" "$ROOT/tools/make_preprocessing_comparisons.py" --root "$ROOT" --controls "$CONTROLS" --output "$PREVIEW"; fi
for method in baseline gamma clahe dcp; do [[ -f "$ROOT/results/02_preprocessing/smoke/$method/smoke_results.json" ]] || { echo "Missing smoke result: $method" >&2; exit 4; }; done
if [[ ! -e "$DETECTIONS" ]]; then "$ROOT/.venv/bin/python" "$ROOT/tools/compose_detection_comparisons.py" --smoke-root "$ROOT/results/02_preprocessing/smoke" --controls "$CONTROLS" --output "$DETECTIONS"; fi
