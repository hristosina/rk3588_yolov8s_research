#!/usr/bin/env bash
set -Eeuo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
METHODS="baseline gamma clahe dcp"
validate_preprocessing_method() {
    local method="${1:-}"
    case " $METHODS " in *" $method "*) ;; *) echo "Method must be one of: $METHODS" >&2; return 2;; esac
}
preprocessing_config() { printf '%s/configs/preprocessing_%s.json' "$ROOT" "$1"; }
require_project_python() {
    [[ -x "$ROOT/.venv/bin/python" ]] || { echo "Missing $ROOT/.venv; run bash scripts/setup_board.sh" >&2; return 3; }
}
