#!/usr/bin/env bash
set -Eeuo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
if [[ ! -x .venv/bin/python ]]; then
    if ! python3 -m venv .venv; then
        echo "python3-venv/ensurepip is unavailable; creating an environment without pip"
        python3 -m venv --without-pip .venv
    fi
fi
if ! .venv/bin/python -m pip --version >/dev/null 2>&1; then
    BOOTSTRAP_PYTHON="${BOOTSTRAP_PYTHON:-/home/pi/railway-monitoring/.venv/bin/python}"
    if [[ ! -x "$BOOTSTRAP_PYTHON" ]]; then
        echo "ERROR: pip bootstrap is unavailable. Install python3.10-venv or set BOOTSTRAP_PYTHON." >&2
        exit 1
    fi
    "$BOOTSTRAP_PYTHON" -m pip --python "$ROOT/.venv" install \
        pip==24.3.1 setuptools==80.9.0 wheel==0.45.1
fi
.venv/bin/python -m pip install -r requirements.txt
echo "Environment ready: $ROOT/.venv"
