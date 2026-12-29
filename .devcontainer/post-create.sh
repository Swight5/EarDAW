#!/usr/bin/env bash
# Runs once in a new codespace or container: installs everything, makes the demo song, and checks that it all works.
set -euo pipefail

uv sync --locked --python 3.12
npm ci --prefix ui --ignore-scripts --no-audit --no-fund

uv run --no-sync stemsight demo --quiet
uv run --no-sync stemsight doctor
uv run --no-sync pytest tests/unit/test_schema.py tests/unit/test_residual.py tests/unit/test_accounting.py

echo
echo "Ready. Open the port 'StemSight Studio' to see the demo song, or pick an issue labelled 'good first issue'."
