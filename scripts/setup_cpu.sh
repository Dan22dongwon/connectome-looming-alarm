#!/usr/bin/env bash
# [확실] CPU only. Use --analysis to install pinned numerical/plotting packages.
set -euo pipefail
cd "$(dirname "$0")/.."
python3 -m venv .venv
if [ "$#" -gt 0 ] && [ "$1" = "--analysis" ]; then
  .venv/bin/python -m pip install -r requirements-analysis.txt
fi
.venv/bin/python -I -B scripts/doctor.py
.venv/bin/python -I -B scripts/verify.py
