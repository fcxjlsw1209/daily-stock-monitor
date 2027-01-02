#!/usr/bin/env bash
# Self-bootstrapping daily market-close launcher.
# Safe to run inside a brand-new ephemeral VM/capsule where `.venv/` does not exist yet:
#   - If `.venv/bin/python` exists, runs immediately with zero setup overhead.
#   - Otherwise creates `.venv`, installs base + research dependencies, and runs `work/run_daily_close.py`.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

if [ ! -x ".venv/bin/python" ]; then
  echo "[bootstrap] .venv not found — creating Python virtual environment and installing dependencies..."
  python3 -m venv .venv
  .venv/bin/python -m pip install -q --upgrade pip
  .venv/bin/python -m pip install -q .
  .venv/bin/python -m pip install -q -r requirements-research.txt
  # Ensure live quote/pool dependencies used by daily trackers are present
  .venv/bin/python -m pip install -q yfinance curl_cffi
fi

exec .venv/bin/python work/run_daily_close.py "$@"
