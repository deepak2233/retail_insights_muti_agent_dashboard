#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python3 -c 'import sys; sys.exit(0 if sys.version_info[:2] == (3, 12) else "Use Python 3.12")'
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python -m pip check
.venv/bin/python -m pytest -q
printf '%s\n' 'Start with .venv/bin/python -m streamlit run app.py --server.address 127.0.0.1'
