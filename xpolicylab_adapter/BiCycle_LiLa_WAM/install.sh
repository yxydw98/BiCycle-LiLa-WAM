#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

echo "[BiCycle_LiLa_WAM] Installing adapter dependencies from ${REPO_ROOT}"
python3 -m pip install --upgrade pip
python3 -m pip install -r "${REPO_ROOT}/requirements.txt"
python3 -m pip install -e "${REPO_ROOT}"
echo "[BiCycle_LiLa_WAM] Install complete."
