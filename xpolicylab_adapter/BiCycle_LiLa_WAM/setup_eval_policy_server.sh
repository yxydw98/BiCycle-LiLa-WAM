#!/usr/bin/env bash
set -euo pipefail

BENCH_NAME="${1:-RoboDojo}"
TASK_NAME="${2:-insert_key}"
CKPT_NAME="${3:-latest}"
ENV_CFG_TYPE="${4:-arx_x5}"
ACTION_TYPE="${5:-joint}"
SEED="${6:-0}"
POLICY_GPU_ID="${7:-0}"
POLICY_ENV="${8:-bicycle_wam}"
PORT="${9:-9999}"
HOST="${10:-0.0.0.0}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
echo "[PolicyServer] Launching BiCycle_LiLa_WAM on ${HOST}:${PORT} (GPU ${POLICY_GPU_ID}) for ${BENCH_NAME}/${TASK_NAME}"

CUDA_VISIBLE_DEVICES="${POLICY_GPU_ID}" python3 "${SCRIPT_DIR}/deploy.py" \
  --deploy-yml "${SCRIPT_DIR}/deploy.yml" \
  --checkpoint "${CKPT_NAME}" \
  --host "${HOST}" \
  --port "${PORT}"
