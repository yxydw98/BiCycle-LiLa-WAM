#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   bash eval.sh <bench_name> <task_name> <ckpt_name> <env_cfg_type> <action_type> <seed> <policy_gpu_id> <env_gpu_id> <policy_env> <eval_env>
BENCH_NAME="${1:-RoboDojo}"
TASK_NAME="${2:-insert_key}"
CKPT_NAME="${3:-latest}"
ENV_CFG_TYPE="${4:-arx_x5}"
ACTION_TYPE="${5:-joint}"
SEED="${6:-0}"
POLICY_GPU_ID="${7:-0}"
ENV_GPU_ID="${8:-0}"
POLICY_ENV="${9:-bicycle_wam}"
EVAL_ENV="${10:-RoboDojo}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PORT="${POLICY_PORT:-9999}"
HOST="${POLICY_HOST:-127.0.0.1}"

bash "${SCRIPT_DIR}/setup_eval_policy_server.sh" \
  "${BENCH_NAME}" "${TASK_NAME}" "${CKPT_NAME}" "${ENV_CFG_TYPE}" "${ACTION_TYPE}" \
  "${SEED}" "${POLICY_GPU_ID}" "${POLICY_ENV}" "${PORT}" "${HOST}" &
SERVER_PID=$!
trap 'kill ${SERVER_PID} 2>/dev/null || true' EXIT

sleep 2
bash "${SCRIPT_DIR}/setup_eval_env_client.sh" \
  "${BENCH_NAME}" "${TASK_NAME}" "${CKPT_NAME}" "${ENV_CFG_TYPE}" "${ACTION_TYPE}" \
  "${SEED}" "${ENV_GPU_ID}" "${EVAL_ENV}" "ckpt_name=${CKPT_NAME},action_type=${ACTION_TYPE}" "${PORT}" "${HOST}"
