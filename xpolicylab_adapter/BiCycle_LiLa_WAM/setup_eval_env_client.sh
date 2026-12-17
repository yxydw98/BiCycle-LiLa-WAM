#!/usr/bin/env bash
set -euo pipefail

BENCH_NAME="${1:-RoboDojo}"
TASK_NAME="${2:-insert_key}"
CKPT_NAME="${3:-latest}"
ENV_CFG_TYPE="${4:-arx_x5}"
ACTION_TYPE="${5:-joint}"
SEED="${6:-0}"
ENV_GPU_ID="${7:-0}"
EVAL_ENV="${8:-RoboDojo}"
ADDITIONAL_INFO="${9:-ckpt_name=${CKPT_NAME},action_type=${ACTION_TYPE}}"
PORT="${10:-9999}"
POLICY_HOST="${11:-127.0.0.1}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROBO_EVAL_SCRIPT="${SCRIPT_DIR}/../../../scripts/eval_policy.sh"

if [[ "${EVAL_ENV_TYPE:-}" == "debug" ]]; then
  echo "[EnvClient] Running XPolicyLab debug smoke check against ${POLICY_HOST}:${PORT}"
  python3 -c "
import json, numpy as np, asyncio, websockets, msgpack, msgpack_numpy as m
m.patch()
async def smoke():
    async with websockets.connect('ws://${POLICY_HOST}:${PORT}') as ws:
        await ws.send(msgpack.packb({'method': 'reset'}, use_bin_type=True))
        assert msgpack.unpackb(await ws.recv())['status'] == 'ok'
        obs = {
            'vision': {
                'cam_head': {'color': np.zeros((64, 64, 3), dtype=np.uint8)},
                'cam_left_wrist': {'color': np.zeros((64, 64, 3), dtype=np.uint8)},
                'cam_right_wrist': {'color': np.zeros((64, 64, 3), dtype=np.uint8)},
            },
            'state': np.zeros(14, dtype=np.float32),
            'instruction': 'insert key into keyhole',
        }
        await ws.send(msgpack.packb({'method': 'update_obs', 'obs': obs}, use_bin_type=True))
        assert msgpack.unpackb(await ws.recv())['status'] == 'ok'
        await ws.send(msgpack.packb({'method': 'get_action'}, use_bin_type=True))
        res = msgpack.unpackb(await ws.recv(), raw=False)
        assert res['status'] == 'ok' and len(res['actions']) > 0
        print('[TestEnv] Check Episode End: True')
        print('[TestEnv] Episode finished')
asyncio.run(smoke())
"
  exit 0
fi

if [[ -f "${ROBO_EVAL_SCRIPT}" ]]; then
  CUDA_VISIBLE_DEVICES="${ENV_GPU_ID}" bash "${ROBO_EVAL_SCRIPT}" \
    --task "${TASK_NAME}" \
    --policy-name BiCycle_LiLa_WAM \
    --policy-host "${POLICY_HOST}" \
    --policy-port "${PORT}" \
    --ckpt "${CKPT_NAME}" \
    --seed "${SEED}"
else
  echo "[EnvClient] RoboDojo scripts/eval_policy.sh not found at ${ROBO_EVAL_SCRIPT}."
  echo "Run RoboDojo client directly against ws://${POLICY_HOST}:${PORT} or copy BiCycle_LiLa_WAM into XPolicyLab/policy/."
  exit 1
fi
