# BiCycle_LiLa_WAM — XPolicyLab Adapter

Drop-in policy adapter for evaluating **BiCycle-LiLa-WAM** on **RoboDojo-Sim** (Isaac Sim) and **RoboDojo-RealEval** via XPolicyLab's standard WebSocket (`protocol: ws`) contract.

## Quick Setup inside RoboDojo / XPolicyLab
1. Copy or symlink this folder into `RoboDojo/XPolicyLab/policy/BiCycle_LiLa_WAM`:
   ```bash
   ln -s /path/to/BiCycle-LiLa-WAM/xpolicylab_adapter/BiCycle_LiLa_WAM /path/to/RoboDojo/XPolicyLab/policy/BiCycle_LiLa_WAM
   ```
2. Install dependencies inside your policy Python environment:
   ```bash
   bash install.sh
   ```
3. Place your trained Colab checkpoint bundle (`config.yaml`, `model.pt`, `stats.json`) at `checkpoints/latest/` (or pass its path to `--checkpoint`).

## Running on Your RTX 4090 Windows RoboDojo Environment

### Option A — WSL2 / Docker (Recommended for RoboDojo Isaac Sim on Windows RTX 4090)
1. Start the **policy server** in your policy conda/venv (exposing port `9999`):
   ```bash
   python deploy.py --deploy-yml deploy.yml --checkpoint /path/to/checkpoint_bundle --host 0.0.0.0 --port 9999
   ```
2. Start the **RoboDojo Isaac Sim evaluator** pointing at `127.0.0.1:9999`:
   ```bash
   bash scripts/robodojo.sh client \
     --task insert_key \
     --policy-name BiCycle_LiLa_WAM \
     --policy-host 127.0.0.1 --policy-port 9999 \
     --ckpt latest --eval-num 50
   ```

### Option B — Split Windows/WSL2 Host
If Isaac Sim runs in Windows/Docker and the policy server runs in WSL2 (or vice versa), bind the policy server to `0.0.0.0` and pass the host's IP to `--policy-host`.

## Debug Smoke Evaluation (No Isaac Sim Required)
```bash
bash setup_eval_policy_server.sh RoboDojo insert_key "" arx_x5 joint 0 0 bicycle_wam 9999 127.0.0.1 &
EVAL_ENV_TYPE=debug bash setup_eval_env_client.sh RoboDojo insert_key "" arx_x5 joint 0 0 RoboDojo "" 9999 127.0.0.1
```
