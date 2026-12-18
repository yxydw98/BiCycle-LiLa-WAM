# BiCycle-LiLa-WAM — Local RTX 4090 Migration & Stage 2 Handover Guide

This document hands over full project context, verified Stage 1 checkpoints on Google Drive, tuned RTX 4090 training configs, and a step-by-step execution runbook so a new local Antigravity tab on your Windows / WSL2 + RTX 4090 PC can resume seamlessly from where Colab left off.

---

## 1. Project Overview & Current Status

- **Model (`BiCycle-LiLa-WAM`)**: Hybrid VLM + lightweight bidirectional World-Action Model for **RoboDojo-Sim**:
  - **Vision**: Frozen [`facebook/dinov3-vitl16-pretrain-lvd1689m`](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m) (layers `[17, 21]`, gated — approved on HF user `yxydw`) + trainable `MultiViewQueryAdapter` (4 layers, 64 latent tokens across `cam_head`, `cam_left_wrist`, `cam_right_wrist`).
  - **Embodied VLM Memory**: [`DeepCybo/PhysBrain1.5-2B`](https://huggingface.co/DeepCybo/PhysBrain1.5-2B) with plaintext timestamped `cam_head` keyframes (`max_history_frames=12` @ 1 FPS, `history_lengths` padding guard), `GoalDeltaHead` (`z_goal = z_t + Δz`), and `progress_head`.
  - **4-Mode `BiCycleDiT`**: Shared 12-layer DiT (`hidden_dim=768`) with vectorized Chunkwise Parallel WY `GatedDeltaNetAttention` (`layers [2, 5, 8, 11]`) supporting `MODE_FWD_JOINT=0`, `MODE_FDM=1`, `MODE_IDM_BRIDGE=2`, and `MODE_BWD_ROLLOUT=3`.
  - **Cycle WAM & Adaptive Bi-RRT Inference (`AdaptiveBiRRTPlanner`)**: Differentiable Cycle Consistency (`IDM -> a_hat -> FDM`) + bidirectional RRT expansion from `z_goal` (`M=4` backward branches × depth `D=2`) connected via `MODE_IDM_BRIDGE` and re-ranked with `MODE_FDM`.
- **GitHub Repository**: `https://github.com/yxydw98/BiCycle-LiLa-WAM` (`main` branch).
- **Stage 1 Status (Completed on Colab A100 40 GB)**:
  - Saved & verified synced checkpoint at **Step 1,250** (`checkpoints/stage1/latest/`), training continued smoothly to Step 1,375 (`loss_total=0.0797`, `fwd=0.0476`, `idm=0.0500`, `ff=0.1001`).
  - **Held-out validation trajectory** (`subset8`):
    - Step 250: `val_action_l1=0.1945`, `val_idm_l1=0.2255`, `val_fdm_cos=0.9879`
    - Step 500: `val_action_l1=0.1356`, `val_idm_l1=0.1765`, `val_fdm_cos=0.9932`
    - Step 750: `val_action_l1=0.1107`, `val_idm_l1=0.1198`, `val_fdm_cos=0.9973`
    - Step 1,000: `val_action_l1=0.0928`, `val_idm_l1=0.0945`, `val_fdm_cos=0.9983`
    - **Step 1,250**: **`val_action_l1=0.0902`**, **`val_idm_l1=0.0977`**, `loss_ff=0.1097`, `val_fdm_cos=0.9987`
- **Stage 2 Diagnostic Finding & Fix (Why We Switched Locally)**:
  - On the initial Stage 2 Colab test (`lr_expert=1e-4`, `lr_vlm_lora=2e-5`, `warmup_steps=150`), `loss_meet` dropped **-85%** (`0.0312 → 0.0048`) and hit its minimum right at **Step 75** (`lr_expert=5e-5`, `lr_vlm_lora=1e-5`: `total=0.1013`, `fwd=0.0429`, `idm=0.0454`, `bwd=0.0823`), then drifted upward as warmup pushed LR to `1e-4` and shifted stop-grad `adapter` targets too rapidly.
  - **Fixed in `main`**:
    - `configs/stage2_cycle_birrt.yaml` & new **`configs/stage2_rtx4090_24gb.yaml`**: lowered peak LRs (`lr_expert: 4.0e-5`, `lr_vlm_lora: 8.0e-6`, `warmup_steps: 100`, `total_steps: 2000`) and added `adapter_lr_scale: 0.25` (keeps `adapter` + vision projection at `1.0e-5` in Stage 2/3 to keep target latents steady).
    - `configs/stage2_rtx4090_24gb.yaml` sets `micro_batch_size: 8`, `grad_accum_steps: 8` (identical effective batch size `64`, ~12–15 GB peak VRAM on RTX 4090 24 GB) and `num_workers: 4`.
  - Colab runtime has been deleted — zero cloud compute is burning.

---

## 2. Cloud Assets & Checkpoint Locations

| Asset | Location / Identifier | Notes |
| :--- | :--- | :--- |
| **Google Drive Account** | `yxydw123456@gmail.com` | `MyDrive/BiCycle-LiLa-WAM/checkpoints/stage1/latest/` |
| **Stage 1 Drive Folder ID** | `1tW0L8OT7-kQV4LajTYvzp5FbvmulcbYp` | Contains Step 1,250 checkpoint (`2026-12-18T00:16Z`) |
| **`model.pt` (963.8 MB)** | Drive File ID `1BhY5Qu1EmIG6eyZqkwF5kZT8UyOlbO50` | **Required** for Stage 2 `--init-from` |
| **`config.yaml` (2.1 KB)** | Drive File ID `1QYHvlnVDzPDeKKedvXPfOrfOVkZBgeuF` | **Required** for Stage 2 `--init-from` |
| **`stats.json` (2.9 KB)** | Drive File ID `1mQt_8xKm436jPJI7PcqxzjiMywgpyPlv` | **Required** for Stage 2 `--init-from` |
| `trainer_state.pt` (1.93 GB) | Drive File ID `1pXJaRLgK2Dyy2Qv_6gPDg7IEw98sp2Xp` | *Not needed* for Stage 2 `--init-from` (only for Stage 1 `--resume`) |
| **Hugging Face Account** | `yxydw` (needs `HF_TOKEN`) | Already approved for `facebook/dinov3-vitl16-pretrain-lvd1689m` |
| **Dataset (`subset8`, ~15 GB)** | HF `RoboDojo-Benchmark/RoboDojo` | 1,000 episodes across 8 tasks (`insert_key` 200, `plug_in_charger` 100, `cover_blocks` 100, `swap_blocks` 200, `stack_bowls` 100, `hang_mugs` 100, `fill_pen_holder` 100, `put_bottles_into_dustbin` 100) |

---

## 3. Local Migration & Execution Runbook (for Local Antigravity Tab)

### Phase 1: Inspect Local Machine (Windows + WSL2 + Existing RoboDojo Install)
1. Check Windows hardware, WSL distributions, Python/Conda installs, disk space (need **>= 30 GB free** for `subset8` + HF model cache + checkpoints), and any pre-existing `RoboDojo` / `XPolicyLab` directories:
   - Windows PowerShell: `nvidia-smi`, `wsl -l -v`, `where.exe python conda mamba uv git`, check `C:\`, `D:\`, `$HOME`, `$HOME\Documents`, `$HOME\Desktop`.
   - WSL Ubuntu: `nvidia-smi`, `which python3 conda mamba uv git`, `conda env list`, `df -h`, `find ~ /opt /workspace /data -maxdepth 4 \( -iname "*robodojo*" -o -iname "*xpolicylab*" -o -iname "*bicycle*" -o -iname "*lerobot*" \)`.
2. **Environment Choice**:
   - **Recommended for Stage 2 Training**: **WSL2 Ubuntu** (with native Linux ext4 filesystem `/home/<user>/...`, NOT `/mnt/c/...` which is slow for video decoding), CUDA PyTorch, PyAV, and `num_workers: 4`–`6`.
   - **Simulation Server/Client**: Keep your existing Windows RoboDojo / Isaac Sim install untouched and bridge via WebSocket (`ws://127.0.0.1:9999` with WSL2 localhost forwarding, or WSL/Windows IP). *(If no WSL2 exists and native Windows has Conda + CUDA PyTorch, `stage2_rtx4090_24gb.yaml` works on native Windows too — keep `num_workers: 2`–`4` if needed.)*

### Phase 2: Setup Repo, Stage 1 Checkpoint & `subset8` Data
1. Clone & install on fast NVMe / WSL2 ext4 disk:
   ```bash
   git clone https://github.com/yxydw98/BiCycle-LiLa-WAM.git
   cd BiCycle-LiLa-WAM
   python -m venv .venv && source .venv/bin/activate   # or conda create -n bicycle_wam python=3.12 -y
   pip install -U pip
   pip install -r requirements.txt
   pip install -e .
   pytest -v   # Should pass all 18 tests cleanly
   ```
2. Authenticate Hugging Face (for gated DINOv3 + PhysBrain1.5-2B + dataset):
   ```bash
   huggingface-cli login   # or export HF_TOKEN=hf_...
   ```
3. Stage your **Stage 1 Step 1,250 checkpoint** (`model.pt`, `config.yaml`, `stats.json`) downloaded from Google Drive (`MyDrive/BiCycle-LiLa-WAM/checkpoints/stage1/latest/`) into e.g. `./checkpoints/stage1_step1250/`.
4. Download `subset8` (~15 GB, 1,000 LeRobot v2.1 episodes):
   ```bash
   python scripts/download_robodojo_subset.py --subset subset8 --out-dir ./data/RoboDojo
   ```

### Phase 3: Launch Stage 2 Training on RTX 4090 (24 GB)
Start Stage 2 initialized from the Stage 1 Step 1,250 weights (`--init-from`):
```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python -u -m bicycle_wam.training.train \
  --config configs/stage2_rtx4090_24gb.yaml \
  --data-root ./data/RoboDojo \
  --init-from ./checkpoints/stage1_step1250 \
  --output-dir ./outputs/stage2 2>&1 | tee -a ./outputs/train_stage2.log
```
- If you pause/resume Stage 2 later, replace `--init-from ./checkpoints/stage1_step1250` with `--resume ./outputs/stage2/latest`.
- `stage2_rtx4090_24gb.yaml` uses `micro_batch_size=8, grad_accum_steps=8` (effective batch 64), `bf16=true`, `grad_checkpointing=true` (~12–15 GB peak VRAM on RTX 4090).

### Phase 4: Monitor Convergence (`./outputs/stage2/metrics.jsonl`)
- **What healthy Stage 2 looks like**:
  - `loss_total` settles below **`0.095`** after Step 100 warmup (no upward drift past Step 100!).
  - `loss_meet` stays **`< 0.005`**, `loss_cycle` stays **`< 0.004`**.
  - **Stratified 8-task validation** (computed every 250 steps across all 8 tasks): watch `val_action_l1` and `val_idm_l1` drop from Stage 1's `0.090–0.098` down into **`0.04–0.07`** (~3°–5° avg ARX X5 joint error), with `val_birrt_meet_cos > 0.99`.
  - Stop early if `val_action_l1` plateaus across two consecutive 250-step evals (~1,000–2,000 steps is typical).

### Phase 5: Offline A/B Eval & Lean RTX 4090 Export
1. Compare **Fast Policy (`fast`)** vs. **Adaptive Bi-RRT Bridge (`birrt`)** with per-task `insert_key` / `plug_in_charger` breakdown:
   ```bash
   python scripts/eval_offline.py \
     --checkpoint ./outputs/stage2/latest \
     --data-root ./data/RoboDojo \
     --max-samples 64 \
     --out-json ./outputs/stage2/offline_eval_report.json
   ```
2. Export a lean inference bundle (strips training-only Q-Former decoders):
   ```bash
   python -c "
   from bicycle_wam.models import BiCycleLiLaWAM
   m, info = BiCycleLiLaWAM.load_bundle('./outputs/stage2/latest', device='cpu', init_only=True)
   m.drop_training_decoders()
   m.save_bundle('./outputs/rtx4090_export', stats_dict=info.get('stats'), step=info.get('step', 0))
   "
   ```

### Phase 6: Closed-Loop RoboDojo-Sim Evaluation on RTX 4090
1. Start the policy WebSocket server (`xpolicylab_adapter/BiCycle_LiLa_WAM/deploy.py`):
   ```bash
   python xpolicylab_adapter/BiCycle_LiLa_WAM/deploy.py \
     --deploy-yml xpolicylab_adapter/BiCycle_LiLa_WAM/deploy.yml \
     --checkpoint ./outputs/rtx4090_export \
     --host 0.0.0.0 --port 9999
   ```
2. Connect the RoboDojo Isaac Sim evaluator to `ws://127.0.0.1:9999` and run closed-loop rollouts on `insert_key`, `plug_in_charger`, and the rest of `subset8` comparing `fast` vs. `birrt` mode (can toggle `birrt.enabled` or `force_mode` in `deploy.yml`).

### Phase 7 (Optional): Full 34-Task Stage 3 & Hugging Face Hub Upload
Once `subset8` wins closed-loop RoboDojo-Sim evaluations:
- Download `full34` (~64 GB) via `python scripts/download_robodojo_subset.py --subset full34 --out-dir ./data/RoboDojo`
- Fine-tune with `configs/stage3_full34_polish.yaml` (already updated with `max_history_frames: 12` and `adapter_lr_scale: 0.25`; adjust `micro_batch_size: 8, grad_accum_steps: 16` for 24 GB RTX 4090)
- Upload final verified bundle to Hugging Face Hub (`yxydw/...`).

---

## 4. Key Engineering Findings & Solved Pitfalls (Already Fixed in `main`)

Do **not** undo these fixes — they resolved critical performance/VRAM/correctness issues discovered during live Colab A100 runs:
1. **`_get_vlm_base_model()` in `bicycle_wam/models/vlm_physbrain.py`**: Calls inner `Qwen3VLModel` directly, bypassing the unused 151,936-vocab `lm_head` and `output_hidden_states=True` (saved **>10.1 GiB** VRAM that caused an early Step-1 CUDA OOM).
2. **Timestamped history `history_lengths` & `max_history_frames=12`**: Keeps history anchored at `t=0` and prevents zero-padded black frames from entering the VLM image processor.
3. **Chunkwise Parallel WY Gated DeltaNet (`bicycle_wam/models/gated_deltanet.py`)**: Replaced a 280-step Python loop (`chunk_size=64`, float32 state, masked-before-exp stability), cutting DiT+loss step time by **6.1×** and inference by **10–12.5×**.
4. **Adaptive Per-Cluster PyAV Video Seeking (`bicycle_wam/data/robodojo_dataset.py`)**: Groups sparse `cam_head` timestamps into clusters and seeks backward per cluster, with a huge-GOP guard that disables repeated seeks if a video lacks frequent keyframes.
5. **AdaLN Gate Bias Initialization = `0.5` (`bicycle_wam/models/bicycle_dit.py`)**: Prevents AdaLN-Zero from zeroing Cycle WAM gradients (`IDM -> a_hat -> FDM`) at step 0.
6. **JPEG `XPL-RGB1` & Msgpack Safety (`robodojo_dataset.py`, `bi_rrt_planner.py`)**: Preserves legacy BGR vs. RGB `XPL-RGB1` convention and copies read-only msgpack numpy views before PyTorch conversion.
7. **Stage 2 `adapter_lr_scale: 0.25`**: Stabilizes `MultiViewQueryAdapter` stop-grad target latents (`z_mid`, `z_far`, `z_event`) during coupled Cycle + Bi-RRT + VLM LoRA fine-tuning.

---

## 5. Ready-to-Paste Prompt for Your New Local Antigravity Tab

Copy and paste everything inside the block below into a new Antigravity conversation running on your local Windows / WSL2 machine:

```text
We are migrating the BiCycle-LiLa-WAM RoboDojo-Sim project from Google Colab to this local RTX 4090 machine.

First, clone/inspect https://github.com/yxydw98/BiCycle-LiLa-WAM (branch `main`) and read `docs/LOCAL_RTX4090_HANDOVER.md` in full — it has the exact architecture summary, Stage 1 Step 1,250 checkpoint details, tuned `configs/stage2_rtx4090_24gb.yaml`, and full Stage 2 -> Offline Eval -> RTX 4090 Closed-Loop Sim runbook.

Right now, help me execute Phase 1 & Phase 2:
1. Inspect this Windows machine and any WSL2 Ubuntu distros (`nvidia-smi`, `wsl -l -v`, free disk space, existing Conda/Python/uv/git installations) and search for any pre-existing `robodojo`, `xpolicylab`, `isaac`, or `lerobot` installations/environments already on disk.
2. Recommend whether to run Stage 2 training in WSL2 Ubuntu (preferred if available with GPU + fast ext4 SSD) or native Windows, set up the `BiCycle-LiLa-WAM` environment, verify `pytest -v`, guide me to place the Stage 1 Step 1,250 checkpoint files (`model.pt`, `config.yaml`, `stats.json` from Google Drive `MyDrive/BiCycle-LiLa-WAM/checkpoints/stage1/latest/`) + `HF_TOKEN`, download `subset8`, and launch Stage 2 training using `configs/stage2_rtx4090_24gb.yaml`.
```
