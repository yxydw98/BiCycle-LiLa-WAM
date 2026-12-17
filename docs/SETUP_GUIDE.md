# BiCycle-LiLa-WAM Cloud & RTX 4090 Setup Guide

This guide walks through everything needed to authenticate Hugging Face + DINOv3, profile VRAM on Google Colab, train Stages 1–3 with Google Drive checkpoint backups, and run inference on your RTX 4090 RoboDojo environment.

---

## 1. Hugging Face Authentication & Gated DINOv3 License Approval

`BiCycle-LiLa-WAM` uses two public Hugging Face models and one official dataset:
- **Embodied VLM Backbone**: [`DeepCybo/PhysBrain1.5-2B`](https://huggingface.co/DeepCybo/PhysBrain1.5-2B) (ungated, Apache/MIT-compatible Qwen3-VL-2B weights)
- **Geometric Vision Backbone (Primary)**: [`facebook/dinov3-vitl16-pretrain-lvd1689m`](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m) (**gated** — requires clicking "Agree" on Meta's DINOv3 license)
- **Geometric Vision Fallback (Ungated)**: [`facebook/dinov2-with-registers-large`](https://huggingface.co/facebook/dinov2-with-registers-large) (automatically loaded if DINOv3 access is pending!)
- **Dataset**: [`RoboDojo-Benchmark/RoboDojo`](https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo) (`RoboDojo_lerobot_v21_video`)

### Step-by-Step HF Login & License Setup
1. **Accept the DINOv3 license on Hugging Face**:
   - Visit https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m while signed in.
   - Review Meta's DINOv3 license and submit the access form (approval is usually automatic/instant).
2. **Create / copy an Access Token**:
   - Go to https://huggingface.co/settings/tokens → **Create new token** → select **Read** (or **Write** if you plan to push checkpoints to HF Hub later).
3. **Authenticate in Google Colab (Recommended: Colab Secrets)**:
   - In the left sidebar of Colab, click the **🔑 Secrets** icon.
   - Add a secret named **`HF_TOKEN`** and paste your token. Toggle **Notebook access** ON.
   - Notebook `01_colab_setup_auth_vram_probe.ipynb` reads `userdata.get("HF_TOKEN")` automatically and logs in via `huggingface_hub.login()`.
   - *(Fallback if running from terminal/CLI)*:
     ```bash
     pip install -U huggingface_hub
     hf auth login   # or: huggingface-cli login
     ```

---

## 2. GitHub + Google Drive Workflow (Colab)

Because Colab runtimes are ephemeral:
- **Code** lives on **GitHub** (cloned into `/content/BiCycle-LiLa-WAM`).
- **Datasets** (`subset8` ~15 GB or `full34` ~64 GB) are downloaded directly onto Colab's fast **local NVMe disk** (`/content/data/RoboDojo`) for fast DataLoader I/O.
- **Checkpoints & normalization stats** are mirrored every `save_every_steps` to **Google Drive** (`/content/drive/MyDrive/BiCycle-LiLa-WAM/checkpoints/`) via `--drive-backup-dir`.
  - If Colab disconnects, re-mount Drive and pass `--resume /content/drive/MyDrive/BiCycle-LiLa-WAM/checkpoints/stage1/latest` to continue seamlessly.

---

## 3. Selecting Your Colab GPU Tier (Probe First!)

Run Notebook **`01_colab_setup_auth_vram_probe.ipynb`** (or `python scripts/profile_vram.py`):
- **If Peak VRAM @ batch=4 < 21.5 GB (with `load_in_4bit: true`)**: **Colab L4 (24 GB)** is sufficient for Stage 1 & 2 (`configs/stage1_subset8_l4_24gb.yaml`), saving compute units during early ablations!
- **If you have Colab A100 (40 GB / 80 GB)**: Use `configs/stage1_subset8_a100_40gb.yaml` (micro_batch=16, full BF16 VLM) or `configs/stage1_subset8_a100_80gb.yaml` (micro_batch=48) for ~3–4× faster throughput on Stage 3 (`full34`).

---

## 4. Training Curriculum (Stages 1 → 2 → 3)

Run Notebook **`02_colab_train_pipeline.ipynb`**:
1. **Stage 1 (`configs/stage1_subset8_<gpu>.yaml`)**: Trains `BiCycle-DiT`, `MultiViewQueryAdapter`, `GoalDeltaHead`, `ProgressHead`, and `NearFarLatentDecoder` on the 8-task diagnostic subset (`insert_key`, `plug_in_charger`, `cover_blocks`, `swap_blocks`, `stack_bowls`, `hang_mugs`, `fill_pen_holder`, `put_bottles_into_dustbin`) with `PhysBrain1.5-2B` frozen.
2. **Stage 2 (`configs/stage2_cycle_birrt.yaml`, using `--init-from <stage1>/latest`)**: Enables differentiable **Latent Cycle Consistency**, **Bi-RRT Midpoint Meeting & Bridge Closure**, and unfreezes `PhysBrain1.5-2B` LoRA (`r=32`, LR `2e-5`).
3. **Stage 3 (`configs/stage3_full34_polish.yaml`, using `--init-from <stage2>/latest`)**: Scales to all 34 training tasks (`~64 GB`) with low-LR (`4e-5`) polish, 1.5× precision-task weighting, and instruction dropout to preserve zero-shot **Open** performance.

---

## 5. Exporting & Running on Your RTX 4090 Windows RoboDojo Environment

You **do not** need your RTX 4090 RoboDojo environment during Steps 1–4. Once Notebook **`03_colab_offline_eval_and_export.ipynb`** packages a lean inference bundle (`config.yaml`, `model.pt`, `stats.json` with training decoders stripped):

1. Download the exported bundle from Google Drive to your RTX 4090 machine.
2. Clone `BiCycle-LiLa-WAM` into your policy environment (native Windows Python 3.10–3.12 with CUDA PyTorch, or WSL2 Ubuntu):
   ```bash
   pip install -r requirements.txt
   pip install -e .
   ```
3. Launch the **WebSocket Policy Server** on your RTX 4090:
   ```bash
   python xpolicylab_adapter/BiCycle_LiLa_WAM/deploy.py \
     --deploy-yml xpolicylab_adapter/BiCycle_LiLa_WAM/deploy.yml \
     --checkpoint /path/to/exported_bundle \
     --host 0.0.0.0 --port 9999
   ```
4. Point your **RoboDojo Isaac Sim evaluator** at `ws://127.0.0.1:9999` (or your WSL2/Windows bridge IP):
   ```bash
   bash scripts/robodojo.sh client \
     --task insert_key \
     --policy-name BiCycle_LiLa_WAM \
     --policy-host 127.0.0.1 --policy-port 9999 \
     --ckpt latest --eval-num 50
   ```
5. To evaluate on all 42 tasks and generate official leaderboard tables, follow RoboDojo's `bash scripts/robodojo.sh summarize` workflow.
