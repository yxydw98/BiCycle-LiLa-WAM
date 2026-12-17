# BiCycle-LiLa-WAM

**BiCycle-LiLa-WAM** is a lightweight (~2.6B total, ~0.32B trainable) hybrid **VLM + Latent Cycle World-Action Model with Bidirectional RRT Bridging**, engineered from a systematic synthesis of top non-agent RoboDojo-Sim policies (`PhysBrain-1.5-VLA`, `GigaBrain-0.8-WAM`, `WALL-WM-2.0`, `WorldScape-2.5`, `SANA-Robot`, `ThinkWAM`, `SimpleMemVLA`, `LiLa-WAM`, and `Cycle WAM`).

It is built to **train on Google Colab** (L4 24GB / A100 40–80GB) and **run real-time adaptive inference on an RTX 4090 (24 GB)** against RoboDojo-Sim via XPolicyLab's WebSocket interface.

## Open in Google Colab
- **Notebook 01 (Setup, HF Auth & VRAM Probe)**: https://colab.research.google.com/github/yxydw98/BiCycle-LiLa-WAM/blob/main/notebooks/01_colab_setup_auth_vram_probe.ipynb
- **Notebook 02 (3-Stage Training Pipeline)**: https://colab.research.google.com/github/yxydw98/BiCycle-LiLa-WAM/blob/main/notebooks/02_colab_train_pipeline.ipynb
- **Notebook 03 (Offline Eval & RTX 4090 Export)**: https://colab.research.google.com/github/yxydw98/BiCycle-LiLa-WAM/blob/main/notebooks/03_colab_offline_eval_and_export.ipynb

## Core Architecture Highlights
1. **Dual-Stream Visual Front-End**:
   - **Open & Memory Stream**: `DeepCybo/PhysBrain1.5-2B` (LoRA `r=32` in Stage 2/3) with `SimpleMemVLA`-style plaintext timestamped head-camera history (`<0.0s>, <1.0s>, ...`) and inference KV-prefix caching.
   - **Precision Geometric Stream**: Frozen `DINOv3-ViT-L/16` (mid-level blocks 17 & 21, with ungated `DINOv2-Large-reg4` fallback) across all 3 RoboDojo views (`cam_head`, `cam_left_wrist`, `cam_right_wrist`), compressed to `N_q=64` latent tokens via a `MultiViewQueryAdapter`.
2. **Scene- & Language-Conditioned Latent Goal (`GoalDeltaHead`) + Event Progress**:
   - Generalizes `LiLa-WAM`'s offline Visual Transition Token (VTT) into a test-time predicted latent goal $\hat{\mathbf{z}}_{\text{goal}} = \mathbf{z}_t + \Delta\mathbf{z}(\mathbf{c}_{\text{vlm}}, \mathbf{z}_t)$ supervised at automatic kinematic/gripper event-joint boundaries (`WALL-WM`).
3. **Unified 4-Mode `BiCycle-DiT` + Interleaved Gated DeltaNet (`SANA-Robot`)**:
   - `MODE_FWD_JOINT` (0): Foresight-aware flow-matching policy + near-fine (`64` tokens) / far-coarse (`16` tokens) latent foresight (`ThinkWAM`).
   - `MODE_FDM` (1): Forward dynamics model $\mathbf{z}_t, q_t, \mathbf{a} \mapsto \hat{\mathbf{z}}_{t+\Delta}$.
   - `MODE_IDM_BRIDGE` (2): Inverse dynamics / local Bi-RRT connector $(\mathbf{z}_{\text{src}}, \mathbf{z}_{\text{dst}}, q_{\text{src}}) \mapsto \mathbf{a}$.
   - `MODE_BWD_ROLLOUT` (3): Probabilistic Predecessor WAM expanding a backward funnel from $\hat{\mathbf{z}}_{\text{goal}}$ into free space ($\mathbf{z}_{\text{dst}}, \mathbf{c}_{\text{vlm}} \mapsto \hat{\mathbf{z}}_{\text{prev}}, \hat{q}_{\text{prev}}, \mathbf{a}$) without violating physical irreversibility.
4. **Latent Cycle Consistency + Bi-RRT Midpoint Bridge Closure**:
   - Differentiable 1-step IDM readout $\hat{\mathbf{a}} \to \text{FDM}$ couples inverse and forward dynamics in compact latent space (20× lighter than pixel video Cycle WAM).
   - Adaptive test-time Bi-RRT planner runs fast single-pass flow by default and triggers batched forward–backward tree connection + cycle re-ranking on precision bottlenecks (`insert_key`, `plug_in_charger`, stalls).

## Repository Layout
```text
BiCycle-LiLa-WAM/
├── bicycle_wam/
│   ├── config.py                  # Dataclass & YAML configs
│   ├── models/                    # GatedDeltaNet, DINOv3, Adapter, PhysBrain VLM, BiCycleDiT
│   ├── data/                      # RoboDojo LeRobot/HDF5 loader, cleaner, event segmenter, normalizer
│   ├── training/                  # Multi-mode + Cycle + Bi-RRT losses & 3-stage trainer
│   └── inference/                 # AdaptiveBiRRTPlanner & KV/GDN memory buffers
├── configs/                       # Stage 1 (L4/A100-40/A100-80), Stage 2, Stage 3, RTX 4090 presets
├── scripts/                       # profile_vram.py, download_robodojo_subset.py, eval_offline.py
├── xpolicylab_adapter/BiCycle_LiLa_WAM/  # XPolicyLab WebSocket server + scripts
├── notebooks/                     # Colab Setup/VRAM Probe, Training Pipeline, Offline Eval/Export
├── docs/SETUP_GUIDE.md            # HF + DINOv3 auth, Colab & RTX 4090 deployment walkthrough
└── tests/                         # Comprehensive CPU unit & contract test suite
```

## Quick Local Verification (CPU Smoke & Tests)
```bash
pytest -v
python scripts/profile_vram.py --cpu-smoke
```

See [docs/SETUP_GUIDE.md](docs/SETUP_GUIDE.md) for step-by-step Hugging Face + DINOv3 setup, Google Colab training, and RTX 4090 RoboDojo deployment.
