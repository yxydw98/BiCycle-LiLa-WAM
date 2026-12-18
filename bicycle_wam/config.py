"""Configuration dataclasses and YAML I/O for BiCycle-LiLa-WAM."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml


@dataclass
class VisionConfig:
    """Multi-view frozen geometric vision backbone settings."""

    backbone_type: str = "dinov3_vitl16"  # "dinov3_vitl16" | "dinov2_vitl14_reg4" | "tiny_stub"
    model_id: str = "facebook/dinov3-vitl16-pretrain-lvd1689m"
    fallback_model_id: str = "facebook/dinov2-with-registers-large"
    allow_fallback: bool = True
    feature_layers: List[int] = field(default_factory=lambda: [17, 21])
    image_size: Tuple[int, int] = (224, 320)  # (H, W) divisible by 16 for DINOv3; auto-adjusted for patch=14
    camera_names: List[str] = field(
        default_factory=lambda: ["cam_head", "cam_left_wrist", "cam_right_wrist"]
    )
    freeze: bool = True
    stub_dim: int = 128
    stub_patch_size: int = 16


@dataclass
class VLMConfig:
    """Embodied VLM backbone + timestamped visual memory settings."""

    backbone_type: str = "physbrain1.5_2b"  # "physbrain1.5_2b" | "tiny_stub"
    model_id: str = "DeepCybo/PhysBrain1.5-2B"
    use_lora: bool = True
    lora_r: int = 32
    lora_alpha: int = 64
    lora_dropout: float = 0.05
    lora_target_modules: List[str] = field(
        default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    )
    freeze_backbone: bool = True
    load_in_4bit: bool = False
    num_cond_tokens: int = 32
    history_fps: float = 1.0
    max_history_frames: int = 24
    max_history_sec: float = 60.0
    vlm_image_size: Tuple[int, int] = (224, 224)
    stub_dim: int = 256


@dataclass
class DiTConfig:
    """Unified 4-mode BiCycle-DiT, adapter, and latent decoder settings."""

    hidden_dim: int = 768
    num_layers: int = 12
    num_heads: int = 8
    mlp_ratio: float = 4.0
    dropout: float = 0.0
    gdn_layer_indices: List[int] = field(default_factory=lambda: [2, 5, 8, 11])
    num_adapter_queries: int = 64
    adapter_layers: int = 4
    decoder_layers: int = 4
    far_pool_tokens: int = 16
    state_dim: int = 14
    action_dim: int = 14
    action_horizon: int = 32
    execute_horizon: int = 16
    action_history_len: int = 8
    near_delta: int = 16
    far_delta: int = 32
    num_modes: int = 4  # 0: FWD-Joint, 1: FDM, 2: IDM/Bridge, 3: BWD-Rollout


@dataclass
class BiRRTConfig:
    """Test-time adaptive Bidirectional RRT + Cycle verification planner."""

    enabled: bool = True
    num_fwd_candidates: int = 4
    num_bwd_candidates: int = 4
    bwd_depth: int = 2
    num_euler_steps: int = 10
    adaptive_fdm_threshold: float = 0.18
    stall_progress_threshold: float = 0.02
    enable_think_refine: bool = True
    vlm_refresh_interval: int = 2
    proprio_dist_weight: float = 0.25
    cycle_score_weight: float = 1.0
    goal_dist_weight: float = 0.5


@dataclass
class TrainConfig:
    """Three-stage training curriculum and optimization hyperparameters."""

    stage: int = 1  # 1: Base Multi-Mode (frozen VLM), 2: Cycle + Bi-RRT + VLM LoRA, 3: Full 34-task + Polish
    micro_batch_size: int = 16
    grad_accum_steps: int = 4
    lr_expert: float = 2e-4
    lr_vlm_lora: float = 2e-5
    adapter_lr_scale: float = 0.25  # Stage 2+ multiplier on lr_expert for adapter + vision projections
    min_lr_ratio: float = 0.05
    warmup_steps: int = 500
    total_steps: int = 30000
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    bf16: bool = True
    grad_checkpointing: bool = True
    num_workers: int = 4
    # Sampling weights across [FWD-Joint, FDM, IDM/Bridge, BWD-Rollout]
    mode_probs: List[float] = field(default_factory=lambda: [0.45, 0.15, 0.20, 0.20])
    lambda_ff: float = 0.5
    lambda_goal: float = 0.3
    lambda_prog: float = 0.2
    lambda_cycle: float = 0.4
    lambda_birrt: float = 0.4
    lambda_bwd_proprio: float = 0.2
    sigma_max: float = 1.0
    precision_task_weight: float = 1.5
    instruction_dropout_prob: float = 0.1
    save_every_steps: int = 500
    eval_every_steps: int = 500
    log_every_steps: int = 20
    seed: int = 42


@dataclass
class BiCycleWAMConfig:
    """Top-level configuration container for BiCycle-LiLa-WAM."""

    vision: VisionConfig = field(default_factory=VisionConfig)
    vlm: VLMConfig = field(default_factory=VLMConfig)
    dit: DiTConfig = field(default_factory=DiTConfig)
    birrt: BiRRTConfig = field(default_factory=BiRRTConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    task_subset: str = "subset8"  # "demo" | "subset8" | "full34"

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["vision"]["image_size"] = list(self.vision.image_size)
        data["vlm"]["vlm_image_size"] = list(self.vlm.vlm_image_size)
        return data

    def to_yaml(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w", encoding="utf-8") as f:
            yaml.safe_dump(self.to_dict(), f, sort_keys=False)

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "BiCycleWAMConfig":
        raw = dict(raw or {})
        v_raw = dict(raw.get("vision", {}))
        if "image_size" in v_raw:
            v_raw["image_size"] = tuple(v_raw["image_size"])
        vlm_raw = dict(raw.get("vlm", {}))
        if "vlm_image_size" in vlm_raw:
            vlm_raw["vlm_image_size"] = tuple(vlm_raw["vlm_image_size"])
        dit_raw = dict(raw.get("dit", {}))
        birrt_raw = dict(raw.get("birrt", {}))
        train_raw = dict(raw.get("train", {}))
        return cls(
            vision=VisionConfig(**v_raw),
            vlm=VLMConfig(**vlm_raw),
            dit=DiTConfig(**dit_raw),
            birrt=BiRRTConfig(**birrt_raw),
            train=TrainConfig(**train_raw),
            task_subset=raw.get("task_subset", "subset8"),
        )

    @classmethod
    def from_yaml(cls, path: str | Path) -> "BiCycleWAMConfig":
        with Path(path).open("r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        return cls.from_dict(raw)

    @classmethod
    def tiny_test_config(cls) -> "BiCycleWAMConfig":
        """Lightweight CPU-friendly configuration for fast unit & CI tests."""
        return cls(
            vision=VisionConfig(
                backbone_type="tiny_stub",
                feature_layers=[1, 2],
                image_size=(64, 64),
                stub_dim=64,
                stub_patch_size=16,
            ),
            vlm=VLMConfig(
                backbone_type="tiny_stub",
                use_lora=False,
                freeze_backbone=False,
                num_cond_tokens=8,
                max_history_frames=4,
                vlm_image_size=(64, 64),
                stub_dim=64,
            ),
            dit=DiTConfig(
                hidden_dim=128,
                num_layers=4,
                num_heads=4,
                mlp_ratio=2.0,
                gdn_layer_indices=[1, 3],
                num_adapter_queries=16,
                adapter_layers=2,
                decoder_layers=2,
                far_pool_tokens=4,
                state_dim=14,
                action_dim=14,
                action_horizon=16,
                execute_horizon=8,
                action_history_len=4,
                near_delta=8,
                far_delta=16,
            ),
            birrt=BiRRTConfig(
                enabled=True,
                num_fwd_candidates=4,
                num_bwd_candidates=4,
                bwd_depth=2,
                num_euler_steps=4,
            ),
            train=TrainConfig(
                stage=2,
                micro_batch_size=2,
                grad_accum_steps=1,
                bf16=False,
                grad_checkpointing=False,
                num_workers=0,
                total_steps=10,
                warmup_steps=2,
            ),
            task_subset="demo",
        )
