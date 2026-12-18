"""Top-level BiCycleLiLaWAM model integrating Vision, VLM Memory, Adapter, DiT, Cycle & Bi-RRT."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from bicycle_wam.config import BiCycleWAMConfig
from bicycle_wam.models.bicycle_dit import (
    MODE_BWD_ROLLOUT,
    MODE_FDM,
    MODE_FWD_JOINT,
    MODE_IDM_BRIDGE,
    BiCycleDiT,
)
from bicycle_wam.models.multiview_adapter import MultiViewQueryAdapter, NearFarLatentDecoder
from bicycle_wam.models.vision_dinov3 import MultiLevelGeometricEncoder
from bicycle_wam.models.vlm_physbrain import KVPrefixCache, PhysBrainMemoryEncoder


class BiCycleLiLaWAM(nn.Module):
    """Unified Hybrid VLM + Lightweight Latent Cycle World-Action Model."""

    def __init__(self, cfg: BiCycleWAMConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.dit.hidden_dim

        self.vision_encoder = MultiLevelGeometricEncoder(cfg.vision, output_dim=d)
        self.adapter = MultiViewQueryAdapter(
            dim=d,
            num_queries=cfg.dit.num_adapter_queries,
            num_layers=cfg.dit.adapter_layers,
            num_heads=cfg.dit.num_heads,
            mlp_ratio=cfg.dit.mlp_ratio,
            dropout=cfg.dit.dropout,
        )
        self.vlm_encoder = PhysBrainMemoryEncoder(
            cfg.vlm, expert_dim=d, dit_heads=cfg.dit.num_heads
        )
        self.dit = BiCycleDiT(cfg.dit)
        self.latent_decoder: Optional[NearFarLatentDecoder] = NearFarLatentDecoder(
            dim=d,
            num_layers=cfg.dit.decoder_layers,
            num_heads=cfg.dit.num_heads,
            far_pool_tokens=cfg.dit.far_pool_tokens,
            mlp_ratio=cfg.dit.mlp_ratio,
        )
        self.set_grad_checkpointing(cfg.train.grad_checkpointing)

    def set_grad_checkpointing(self, enabled: bool) -> None:
        self.dit.grad_checkpointing = bool(enabled)
        if not self.vlm_encoder.is_stub:
            backbone = self.vlm_encoder.backbone
            if enabled:
                if hasattr(backbone, "activation_checkpointing_enable"):
                    try:
                        backbone.activation_checkpointing_enable(
                            gradient_checkpointing_kwargs={"use_reentrant": False}
                        )
                    except TypeError:
                        backbone.activation_checkpointing_enable()
                elif hasattr(backbone, "gradient_checkpointing_enable"):
                    try:
                        backbone.gradient_checkpointing_enable(
                            gradient_checkpointing_kwargs={"use_reentrant": False}
                        )
                    except TypeError:
                        backbone.gradient_checkpointing_enable()
                if hasattr(backbone, "enable_input_require_grads"):
                    backbone.enable_input_require_grads()
            else:
                if hasattr(backbone, "activation_checkpointing_disable"):
                    backbone.activation_checkpointing_disable()
                elif hasattr(backbone, "gradient_checkpointing_disable"):
                    backbone.gradient_checkpointing_disable()

    def drop_training_decoders(self) -> None:
        """Discard Q-Former latent decoder for lean RTX 4090 inference."""
        self.latent_decoder = None

    def configure_stage(self, stage: int) -> None:
        """Freeze/unfreeze modules appropriately for Stage 1 vs Stage 2/3."""
        self.cfg.train.stage = stage
        # Always keep geometric DINO encoder frozen when configured
        if self.cfg.vision.freeze:
            for p in self.vision_encoder.backbone.parameters():
                p.requires_grad = False
            self.vision_encoder.backbone.eval()

        # VLM backbone LoRA is frozen in Stage 1, active in Stage 2/3 (if use_lora=True)
        vlm_trainable = stage >= 2 and (self.cfg.vlm.use_lora or self.vlm_encoder.is_stub)
        if self.vlm_encoder.is_stub:
            for p in self.vlm_encoder.backbone.parameters():
                p.requires_grad = vlm_trainable
        else:
            for name, p in self.vlm_encoder.backbone.named_parameters():
                if "lora_" in name:
                    p.requires_grad = vlm_trainable
                else:
                    p.requires_grad = not self.cfg.vlm.freeze_backbone

    def parameter_groups(self) -> List[Dict[str, Any]]:
        """Split trainable parameters into expert, stabilized adapter (Stage 2+), and VLM LoRA groups."""
        vlm_lora_params = [p for p in self.vlm_encoder.vlm_lora_parameters() if p.requires_grad]
        vlm_lora_ids = {id(p) for p in vlm_lora_params}

        scale = float(self.cfg.train.adapter_lr_scale)
        use_slow_adapter = self.cfg.train.stage >= 2 and 0.0 < scale < 1.0
        adapter_params: List[torch.nn.Parameter] = []
        adapter_ids = set()
        if use_slow_adapter:
            for mod in (self.adapter, self.vision_encoder):
                for p in mod.parameters():
                    if p.requires_grad and id(p) not in vlm_lora_ids and id(p) not in adapter_ids:
                        adapter_params.append(p)
                        adapter_ids.add(id(p))

        expert_params = [
            p
            for p in self.parameters()
            if p.requires_grad and id(p) not in vlm_lora_ids and id(p) not in adapter_ids
        ]
        groups: List[Dict[str, Any]] = []
        if expert_params:
            groups.append({"params": expert_params, "lr": self.cfg.train.lr_expert, "name": "expert"})
        if adapter_params:
            groups.append(
                {"params": adapter_params, "lr": self.cfg.train.lr_expert * scale, "name": "adapter"}
            )
        if vlm_lora_params and self.cfg.train.lr_vlm_lora > 0:
            groups.append(
                {"params": vlm_lora_params, "lr": self.cfg.train.lr_vlm_lora, "name": "vlm_lora"}
            )
        return groups

    def encode_vision(self, images_by_cam: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode 3-view RGB batch -> (compact_latent [B, N_q, D], raw_patch_tokens [B, N_p, D])."""
        patch_tokens = self.vision_encoder(images_by_cam)
        latent = self.adapter(patch_tokens)
        return latent, patch_tokens

    def encode_vlm(
        self,
        images_by_cam: Dict[str, torch.Tensor],
        instructions: Sequence[str],
        z_curr: torch.Tensor,
        history_frames: Optional[torch.Tensor] = None,
        history_timestamps: Optional[torch.Tensor] = None,
        kv_cache: Optional[KVPrefixCache] = None,
        vlm_refresh_interval: int = 1,
        history_lengths: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[KVPrefixCache]]:
        return self.vlm_encoder(
            images_by_cam=images_by_cam,
            instructions=instructions,
            z_curr=z_curr,
            history_frames=history_frames,
            history_timestamps=history_timestamps,
            kv_cache=kv_cache,
            vlm_refresh_interval=vlm_refresh_interval,
            history_lengths=history_lengths,
        )

    def forward_fwd_joint(
        self,
        noisy_actions: torch.Tensor,
        timestep: torch.Tensor,
        q_curr: torch.Tensor,
        z_src: torch.Tensor,
        c_vlm: torch.Tensor,
        z_goal: torch.Tensor,
        hist_actions: Optional[torch.Tensor] = None,
        gdn_states_in: Optional[List[Optional[torch.Tensor]]] = None,
    ) -> Dict[str, Any]:
        return self.dit.forward_fwd_joint(
            noisy_actions=noisy_actions,
            timestep=timestep,
            q_curr=q_curr,
            z_src=z_src,
            c_vlm=c_vlm,
            z_goal=z_goal,
            hist_actions=hist_actions,
            gdn_states_in=gdn_states_in,
        )

    def forward_fdm(
        self,
        clean_actions: torch.Tensor,
        q_curr: torch.Tensor,
        z_src: torch.Tensor,
        timestep: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return self.dit.forward_fdm(
            clean_actions=clean_actions, q_curr=q_curr, z_src=z_src, timestep=timestep
        )

    def forward_idm(
        self,
        noisy_actions: torch.Tensor,
        timestep: torch.Tensor,
        q_src: torch.Tensor,
        z_src: torch.Tensor,
        z_dst: torch.Tensor,
    ) -> torch.Tensor:
        return self.dit.forward_idm(
            noisy_actions=noisy_actions, timestep=timestep, q_src=q_src, z_src=z_src, z_dst=z_dst
        )

    def forward_bwd_rollout(
        self,
        noisy_actions: torch.Tensor,
        timestep: torch.Tensor,
        z_dst: torch.Tensor,
        c_vlm: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        return self.dit.forward_bwd_rollout(
            noisy_actions=noisy_actions, timestep=timestep, z_dst=z_dst, c_vlm=c_vlm
        )

    def differentiable_one_step_idm(
        self,
        z_src: torch.Tensor,
        z_dst: torch.Tensor,
        q_src: torch.Tensor,
        noise: Optional[torch.Tensor] = None,
        sigma_max: float = 1.0,
    ) -> torch.Tensor:
        """Cycle WAM differentiable 1-step action readout from noise at flow s=0 (tau_max).

        In rectified flow x_s = (1 - s) * eps + s * a_1 with target velocity v = a_1 - eps,
        starting from eps at s = 0 (maximum noise scale sigma_max = 1.0) yields:
            a_hat = clamp(eps + sigma_max * v_IDM(eps, s=0; z_src, z_dst, q_src), -1, 1)
        Wait: note that whether written as (eps + v) for target (a_1 - eps) or (eps - sigma * v),
        the gradient d(a_hat)/d(theta_IDM) stays fully intact through the shared DiT!
        """
        bsz = z_src.shape[0]
        if noise is None:
            noise = torch.randn(
                bsz, self.cfg.dit.action_horizon, self.cfg.dit.action_dim,
                device=z_src.device, dtype=z_src.dtype,
            )
        s_zero = torch.zeros(bsz, device=z_src.device, dtype=z_src.dtype)
        v_pred = self.forward_idm(
            noisy_actions=noise, timestep=s_zero, q_src=q_src, z_src=z_src, z_dst=z_dst
        )
        # Flow direction s: 0 -> 1 has x_1 = x_0 + v_star
        a_hat = torch.clamp(noise + sigma_max * v_pred, -1.0, 1.0)
        return a_hat

    @torch.no_grad()
    def sample_flow(
        self,
        mode: int,
        num_steps: Optional[int] = None,
        *,
        q_curr: Optional[torch.Tensor] = None,
        z_src: Optional[torch.Tensor] = None,
        z_dst: Optional[torch.Tensor] = None,
        c_vlm: Optional[torch.Tensor] = None,
        z_goal: Optional[torch.Tensor] = None,
        hist_actions: Optional[torch.Tensor] = None,
        gdn_states_in: Optional[List[Optional[torch.Tensor]]] = None,
        noise: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """Integrate flow matching ODE from s=0 -> 1 using Euler steps for any action mode."""
        steps = num_steps or self.cfg.birrt.num_euler_steps
        ref = z_src if z_src is not None else z_dst
        assert ref is not None, "Either z_src or z_dst must be provided to sample_flow."
        bsz = ref.shape[0]
        device = ref.device
        dtype = ref.dtype

        if noise is None:
            x = torch.randn(bsz, self.cfg.dit.action_horizon, self.cfg.dit.action_dim, device=device, dtype=dtype)
        else:
            x = noise.clone()

        dt = 1.0 / float(steps)
        last_out: Dict[str, Any] = {}

        for step_idx in range(steps):
            s_val = float(step_idx) * dt
            t_tensor = torch.full((bsz,), s_val, device=device, dtype=dtype)

            if mode == MODE_FWD_JOINT:
                assert q_curr is not None and z_src is not None and c_vlm is not None and z_goal is not None
                out = self.forward_fwd_joint(
                    noisy_actions=x,
                    timestep=t_tensor,
                    q_curr=q_curr,
                    z_src=z_src,
                    c_vlm=c_vlm,
                    z_goal=z_goal,
                    hist_actions=hist_actions,
                    gdn_states_in=gdn_states_in,
                )
                v = out["v_action"]
                last_out = out
            elif mode == MODE_IDM_BRIDGE:
                assert q_curr is not None and z_src is not None and z_dst is not None
                v = self.forward_idm(
                    noisy_actions=x,
                    timestep=t_tensor,
                    q_src=q_curr,
                    z_src=z_src,
                    z_dst=z_dst,
                )
                last_out = {}
            elif mode == MODE_BWD_ROLLOUT:
                assert z_dst is not None and c_vlm is not None
                out = self.forward_bwd_rollout(
                    noisy_actions=x,
                    timestep=t_tensor,
                    z_dst=z_dst,
                    c_vlm=c_vlm,
                )
                v = out["v_action"]
                last_out = out
            else:
                raise ValueError(f"sample_flow does not integrate mode={mode} (FDM is single-pass).")

            x = x + dt * v

        x = torch.clamp(x, -1.5, 1.5)
        result: Dict[str, Any] = {"actions": x}
        result.update(last_out)
        return result

    def save_bundle(
        self,
        output_dir: str | Path,
        stats_dict: Optional[Dict[str, Any]] = None,
        optimizer: Optional[torch.optim.Optimizer] = None,
        scheduler: Optional[Any] = None,
        step: int = 0,
        epoch: int = 0,
        extra_meta: Optional[Dict[str, Any]] = None,
    ) -> Path:
        """Save self-contained model checkpoint + config + normalization stats."""
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        self.cfg.to_yaml(out_path / "config.yaml")

        if stats_dict is not None:
            with (out_path / "stats.json").open("w", encoding="utf-8") as f:
                json.dump(stats_dict, f, indent=2)

        # Save trainable weights (excludes frozen DINO/VLM base weights if frozen; keeps LoRA + expert)
        frozen_backbone_prefixes = set()
        if self.cfg.vision.freeze and self.vision_encoder.is_hf:
            frozen_backbone_prefixes.add("vision_encoder.backbone.")
        if self.cfg.vlm.freeze_backbone and not self.vlm_encoder.is_stub:
            # Save only LoRA weights from VLM backbone
            model_state = {
                k: v.detach().cpu()
                for k, v in self.state_dict().items()
                if not any(k.startswith(pref) for pref in frozen_backbone_prefixes)
                and (not k.startswith("vlm_encoder.backbone.") or "lora_" in k)
            }
        else:
            model_state = {
                k: v.detach().cpu()
                for k, v in self.state_dict().items()
                if not any(k.startswith(pref) for pref in frozen_backbone_prefixes)
            }

        payload: Dict[str, Any] = {
            "model": model_state,
            "step": int(step),
            "epoch": int(epoch),
            "meta": extra_meta or {},
        }
        torch.save(payload, out_path / "model.pt")

        if optimizer is not None or scheduler is not None:
            train_state = {
                "step": int(step),
                "epoch": int(epoch),
                "optimizer": optimizer.state_dict() if optimizer is not None else None,
                "scheduler": scheduler.state_dict() if scheduler is not None else None,
            }
            torch.save(train_state, out_path / "trainer_state.pt")

        return out_path

    @classmethod
    def load_bundle(
        cls,
        bundle_dir: str | Path,
        device: str | torch.device = "cpu",
        init_only: bool = False,
        override_cfg: Optional[BiCycleWAMConfig] = None,
    ) -> Tuple["BiCycleLiLaWAM", Dict[str, Any]]:
        """Load model bundle cleanly.

        Args:
            bundle_dir: Directory containing `config.yaml` and `model.pt`.
            device: Target device.
            init_only: If True, ignores `trainer_state.pt` (used for `--init_from` stage transitions).
            override_cfg: Optional config overriding the saved `config.yaml`.
        """
        bpath = Path(bundle_dir)
        cfg = override_cfg if override_cfg is not None else BiCycleWAMConfig.from_yaml(bpath / "config.yaml")
        model = cls(cfg)
        ckpt = torch.load(bpath / "model.pt", map_location="cpu", weights_only=False)
        missing, unexpected = model.load_state_dict(ckpt["model"], strict=False)
        # Filter out expected frozen base keys from missing list
        info: Dict[str, Any] = {
            "step": ckpt.get("step", 0),
            "epoch": ckpt.get("epoch", 0),
            "missing_keys": missing,
            "unexpected_keys": unexpected,
            "stats": None,
            "trainer_state": None,
        }
        stats_file = bpath / "stats.json"
        if stats_file.exists():
            with stats_file.open("r", encoding="utf-8") as f:
                info["stats"] = json.load(f)

        trainer_file = bpath / "trainer_state.pt"
        if not init_only and trainer_file.exists():
            info["trainer_state"] = torch.load(trainer_file, map_location="cpu", weights_only=False)

        model.to(device)
        return model, info
