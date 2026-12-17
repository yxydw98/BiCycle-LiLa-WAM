"""XPolicyLab Model contract implementation for BiCycle-LiLa-WAM.

Contract methods:
  - __init__(model_cfg)
  - update_obs(obs)
  - update_obs_batch(obs_list)
  - get_action()
  - get_action_batch(env_idx_list=None)
  - reset()

Important: XPolicyLab decodes obs["vision"][<cam>]["color"] into RGB arrays before
calling update_obs / update_obs_batch. Never swap RGB/BGR channels here.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch

from bicycle_wam.config import BiCycleWAMConfig
from bicycle_wam.data.stats_normalizer import ActionStateNormalizer
from bicycle_wam.inference import AdaptiveBiRRTPlanner
from bicycle_wam.models import BiCycleLiLaWAM


def _chunk_to_action_dicts(chunk: np.ndarray) -> List[Dict[str, np.ndarray]]:
    """Convert [T, 14] array into XPolicyLab RoboDojo ARX X5 action dict list."""
    out: List[Dict[str, np.ndarray]] = []
    for row in chunk:
        row_f = np.asarray(row, dtype=np.float32)
        out.append(
            {
                "left_arm_joint_states": row_f[0:6].copy(),
                "left_ee_joint_states": row_f[6:7].copy(),
                "right_arm_joint_states": row_f[7:13].copy(),
                "right_ee_joint_states": row_f[13:14].copy(),
            }
        )
    return out


def _resolve_path(raw_path: Optional[str]) -> Optional[Path]:
    if not raw_path:
        return None
    p = Path(raw_path)
    if p.exists():
        return p
    adapter_dir = Path(__file__).resolve().parent
    repo_root = Path(__file__).resolve().parents[2]
    for base in (adapter_dir, repo_root):
        cand = base / p
        if cand.exists():
            return cand
    return None


class Model:
    """XPolicyLab-compliant policy wrapper around BiCycleLiLaWAM + AdaptiveBiRRTPlanner."""

    def __init__(self, model_cfg: Dict[str, Any]) -> None:
        self.model_cfg = dict(model_cfg or {})
        dev_str = self.model_cfg.get("device") or ("cuda:0" if torch.cuda.is_available() else "cpu")
        self.device = torch.device(dev_str)

        ckpt_path = _resolve_path(self.model_cfg.get("checkpoint_path"))
        if ckpt_path is not None:
            self.model, info = BiCycleLiLaWAM.load_bundle(ckpt_path, device=self.device, init_only=True)
            stats = info.get("stats")
            self.normalizer = (
                ActionStateNormalizer.from_dict(stats)
                if stats is not None
                else ActionStateNormalizer(self.model.cfg.dit.state_dim, self.model.cfg.dit.action_dim)
            )
        else:
            # Allow synthetic/tiny initialization for XPolicyLab debug smoke testing
            cfg_path = _resolve_path(self.model_cfg.get("config_path"))
            if cfg_path is not None and not self.model_cfg.get("use_tiny_stub", False):
                cfg = BiCycleWAMConfig.from_yaml(cfg_path)
            else:
                cfg = BiCycleWAMConfig.tiny_test_config()
            self.model = BiCycleLiLaWAM(cfg).to(self.device)
            self.normalizer = ActionStateNormalizer(cfg.dit.state_dim, cfg.dit.action_dim)

        self.model.drop_training_decoders()
        self.model.eval()

        use_birrt = self.model_cfg.get("use_birrt", True)
        if use_birrt == "always":
            self.force_mode: Optional[str] = "birrt"
        elif use_birrt is False:
            self.force_mode = "fast"
        else:
            self.force_mode = None  # Adaptive trigger

        control_hz = float(self.model_cfg.get("control_hz", 25.0))
        self.planner = AdaptiveBiRRTPlanner(
            model=self.model,
            normalizer=self.normalizer,
            device=self.device,
            control_hz=control_hz,
        )
        self._last_batch_size = 1
        self.last_telemetry: Dict[int, Dict[str, Any]] = {}

    def reset(self) -> None:
        self.planner.reset()
        self._last_batch_size = 1
        self.last_telemetry.clear()

    def update_obs(self, obs: Dict[str, Any]) -> None:
        self._last_batch_size = 1
        self.planner.update_obs(obs, env_idx=0)

    def update_obs_batch(self, obs_list: Sequence[Dict[str, Any]]) -> None:
        self._last_batch_size = len(obs_list)
        self.planner.update_obs_batch(obs_list)

    def get_action(self) -> List[Dict[str, np.ndarray]]:
        chunk, tel = self.planner.predict_chunk(env_idx=0, force_mode=self.force_mode)
        self.last_telemetry[0] = tel
        return _chunk_to_action_dicts(chunk)

    def get_action_batch(
        self, env_idx_list: Optional[Sequence[int]] = None
    ) -> List[List[Dict[str, np.ndarray]]]:
        indices = list(env_idx_list) if env_idx_list is not None else list(range(self._last_batch_size))
        chunks, tels = self.planner.predict_batch(indices, force_mode=self.force_mode)
        out: List[List[Dict[str, np.ndarray]]] = []
        for idx, chunk, tel in zip(indices, chunks, tels):
            self.last_telemetry[int(idx)] = tel
            out.append(_chunk_to_action_dicts(chunk))
        return out
