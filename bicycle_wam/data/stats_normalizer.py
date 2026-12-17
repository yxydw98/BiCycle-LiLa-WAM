"""State and action normalization with q01/q99 outlier resistance or z-score statistics."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, Union

import numpy as np
import torch

ArrayOrTensor = Union[np.ndarray, torch.Tensor]


class ActionStateNormalizer:
    """Normalizes 14-DoF ARX X5 joint states & actions into bounded [-1, 1] space."""

    def __init__(
        self,
        state_dim: int = 14,
        action_dim: int = 14,
        mode: str = "quantile",
        min_scale: float = 1e-4,
    ) -> None:
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.mode = mode
        self.min_scale = min_scale

        self.state_q01 = np.full(state_dim, -1.0, dtype=np.float32)
        self.state_q99 = np.full(state_dim, 1.0, dtype=np.float32)
        self.action_q01 = np.full(action_dim, -1.0, dtype=np.float32)
        self.action_q99 = np.full(action_dim, 1.0, dtype=np.float32)
        self.state_mean = np.zeros(state_dim, dtype=np.float32)
        self.state_std = np.ones(state_dim, dtype=np.float32)
        self.action_mean = np.zeros(action_dim, dtype=np.float32)
        self.action_std = np.ones(action_dim, dtype=np.float32)

    def fit(self, states_iter: Iterable[np.ndarray], actions_iter: Iterable[np.ndarray]) -> "ActionStateNormalizer":
        all_s = np.concatenate([np.asarray(s, dtype=np.float32) for s in states_iter], axis=0)
        all_a = np.concatenate([np.asarray(a, dtype=np.float32) for a in actions_iter], axis=0)

        self.state_q01 = np.quantile(all_s, 0.01, axis=0).astype(np.float32)
        self.state_q99 = np.quantile(all_s, 0.99, axis=0).astype(np.float32)
        self.action_q01 = np.quantile(all_a, 0.01, axis=0).astype(np.float32)
        self.action_q99 = np.quantile(all_a, 0.99, axis=0).astype(np.float32)

        self.state_mean = all_s.mean(axis=0).astype(np.float32)
        self.state_std = np.maximum(all_s.std(axis=0), self.min_scale).astype(np.float32)
        self.action_mean = all_a.mean(axis=0).astype(np.float32)
        self.action_std = np.maximum(all_a.std(axis=0), self.min_scale).astype(np.float32)
        return self

    def _norm(self, x: ArrayOrTensor, low: np.ndarray, high: np.ndarray, mean: np.ndarray, std: np.ndarray) -> ArrayOrTensor:
        if torch.is_tensor(x):
            dev, dt = x.device, x.dtype
            if self.mode == "quantile":
                lo = torch.as_tensor(low, device=dev, dtype=dt)
                hi = torch.as_tensor(high, device=dev, dtype=dt)
                span = torch.clamp(hi - lo, min=self.min_scale)
                return torch.clamp(2.0 * (x - lo) / span - 1.0, -1.5, 1.5)
            m = torch.as_tensor(mean, device=dev, dtype=dt)
            s = torch.as_tensor(std, device=dev, dtype=dt)
            return (x - m) / s
        arr = np.asarray(x, dtype=np.float32)
        if self.mode == "quantile":
            span = np.maximum(high - low, self.min_scale)
            return np.clip(2.0 * (arr - low) / span - 1.0, -1.5, 1.5).astype(np.float32)
        return ((arr - mean) / std).astype(np.float32)

    def _unnorm(self, x: ArrayOrTensor, low: np.ndarray, high: np.ndarray, mean: np.ndarray, std: np.ndarray) -> ArrayOrTensor:
        if torch.is_tensor(x):
            dev, dt = x.device, x.dtype
            if self.mode == "quantile":
                lo = torch.as_tensor(low, device=dev, dtype=dt)
                hi = torch.as_tensor(high, device=dev, dtype=dt)
                span = torch.clamp(hi - lo, min=self.min_scale)
                return (x + 1.0) * 0.5 * span + lo
            m = torch.as_tensor(mean, device=dev, dtype=dt)
            s = torch.as_tensor(std, device=dev, dtype=dt)
            return x * s + m
        arr = np.asarray(x, dtype=np.float32)
        if self.mode == "quantile":
            span = np.maximum(high - low, self.min_scale)
            return ((arr + 1.0) * 0.5 * span + low).astype(np.float32)
        return (arr * std + mean).astype(np.float32)

    def normalize_state(self, x: ArrayOrTensor) -> ArrayOrTensor:
        return self._norm(x, self.state_q01, self.state_q99, self.state_mean, self.state_std)

    def normalize_action(self, x: ArrayOrTensor) -> ArrayOrTensor:
        return self._norm(x, self.action_q01, self.action_q99, self.action_mean, self.action_std)

    def unnormalize_action(self, x: ArrayOrTensor) -> ArrayOrTensor:
        return self._unnorm(x, self.action_q01, self.action_q99, self.action_mean, self.action_std)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "state_dim": self.state_dim,
            "action_dim": self.action_dim,
            "mode": self.mode,
            "min_scale": self.min_scale,
            "state_q01": self.state_q01.tolist(),
            "state_q99": self.state_q99.tolist(),
            "action_q01": self.action_q01.tolist(),
            "action_q99": self.action_q99.tolist(),
            "state_mean": self.state_mean.tolist(),
            "state_std": self.state_std.tolist(),
            "action_mean": self.action_mean.tolist(),
            "action_std": self.action_std.tolist(),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ActionStateNormalizer":
        obj = cls(
            state_dim=int(data.get("state_dim", 14)),
            action_dim=int(data.get("action_dim", 14)),
            mode=str(data.get("mode", "quantile")),
            min_scale=float(data.get("min_scale", 1e-4)),
        )
        for key in (
            "state_q01",
            "state_q99",
            "action_q01",
            "action_q99",
            "state_mean",
            "state_std",
            "action_mean",
            "action_std",
        ):
            if key in data:
                setattr(obj, key, np.asarray(data[key], dtype=np.float32))
        return obj

    def save_json(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load_json(cls, path: str | Path) -> "ActionStateNormalizer":
        with Path(path).open("r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))
