"""Offline diagnostic evaluator comparing Fast, Cycle-Reranked, and Full Bi-RRT modes."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
import torch
import torch.nn.functional as F

from bicycle_wam.config import BiCycleWAMConfig
from bicycle_wam.data import (
    ActionStateNormalizer,
    RoboDojoDataset,
    SyntheticRoboDojoDataset,
)
from bicycle_wam.data.robodojo_dataset import PRECISION_TASKS
from bicycle_wam.inference import AdaptiveBiRRTPlanner
from bicycle_wam.models import BiCycleLiLaWAM
from bicycle_wam.training.train import _build_stratified_val_subset


def _summarize_bucket(bucket: Dict[str, List[float]]) -> Dict[str, Any]:
    bridges = bucket["bridge"]
    return {
        "count": len(bucket["l1"]),
        "action_l1": float(np.mean(bucket["l1"])),
        "action_mse": float(np.mean(bucket["mse"])),
        "mean_birrt_bridge_dist": float(np.mean(bridges)) if bridges else float("nan"),
    }


@torch.no_grad()
def evaluate_checkpoint(
    bundle_dir: str | Path,
    data_root: str | None = None,
    synthetic: bool = False,
    max_samples: int = 16,
    device_str: str | None = None,
    out_json: str | None = None,
) -> Dict[str, Any]:
    device = torch.device(device_str or ("cuda" if torch.cuda.is_available() else "cpu"))
    model, info = BiCycleLiLaWAM.load_bundle(bundle_dir, device=device, init_only=True)
    model.drop_training_decoders()
    model.eval()

    norm = (
        ActionStateNormalizer.from_dict(info["stats"])
        if info.get("stats") is not None
        else ActionStateNormalizer(model.cfg.dit.state_dim, model.cfg.dit.action_dim)
    )

    if synthetic or data_root is None:
        ds = SyntheticRoboDojoDataset(model.cfg, num_episodes=4, episode_len=40, seed=99)
    else:
        ds = RoboDojoDataset(model.cfg, data_root=data_root, normalizer=norm, split="val")

    eval_ds = _build_stratified_val_subset(ds, max_samples=max_samples)
    modes = ["fast", "birrt"]
    results: Dict[str, Dict[str, Any]] = {}

    for mode in modes:
        planner = AdaptiveBiRRTPlanner(model, norm, device=device)
        l1_errs: List[float] = []
        mse_errs: List[float] = []
        latencies: List[float] = []
        fdm_disagrees: List[float] = []
        bridge_dists: List[float] = []
        task_buckets: Dict[str, Dict[str, List[float]]] = {}
        group_buckets: Dict[str, Dict[str, List[float]]] = {
            "precision": {"l1": [], "mse": [], "bridge": []},
            "non_precision": {"l1": [], "mse": [], "bridge": []},
        }

        n_eval = len(eval_ds)
        for i in range(n_eval):
            planner.reset(env_idx=0)
            sample = eval_ds[i]
            task_name = str(sample.get("task_name", "unknown"))
            grp_name = "precision" if task_name in PRECISION_TASKS else "non_precision"
            t_bucket = task_buckets.setdefault(task_name, {"l1": [], "mse": [], "bridge": []})
            g_bucket = group_buckets[grp_name]

            # Feed available history frames first so planner memory matches training
            n_hist = sample["history_frames"].shape[0]
            for h_idx in range(n_hist):
                obs_h = {
                    "vision": {
                        cam: {
                            "color": (
                                sample["history_frames"][h_idx].permute(1, 2, 0).numpy() * 255.0
                            ).astype(np.uint8)
                        }
                        if cam == "cam_head"
                        else {
                            "color": (
                                sample["curr_images"][cam].permute(1, 2, 0).numpy() * 255.0
                            ).astype(np.uint8)
                        }
                        for cam in model.cfg.vision.camera_names
                    },
                    "state": norm.unnormalize_action(sample["state"].numpy()),
                    "instruction": sample["instruction"],
                }
                planner.update_obs(obs_h, env_idx=0)

            # Final current obs
            obs_curr = {
                "vision": {
                    cam: {
                        "color": (sample["curr_images"][cam].permute(1, 2, 0).numpy() * 255.0).astype(
                            np.uint8
                        )
                    }
                    for cam in model.cfg.vision.camera_names
                },
                "state": norm.unnormalize_action(sample["state"].numpy()),
                "instruction": sample["instruction"],
            }
            planner.update_obs(obs_curr, env_idx=0)

            pred_chunk, tel = planner.predict_chunk(env_idx=0, force_mode=mode)
            gt_chunk = norm.unnormalize_action(
                sample["action_curr"][: model.cfg.dit.execute_horizon].numpy()
            )
            l1 = float(np.mean(np.abs(pred_chunk - gt_chunk)))
            mse = float(np.mean((pred_chunk - gt_chunk) ** 2))
            l1_errs.append(l1)
            mse_errs.append(mse)
            t_bucket["l1"].append(l1)
            t_bucket["mse"].append(mse)
            g_bucket["l1"].append(l1)
            g_bucket["mse"].append(mse)

            latencies.append(float(tel["latency_ms"]))
            fdm_disagrees.append(float(tel["fdm_disagreement"]))
            b_dist = float(tel["birrt_bridge_dist"])
            if not np.isnan(b_dist):
                bridge_dists.append(b_dist)
                t_bucket["bridge"].append(b_dist)
                g_bucket["bridge"].append(b_dist)

        results[mode] = {
            "action_l1": float(np.mean(l1_errs)),
            "action_mse": float(np.mean(mse_errs)),
            "mean_latency_ms": float(np.mean(latencies)),
            "mean_fdm_disagreement": float(np.mean(fdm_disagrees)),
            "mean_birrt_bridge_dist": float(np.mean(bridge_dists)) if bridge_dists else float("nan"),
            "by_task": {t: _summarize_bucket(task_buckets[t]) for t in sorted(task_buckets.keys())},
            "by_group": {
                g: _summarize_bucket(b)
                for g, b in group_buckets.items()
                if len(b["l1"]) > 0
            },
        }

    report = {
        "bundle_dir": str(bundle_dir),
        "step": info.get("step", 0),
        "num_eval_samples": len(eval_ds),
        "modes": results,
    }
    if out_json:
        Path(out_json).parent.mkdir(parents=True, exist_ok=True)
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline evaluation & Fast vs Bi-RRT ablation.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to saved bundle dir.")
    parser.add_argument("--data-root", type=str, default=None, help="Path to RoboDojo dataset.")
    parser.add_argument("--synthetic", action="store_true", help="Evaluate on synthetic episodes.")
    parser.add_argument("--max-samples", type=int, default=16)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--out-json", type=str, default=None)
    args = parser.parse_args()

    report = evaluate_checkpoint(
        bundle_dir=args.checkpoint,
        data_root=args.data_root,
        synthetic=args.synthetic,
        max_samples=args.max_samples,
        device_str=args.device,
        out_json=args.out_json,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
