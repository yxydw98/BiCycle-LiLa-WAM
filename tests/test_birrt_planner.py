"""Tests for AdaptiveBiRRTPlanner (Fast mode, Bi-RRT Bridge mode, adaptive trigger, multi-env)."""

import numpy as np
import torch

from bicycle_wam.config import BiCycleWAMConfig
from bicycle_wam.data import SyntheticRoboDojoDataset
from bicycle_wam.inference import AdaptiveBiRRTPlanner
from bicycle_wam.models import BiCycleLiLaWAM


def _obs_from_sample(sample, ds, cfg):
    return {
        "vision": {
            cam: {
                "color": (sample["curr_images"][cam].permute(1, 2, 0).numpy() * 255.0).astype(
                    np.uint8
                )
            }
            for cam in cfg.vision.camera_names
        },
        "state": ds.normalizer.unnormalize_action(sample["state"].numpy()),
        "instruction": sample["instruction"],
    }


def test_birrt_planner_modes_and_multi_env():
    torch.manual_seed(11)
    cfg = BiCycleWAMConfig.tiny_test_config()
    model = BiCycleLiLaWAM(cfg)
    model.drop_training_decoders()
    model.eval()

    ds = SyntheticRoboDojoDataset(cfg, num_episodes=2, episode_len=32, seed=11)
    planner = AdaptiveBiRRTPlanner(model, ds.normalizer, device="cpu")

    obs0 = _obs_from_sample(ds[0], ds, cfg)
    obs1 = _obs_from_sample(ds[5], ds, cfg)
    planner.update_obs_batch([obs0, obs1], env_idx_list=[0, 1])

    chunk_fast, tel_fast = planner.predict_chunk(env_idx=0, force_mode="fast")
    assert chunk_fast.shape == (cfg.dit.execute_horizon, cfg.dit.action_dim)
    assert tel_fast["mode_used"] == "fast"
    assert np.isfinite(chunk_fast).all()

    chunk_birrt, tel_birrt = planner.predict_chunk(env_idx=1, force_mode="birrt")
    assert chunk_birrt.shape == (cfg.dit.execute_horizon, cfg.dit.action_dim)
    assert tel_birrt["mode_used"] in ("birrt", "birrt_bridge")
    assert np.isfinite(tel_birrt["birrt_bridge_dist"])
    assert np.isfinite(chunk_birrt).all()

    # Adaptive trigger should fire when threshold is lowered below disagreement
    model.cfg.birrt.adaptive_fdm_threshold = -1.0
    _, tel_auto = planner.predict_chunk(env_idx=0, force_mode=None)
    assert tel_auto["mode_used"] in ("birrt", "birrt_bridge")

    # Reset clears environment buffers
    planner.reset(env_idx=0)
    assert planner.buffers[0].latest_state_norm is None
    assert planner.buffers[1].latest_state_norm is not None
