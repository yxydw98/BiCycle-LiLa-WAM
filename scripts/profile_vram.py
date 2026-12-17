"""Profile training peak VRAM, throughput, and inference latency to select Colab GPU tier."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import torch
from torch.utils.data import DataLoader

from bicycle_wam.config import BiCycleWAMConfig
from bicycle_wam.data import SyntheticRoboDojoDataset, collate_robodojo_batch
from bicycle_wam.inference import AdaptiveBiRRTPlanner
from bicycle_wam.models import BiCycleLiLaWAM
from bicycle_wam.training.losses import BiCycleLossComputer
from bicycle_wam.training.train import move_batch_to_device


def _recommend_gpu(peak_gb_map: Dict[int, float]) -> str:
    bs16 = peak_gb_map.get(16)
    bs4 = peak_gb_map.get(4)
    if bs16 is not None and bs16 < 35.0:
        return "A100 40GB (fast Stage 1-3 at micro_batch=16) or A100 80GB (micro_batch=48)"
    if bs4 is not None and bs4 < 21.5:
        return "L4 24GB works with 4-bit VLM + grad_checkpointing (micro_batch=4); A100 40GB+ recommended for speed"
    return "A100 40GB / 80GB recommended (enable load_in_4bit=true and grad_checkpointing=true for L4 24GB)"


def profile(
    cfg: BiCycleWAMConfig,
    batch_sizes: List[int],
    stage: int,
    device: torch.device,
) -> Dict[str, Any]:
    cfg.train.stage = stage
    model = BiCycleLiLaWAM(cfg).to(device)
    model.configure_stage(stage)
    loss_fn = BiCycleLossComputer()
    use_bf16 = bool(cfg.train.bf16 and device.type == "cuda" and torch.cuda.is_bf16_supported())
    amp_ctx = torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16)

    train_results: Dict[int, Dict[str, Any]] = {}
    peak_gb_map: Dict[int, float] = {}
    last_ok_batch: Optional[Dict[str, Any]] = None

    for bs in batch_sizes:
        ds = SyntheticRoboDojoDataset(cfg, num_episodes=4, episode_len=max(24, cfg.dit.far_delta + 8))
        loader = DataLoader(ds, batch_size=bs, shuffle=False, collate_fn=collate_robodojo_batch)
        batch = move_batch_to_device(next(iter(loader)), device)

        optimizer = torch.optim.AdamW(model.parameter_groups(), lr=1e-4)
        model.train()

        try:
            if device.type == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)

            # Warmup step so bs=2 is not penalized by first-step CUDA compilation
            optimizer.zero_grad(set_to_none=True)
            with amp_ctx:
                warmup_loss, _ = loss_fn.compute(model, batch, stage=stage)
            warmup_loss.backward()
            optimizer.step()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)

            t0 = time.perf_counter()
            for _ in range(2):
                optimizer.zero_grad(set_to_none=True)
                with amp_ctx:
                    loss, _ = loss_fn.compute(model, batch, stage=stage)
                loss.backward()
                optimizer.step()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            elapsed_ms = ((time.perf_counter() - t0) / 2.0) * 1000.0
            peak_gb = (
                float(torch.cuda.max_memory_allocated(device) / (1024.0 ** 3))
                if device.type == "cuda"
                else 0.0
            )
            train_results[bs] = {"peak_vram_gb": peak_gb, "step_ms": elapsed_ms, "oom": False}
            peak_gb_map[bs] = peak_gb
            last_ok_batch = batch
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower():
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                train_results[bs] = {"peak_vram_gb": float("inf"), "step_ms": float("nan"), "oom": True}
            else:
                raise

    # Per-component timing breakdown on the largest non-OOM batch
    timing_breakdown_ms: Dict[str, float] = {}
    if last_ok_batch is not None:
        model.train()
        opt_bd = torch.optim.AdamW(model.parameter_groups(), lr=1e-4)
        opt_bd.zero_grad(set_to_none=True)

        def _sync() -> None:
            if device.type == "cuda":
                torch.cuda.synchronize(device)

        with amp_ctx:
            _sync()
            t_vis0 = time.perf_counter()
            z_tmp, _ = model.encode_vision(last_ok_batch["curr_images"])
            with torch.no_grad():
                _ = model.adapter(model.vision_encoder(last_ok_batch["mid_images"])).detach()
                _ = model.adapter(model.vision_encoder(last_ok_batch["far_images"])).detach()
                _ = model.adapter(model.vision_encoder(last_ok_batch["event_images"])).detach()
            _sync()
            vision_ms = (time.perf_counter() - t_vis0) * 1000.0

            t_vlm0 = time.perf_counter()
            _ = model.encode_vlm(
                images_by_cam=last_ok_batch["curr_images"],
                instructions=list(last_ok_batch["instruction"]),
                z_curr=z_tmp,
                history_frames=last_ok_batch.get("history_frames"),
                history_timestamps=last_ok_batch.get("history_timestamps"),
            )
            _sync()
            vlm_ms = (time.perf_counter() - t_vlm0) * 1000.0

            del z_tmp
            opt_bd.zero_grad(set_to_none=True)
            _sync()
            t_fwd0 = time.perf_counter()
            bd_loss, _ = loss_fn.compute(model, last_ok_batch, stage=stage)
            _sync()
            total_fwd_ms = (time.perf_counter() - t_fwd0) * 1000.0

        t_bwd0 = time.perf_counter()
        bd_loss.backward()
        _sync()
        backward_ms = (time.perf_counter() - t_bwd0) * 1000.0
        opt_bd.zero_grad(set_to_none=True)

        timing_breakdown_ms = {
            "batch_size": int(last_ok_batch["state"].shape[0]),
            "vision_ms": vision_ms,
            "vlm_ms": vlm_ms,
            "dit_and_loss_ms": max(0.0, total_fwd_ms - vision_ms - vlm_ms),
            "backward_ms": backward_ms,
        }

    # Inference latency profile (Fast vs Bi-RRT Bridge)
    model.eval()
    ds_inf = SyntheticRoboDojoDataset(cfg, num_episodes=1, episode_len=40)
    planner = AdaptiveBiRRTPlanner(model, ds_inf.normalizer, device=device)
    sample = ds_inf[0]
    obs = {
        "vision": {
            cam: {"color": (sample["curr_images"][cam].permute(1, 2, 0).numpy() * 255).astype("uint8")}
            for cam in cfg.vision.camera_names
        },
        "state": ds_inf.normalizer.unnormalize_action(sample["state"].numpy()),
        "instruction": sample["instruction"],
    }
    planner.update_obs(obs, env_idx=0)
    _, tel_fast = planner.predict_chunk(env_idx=0, force_mode="fast")
    _, tel_birrt = planner.predict_chunk(env_idx=0, force_mode="birrt")

    summary = {
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "vision_backbone": model.vision_encoder.backbone_id_loaded,
        "vlm_is_stub": model.vlm_encoder.is_stub,
        "vlm_lora_trainable": any(
            p.requires_grad for p in model.vlm_encoder.vlm_lora_parameters()
        ),
        "trainable_params_m": sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6,
        "total_params_m": sum(p.numel() for p in model.parameters()) / 1e6,
        "train_profiles": train_results,
        "timing_breakdown_ms": timing_breakdown_ms,
        "inference_fast_ms": tel_fast["latency_ms"],
        "inference_birrt_ms": tel_birrt["latency_ms"],
        "recommendation": _recommend_gpu(peak_gb_map),
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Profile BiCycle-LiLa-WAM VRAM and latency")
    parser.add_argument("--config", type=str, default=None, help="YAML config path.")
    parser.add_argument("--cpu-smoke", action="store_true", help="Run tiny stub smoke profile on CPU.")
    parser.add_argument("--stage", type=int, default=2, help="Training stage to profile (1 or 2).")
    parser.add_argument(
        "--batch-sizes",
        type=int,
        nargs="+",
        default=[2, 4, 8, 16],
        help="Micro-batch sizes to benchmark.",
    )
    parser.add_argument("--out-json", type=str, default=None, help="Optional path to save profile JSON.")
    args = parser.parse_args()

    if args.cpu_smoke:
        cfg = BiCycleWAMConfig.tiny_test_config()
        device = torch.device("cpu")
        batch_sizes = [2]
    else:
        cfg = (
            BiCycleWAMConfig.from_yaml(args.config)
            if args.config
            else BiCycleWAMConfig.from_yaml("configs/stage1_subset8_a100_40gb.yaml")
        )
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        batch_sizes = args.batch_sizes

    summary = profile(cfg, batch_sizes=batch_sizes, stage=args.stage, device=device)
    print(json.dumps(summary, indent=2))
    if args.out_json:
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
