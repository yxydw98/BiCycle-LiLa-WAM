"""Three-stage training script for BiCycle-LiLa-WAM with Drive sync & resume/init_from support."""

from __future__ import annotations

import argparse
import json
import logging
import math
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from bicycle_wam.config import BiCycleWAMConfig
from bicycle_wam.data import (
    ActionStateNormalizer,
    RoboDojoDataset,
    SyntheticRoboDojoDataset,
    collate_robodojo_batch,
)
from bicycle_wam.models import BiCycleLiLaWAM, MODE_FWD_JOINT, MODE_IDM_BRIDGE, MODE_BWD_ROLLOUT
from bicycle_wam.training.losses import BiCycleLossComputer

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s %(message)s")
logger = logging.getLogger("bicycle_wam.train")


def move_batch_to_device(batch: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in batch.items():
        if isinstance(v, dict):
            out[k] = {sub_k: sub_v.to(device, non_blocking=True) for sub_k, sub_v in v.items()}
        elif torch.is_tensor(v):
            out[k] = v.to(device, non_blocking=True)
        else:
            out[k] = v
    return out


def build_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    warmup_steps: int,
    total_steps: int,
    min_lr_ratio: float = 0.05,
) -> torch.optim.lr_scheduler.LambdaLR:
    def _lr_lambda(step: int) -> float:
        if step < max(1, warmup_steps):
            return float(step + 1) / float(max(1, warmup_steps))
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        progress = min(max(progress, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)


def _build_stratified_val_subset(val_ds: Any, max_samples: int) -> Any:
    """Build a task-balanced evenly spaced validation Subset capped at max_samples."""
    if max_samples <= 0:
        return Subset(val_ds, [])
    n_total = len(val_ds)
    if n_total <= max_samples:
        return val_ds

    if hasattr(val_ds, "episodes") and hasattr(val_ds, "index_map"):
        by_task: Dict[str, List[int]] = {}
        for ds_idx, (ep_idx, _) in enumerate(val_ds.index_map):
            task_name = str(val_ds.episodes[ep_idx].get("task_name", "unknown"))
            by_task.setdefault(task_name, []).append(ds_idx)

        task_names = sorted(by_task.keys())
        if task_names:
            quotas: Dict[str, int] = {t: 0 for t in task_names}
            remaining = min(max_samples, n_total)
            active = list(task_names)
            while remaining > 0 and active:
                base = max(1, remaining // len(active))
                next_active: List[str] = []
                for t in active:
                    if remaining <= 0:
                        break
                    avail = len(by_task[t]) - quotas[t]
                    take = min(avail, base, remaining)
                    quotas[t] += take
                    remaining -= take
                    if len(by_task[t]) > quotas[t]:
                        next_active.append(t)
                active = next_active

            selected: List[int] = []
            for t in task_names:
                q = quotas[t]
                if q <= 0:
                    continue
                idxs = by_task[t]
                if q >= len(idxs):
                    selected.extend(idxs)
                else:
                    positions = np.linspace(0, len(idxs) - 1, q, dtype=int).tolist()
                    used_pos = set()
                    for p in positions:
                        while p in used_pos and p + 1 < len(idxs):
                            p += 1
                        used_pos.add(p)
                        selected.append(idxs[p])
            return Subset(val_ds, sorted(selected))

    idxs = np.linspace(0, n_total - 1, max_samples, dtype=int).tolist()
    return Subset(val_ds, idxs)


@torch.no_grad()
def evaluate_validation(
    model: BiCycleLiLaWAM,
    val_loader: DataLoader,
    device: torch.device,
    use_bf16: bool = False,
    max_batches: int = 4,
) -> Dict[str, float]:
    model.eval()
    l1_fwd_list, fdm_cos_list, idm_l1_list, cycle_cos_list, meet_cos_list = [], [], [], [], []
    amp_ctx = torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16)

    for b_idx, raw_batch in enumerate(val_loader):
        if b_idx >= max_batches:
            break
        batch = move_batch_to_device(raw_batch, device)
        with amp_ctx:
            z_t, _ = model.encode_vision(batch["curr_images"])
            z_mid, _ = model.encode_vision(batch["mid_images"])
            z_far, _ = model.encode_vision(batch["far_images"])
            c_vlm, z_goal, _, _ = model.encode_vlm(
                images_by_cam=batch["curr_images"],
                instructions=batch["instruction"],
                z_curr=z_t,
                history_frames=batch["history_frames"],
                history_timestamps=batch["history_timestamps"],
                history_lengths=batch.get("history_lengths", None),
            )
            dit_dtype = model.dit.action_in.weight.dtype
            q_curr = batch["state"].to(dit_dtype)
            a_curr = batch["action_curr"].to(dit_dtype)
            hist_act = batch["hist_actions"].to(dit_dtype)

            # 1. Forward policy sampling
            fwd_sample = model.sample_flow(
                MODE_FWD_JOINT,
                num_steps=min(6, model.cfg.birrt.num_euler_steps),
                q_curr=q_curr,
                z_src=z_t.to(dit_dtype),
                c_vlm=c_vlm.to(dit_dtype),
                z_goal=z_goal.to(dit_dtype),
                hist_actions=hist_act,
            )
            l1_fwd_list.append(float(F.l1_loss(fwd_sample["actions"].float(), a_curr.float()).item()))

            # 2. FDM accuracy
            z_fdm = model.forward_fdm(a_curr, q_curr, z_t.to(dit_dtype))
            fdm_cos = F.cosine_similarity(z_fdm.float(), z_mid.float(), dim=-1).mean()
            fdm_cos_list.append(float(fdm_cos.item()))

            # 3. IDM accuracy
            idm_sample = model.sample_flow(
                MODE_IDM_BRIDGE,
                num_steps=min(6, model.cfg.birrt.num_euler_steps),
                q_curr=q_curr,
                z_src=z_t.to(dit_dtype),
                z_dst=z_mid.to(dit_dtype),
            )
            idm_l1_list.append(float(F.l1_loss(idm_sample["actions"].float(), a_curr.float()).item()))

            # 4. Cycle consistency (IDM -> FDM)
            z_cyc = model.forward_fdm(idm_sample["actions"].to(dit_dtype), q_curr, z_t.to(dit_dtype))
            cyc_cos = F.cosine_similarity(z_cyc.float(), z_mid.float(), dim=-1).mean()
            cycle_cos_list.append(float(cyc_cos.item()))

            # 5. Bi-RRT midpoint meeting cosine
            bwd_sample = model.sample_flow(
                MODE_BWD_ROLLOUT,
                num_steps=min(6, model.cfg.birrt.num_euler_steps),
                z_dst=z_far.to(dit_dtype),
                c_vlm=c_vlm.to(dit_dtype),
            )
            meet_cos = F.cosine_similarity(
                fwd_sample["z_near"].float(), bwd_sample["z_prev"].float(), dim=-1
            ).mean()
            meet_cos_list.append(float(meet_cos.item()))

    model.train()
    if model.cfg.vision.freeze:
        model.vision_encoder.backbone.eval()

    def _mean(xs):
        return float(sum(xs) / max(1, len(xs)))

    return {
        "val_action_l1": _mean(l1_fwd_list),
        "val_fdm_cos": _mean(fdm_cos_list),
        "val_idm_l1": _mean(idm_l1_list),
        "val_cycle_cos": _mean(cycle_cos_list),
        "val_birrt_meet_cos": _mean(meet_cos_list),
    }


def _append_jsonl(path: Path, record: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def _sync_to_drive(src_dir: Path, drive_backup_dir: Optional[str | Path]) -> None:
    if not drive_backup_dir:
        return
    dst = Path(drive_backup_dir) / src_dir.name
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src_dir, dst, dirs_exist_ok=True)
    logger.info("Synced checkpoint bundle -> %s", dst)


def run_training(
    cfg: BiCycleWAMConfig,
    output_dir: str | Path,
    data_root: Optional[str | Path] = None,
    resume_dir: Optional[str | Path] = None,
    init_from_dir: Optional[str | Path] = None,
    drive_backup_dir: Optional[str | Path] = None,
    synthetic: bool = False,
    device_str: Optional[str] = None,
) -> Dict[str, Any]:
    if resume_dir and init_from_dir:
        raise ValueError("--resume and --init-from are mutually exclusive.")

    torch.manual_seed(cfg.train.seed)
    device = torch.device(device_str or ("cuda" if torch.cuda.is_available() else "cpu"))
    use_bf16 = bool(cfg.train.bf16 and device.type == "cuda" and torch.cuda.is_bf16_supported())

    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    metrics_local_path = out_root / "metrics.jsonl"
    metrics_drive_path = (Path(drive_backup_dir) / "metrics.jsonl") if drive_backup_dir else None

    # 1. Initialize or load model
    start_step = 0
    loaded_stats: Optional[Dict[str, Any]] = None
    trainer_state: Optional[Dict[str, Any]] = None

    if resume_dir:
        model, info = BiCycleLiLaWAM.load_bundle(
            resume_dir, device=device, init_only=False, override_cfg=cfg
        )
        start_step = int(info["step"])
        loaded_stats = info.get("stats")
        trainer_state = info.get("trainer_state")
        logger.info("Resuming Stage %d from %s at step %d", cfg.train.stage, resume_dir, start_step)
    elif init_from_dir:
        model, info = BiCycleLiLaWAM.load_bundle(
            init_from_dir, device=device, init_only=True, override_cfg=cfg
        )
        loaded_stats = info.get("stats")
        logger.info(
            "Initialized Stage %d weights from %s (source step %s)",
            cfg.train.stage,
            init_from_dir,
            info.get("step", 0),
        )
    else:
        model = BiCycleLiLaWAM(cfg).to(device)

    model.configure_stage(cfg.train.stage)

    # 2. Datasets & Normalizer
    saved_norm = ActionStateNormalizer.from_dict(loaded_stats) if loaded_stats else None
    if synthetic or data_root is None:
        train_ds = SyntheticRoboDojoDataset(cfg, num_episodes=10, episode_len=48, seed=cfg.train.seed)
        val_ds = SyntheticRoboDojoDataset(cfg, num_episodes=4, episode_len=48, seed=cfg.train.seed + 1)
        if saved_norm is not None:
            train_ds.normalizer = saved_norm
            val_ds.normalizer = saved_norm
        else:
            val_ds.normalizer = train_ds.normalizer
    else:
        train_ds = RoboDojoDataset(
            cfg, data_root=data_root, normalizer=saved_norm, split="train", seed=cfg.train.seed
        )
        val_ds = RoboDojoDataset(
            cfg, data_root=data_root, normalizer=train_ds.normalizer, split="val", seed=cfg.train.seed
        )

    normalizer = train_ds.normalizer
    use_workers = cfg.train.num_workers > 0 and not (synthetic or data_root is None)
    num_workers = cfg.train.num_workers if use_workers else 0
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.train.micro_batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(num_workers > 0),
        collate_fn=collate_robodojo_batch,
        drop_last=len(train_ds) >= cfg.train.micro_batch_size,
    )
    val_eval_samples = max(cfg.train.micro_batch_size * 4, 64)
    val_subset = _build_stratified_val_subset(val_ds, max_samples=val_eval_samples)
    val_max_batches = max(4, math.ceil(len(val_subset) / max(1, cfg.train.micro_batch_size)))
    val_loader = DataLoader(
        val_subset,
        batch_size=cfg.train.micro_batch_size,
        shuffle=False,
        num_workers=min(2, num_workers),
        pin_memory=(device.type == "cuda"),
        persistent_workers=False,
        collate_fn=collate_robodojo_batch,
    )

    # 3. Optimizer & Scheduler
    param_groups = model.parameter_groups()
    for grp in param_groups:
        n_p = sum(p.numel() for p in grp["params"])
        logger.info(
            "Optimizer group '%s': %.2fM trainable params (lr=%.2e)",
            grp.get("name", "unnamed"),
            n_p / 1e6,
            float(grp.get("lr", 0.0)),
        )
    optimizer = torch.optim.AdamW(
        param_groups,
        weight_decay=cfg.train.weight_decay,
        betas=(0.9, 0.99),
    )
    scheduler = build_cosine_scheduler(
        optimizer,
        warmup_steps=cfg.train.warmup_steps,
        total_steps=cfg.train.total_steps,
        min_lr_ratio=cfg.train.min_lr_ratio,
    )
    if trainer_state:
        if trainer_state.get("optimizer") is not None:
            optimizer.load_state_dict(trainer_state["optimizer"])
        if trainer_state.get("scheduler") is not None:
            scheduler.load_state_dict(trainer_state["scheduler"])

    loss_fn = BiCycleLossComputer()
    amp_ctx = torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16)

    # 4. Training loop (step-driven for exact budget & stage control)
    model.train()
    if cfg.vision.freeze:
        model.vision_encoder.backbone.eval()
    optimizer.zero_grad(set_to_none=True)
    data_iter = iter(train_loader)
    step = start_step
    last_metrics: Dict[str, float] = {}
    window_metrics: Dict[str, float] = {}
    window_steps = 0
    val_metrics: Dict[str, float] = {}
    t_start = time.time()

    while step < cfg.train.total_steps:
        accum_metrics: Dict[str, float] = {}
        nan_detected = False

        for _ in range(cfg.train.grad_accum_steps):
            try:
                raw_batch = next(data_iter)
            except StopIteration:
                data_iter = iter(train_loader)
                raw_batch = next(data_iter)

            batch = move_batch_to_device(raw_batch, device)
            with amp_ctx:
                loss, step_m = loss_fn.compute(model, batch, stage=cfg.train.stage)
                scaled_loss = loss / float(cfg.train.grad_accum_steps)

            if not torch.isfinite(scaled_loss):
                logger.warning("Non-finite loss at step %d; skipping optimizer update.", step)
                nan_detected = True
                optimizer.zero_grad(set_to_none=True)
                break

            scaled_loss.backward()
            for mk, mv in step_m.items():
                accum_metrics[mk] = accum_metrics.get(mk, 0.0) + mv / float(cfg.train.grad_accum_steps)

        if nan_detected:
            step += 1
            continue

        trainable_params = [p for grp in param_groups for p in grp["params"]]
        torch.nn.utils.clip_grad_norm_(trainable_params, cfg.train.max_grad_norm)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        step += 1
        for mk, mv in accum_metrics.items():
            window_metrics[mk] = window_metrics.get(mk, 0.0) + mv
        window_steps += 1
        last_metrics = accum_metrics

        if step % cfg.train.log_every_steps == 0 or step == cfg.train.total_steps:
            avg_metrics = {
                mk: mv / float(max(1, window_steps)) for mk, mv in window_metrics.items()
            }
            last_metrics = avg_metrics
            window_metrics.clear()
            window_steps = 0
            elapsed = time.time() - t_start
            logger.info(
                "[Stage %d] step=%d/%d loss=%.4f (fwd=%.4f fdm=%.4f idm=%.4f cyc=%.4f birrt=%.4f) %.1fs",
                cfg.train.stage,
                step,
                cfg.train.total_steps,
                avg_metrics.get("loss_total", 0.0),
                avg_metrics.get("loss_fm_fwd", 0.0),
                avg_metrics.get("loss_fdm", 0.0),
                avg_metrics.get("loss_idm", 0.0),
                avg_metrics.get("loss_cycle", 0.0),
                avg_metrics.get("loss_birrt", 0.0),
                elapsed,
            )
            train_rec = {
                "type": "train",
                "stage": cfg.train.stage,
                "step": step,
                "elapsed_s": elapsed,
                **avg_metrics,
            }
            _append_jsonl(metrics_local_path, train_rec)
            if metrics_drive_path is not None:
                _append_jsonl(metrics_drive_path, train_rec)

        if step % cfg.train.eval_every_steps == 0 or step == cfg.train.total_steps:
            val_metrics = evaluate_validation(
                model,
                val_loader,
                device=device,
                use_bf16=use_bf16,
                max_batches=val_max_batches,
            )
            logger.info("Validation @ step %d: %s", step, val_metrics)
            val_rec = {
                "type": "val",
                "stage": cfg.train.stage,
                "step": step,
                "elapsed_s": time.time() - t_start,
                **val_metrics,
            }
            _append_jsonl(metrics_local_path, val_rec)
            if metrics_drive_path is not None:
                _append_jsonl(metrics_drive_path, val_rec)

        if step % cfg.train.save_every_steps == 0 or step == cfg.train.total_steps:
            ckpt_dir = out_root / f"step_{step:06d}"
            model.save_bundle(
                ckpt_dir,
                stats_dict=normalizer.to_dict(),
                optimizer=None,
                scheduler=None,
                step=step,
                extra_meta={"train_metrics": last_metrics, "val_metrics": val_metrics},
            )
            latest_dir = out_root / "latest"
            model.save_bundle(
                latest_dir,
                stats_dict=normalizer.to_dict(),
                optimizer=optimizer,
                scheduler=scheduler,
                step=step,
                extra_meta={"train_metrics": last_metrics, "val_metrics": val_metrics},
            )
            _sync_to_drive(latest_dir, drive_backup_dir)

    summary = {
        "final_step": step,
        "stage": cfg.train.stage,
        "train_metrics": last_metrics,
        "val_metrics": val_metrics,
        "checkpoint_dir": str(out_root / "latest"),
    }
    with (out_root / "train_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    if drive_backup_dir:
        drv_sum = Path(drive_backup_dir) / "train_summary.json"
        drv_sum.parent.mkdir(parents=True, exist_ok=True)
        with drv_sum.open("w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train BiCycle-LiLa-WAM")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config file.")
    parser.add_argument("--data-root", type=str, default=None, help="Path to RoboDojo dataset.")
    parser.add_argument("--output-dir", type=str, default="outputs/run", help="Checkpoint directory.")
    parser.add_argument("--resume", type=str, default=None, help="Resume bundle dir (with optimizer state).")
    parser.add_argument("--init-from", type=str, default=None, help="Stage switch bundle dir (weights only).")
    parser.add_argument("--drive-backup-dir", type=str, default=None, help="Google Drive backup folder.")
    parser.add_argument("--max-steps", type=int, default=None, help="Override train.total_steps.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override train.micro_batch_size.")
    parser.add_argument("--synthetic", action="store_true", help="Run on SyntheticRoboDojoDataset.")
    parser.add_argument("--device", type=str, default=None, help="Target device (cuda / cpu).")
    args = parser.parse_args()

    cfg = BiCycleWAMConfig.from_yaml(args.config)
    if args.max_steps is not None:
        cfg.train.total_steps = int(args.max_steps)
    if args.batch_size is not None:
        cfg.train.micro_batch_size = int(args.batch_size)

    run_training(
        cfg=cfg,
        output_dir=args.output_dir,
        data_root=args.data_root,
        resume_dir=args.resume,
        init_from_dir=args.init_from,
        drive_backup_dir=args.drive_backup_dir,
        synthetic=args.synthetic,
        device_str=args.device,
    )


if __name__ == "__main__":
    main()
