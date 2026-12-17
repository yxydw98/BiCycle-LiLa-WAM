"""Multi-mode, differentiable Cycle WAM, and Bi-RRT bridge closure training losses."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F

from bicycle_wam.models.bicycle_lila_wam import BiCycleLiLaWAM
from bicycle_wam.models.multiview_adapter import NearFarLatentDecoder


def sample_logit_normal_timesteps(
    batch_size: int,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
    mean: float = 0.0,
    std: float = 1.0,
) -> torch.Tensor:
    """Sample flow-matching timesteps s in (0, 1) from a logit-normal distribution."""
    u = torch.randn(batch_size, device=device, dtype=torch.float32) * std + mean
    s = torch.sigmoid(u).clamp(1e-4, 1.0 - 1e-4)
    return s.to(dtype)


def cosine_feature_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    sample_weights: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Mean per-token cosine distance (1 - cos) against stop-gradient target."""
    cos = F.cosine_similarity(pred.float(), target.float().detach(), dim=-1)  # [B, N]
    per_sample = (1.0 - cos).mean(dim=-1)  # [B]
    if sample_weights is not None:
        return (per_sample * sample_weights.float()).mean()
    return per_sample.mean()


def weighted_mse_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    sample_weights: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    err = (pred.float() - target.float().detach()).pow(2).mean(dim=tuple(range(1, pred.ndim)))
    if sample_weights is not None:
        return (err * sample_weights.float()).mean()
    return err.mean()


class BiCycleLossComputer:
    """Computes Stage 1/2/3 losses for BiCycle-LiLa-WAM."""

    def compute(
        self,
        model: BiCycleLiLaWAM,
        batch: Dict[str, object],
        stage: int = 1,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Run forward pass and compute total loss + detailed scalar metrics."""
        cfg = model.cfg
        tcfg = cfg.train
        sample_weights = batch.get("sample_weight", None)
        if sample_weights is not None and not torch.is_tensor(sample_weights):
            sample_weights = None

        # 1. Encode current vision (trainable through adapter) and target horizons (stop-grad)
        z_t, _ = model.encode_vision(batch["curr_images"])  # type: ignore[arg-type]
        with torch.no_grad():
            raw_mid = model.vision_encoder(batch["mid_images"])  # type: ignore[arg-type]
            z_mid = model.adapter(raw_mid).detach()

            raw_far = model.vision_encoder(batch["far_images"])  # type: ignore[arg-type]
            z_far = model.adapter(raw_far).detach()

            raw_event = model.vision_encoder(batch["event_images"])  # type: ignore[arg-type]
            z_event = model.adapter(raw_event).detach()

        # Optional instruction dropout to keep visual grounding resilient
        instructions = list(batch["instruction"])  # type: ignore[arg-type]
        if model.training and tcfg.instruction_dropout_prob > 0.0:
            instructions = [
                "" if torch.rand(1).item() < tcfg.instruction_dropout_prob else txt
                for txt in instructions
            ]

        # 2. Encode VLM + timestamped head memory -> conditioning, goal delta, event progress
        c_vlm, z_goal, progress, _ = model.encode_vlm(
            images_by_cam=batch["curr_images"],  # type: ignore[arg-type]
            instructions=instructions,
            z_curr=z_t,
            history_frames=batch.get("history_frames", None),  # type: ignore[arg-type]
            history_timestamps=batch.get("history_timestamps", None),  # type: ignore[arg-type]
            history_lengths=batch.get("history_lengths", None),  # type: ignore[arg-type]
        )

        # Normalize dtypes with DiT weights
        dit_dtype = model.dit.action_in.weight.dtype
        z_t_d = z_t.to(dit_dtype)
        z_mid_d = z_mid.to(dit_dtype)
        z_far_d = z_far.to(dit_dtype)
        z_event_d = z_event.to(dit_dtype)
        c_vlm_d = c_vlm.to(dit_dtype)
        z_goal_d = z_goal.to(dit_dtype)

        q_curr = batch["state"].to(dit_dtype)  # type: ignore[union-attr]
        a_curr = batch["action_curr"].to(dit_dtype)  # type: ignore[union-attr]
        a_mid = batch["action_mid"].to(dit_dtype)  # type: ignore[union-attr]
        hist_actions = batch["hist_actions"].to(dit_dtype)  # type: ignore[union-attr]
        gt_progress = batch["progress"].float()  # type: ignore[union-attr]

        bsz = a_curr.shape[0]
        device = a_curr.device

        # Goal delta & progress supervision
        l_goal = cosine_feature_loss(z_goal_d, z_event_d, sample_weights) + 0.5 * F.smooth_l1_loss(
            z_goal_d.float(), z_event_d.float()
        )
        l_prog = F.smooth_l1_loss(progress.float().squeeze(-1), gt_progress)

        # 3. Mode 0: FWD-Joint (Policy + near/far foresight)
        eps_fwd = torch.randn_like(a_curr)
        s_fwd = sample_logit_normal_timesteps(bsz, device, dit_dtype)
        s_fwd_view = s_fwd.view(bsz, 1, 1)
        x_fwd = (1.0 - s_fwd_view) * eps_fwd + s_fwd_view * a_curr
        v_star_fwd = a_curr - eps_fwd

        fwd_out = model.forward_fwd_joint(
            noisy_actions=x_fwd,
            timestep=s_fwd,
            q_curr=q_curr,
            z_src=z_t_d,
            c_vlm=c_vlm_d,
            z_goal=z_goal_d,
            hist_actions=hist_actions,
        )
        l_fm_fwd = weighted_mse_loss(fwd_out["v_action"], v_star_fwd, sample_weights)

        # Decode predicted near & far latents back to DINO patch space (training-only)
        l_ff_near = torch.zeros((), device=device)
        l_ff_far = torch.zeros((), device=device)
        if model.latent_decoder is not None:
            dec_near = model.latent_decoder.decode_near(fwd_out["z_near"], raw_mid.shape[1])
            l_ff_near = cosine_feature_loss(dec_near, raw_mid.detach(), sample_weights)

            pooled_far_target = NearFarLatentDecoder.pool_target_patches(
                raw_far.detach(), cfg.dit.far_pool_tokens
            )
            dec_far = model.latent_decoder.decode_far(fwd_out["z_far"], cfg.dit.far_pool_tokens)
            l_ff_far = cosine_feature_loss(dec_far, pooled_far_target, sample_weights)
        l_ff = l_ff_near + 0.5 * l_ff_far

        # 4. Mode 1: FDM (action-conditioned forward dynamics)
        z_fdm_pred = model.forward_fdm(clean_actions=a_curr, q_curr=q_curr, z_src=z_t_d)
        l_fdm = cosine_feature_loss(z_fdm_pred, z_mid_d, sample_weights) + 0.5 * F.smooth_l1_loss(
            z_fdm_pred.float(), z_mid_d.float()
        )

        # 5. Mode 2: IDM / Bridge (paired inverse dynamics)
        eps_idm = torch.randn_like(a_curr)
        s_idm = sample_logit_normal_timesteps(bsz, device, dit_dtype)
        s_idm_view = s_idm.view(bsz, 1, 1)
        x_idm = (1.0 - s_idm_view) * eps_idm + s_idm_view * a_curr
        v_idm_pred = model.forward_idm(
            noisy_actions=x_idm,
            timestep=s_idm,
            q_src=q_curr,
            z_src=z_t_d,
            z_dst=z_mid_d,
        )
        l_idm = weighted_mse_loss(v_idm_pred, a_curr - eps_idm, sample_weights)

        # 6. Mode 3: BWD-Rollout (predecessor generator from z_mid -> (a_curr, z_t, q_curr))
        eps_bwd = torch.randn_like(a_curr)
        s_bwd = sample_logit_normal_timesteps(bsz, device, dit_dtype)
        s_bwd_view = s_bwd.view(bsz, 1, 1)
        x_bwd = (1.0 - s_bwd_view) * eps_bwd + s_bwd_view * a_curr
        bwd_out = model.forward_bwd_rollout(
            noisy_actions=x_bwd,
            timestep=s_bwd,
            z_dst=z_mid_d,
            c_vlm=c_vlm_d,
        )
        l_bwd_act = weighted_mse_loss(bwd_out["v_action"], a_curr - eps_bwd, sample_weights)
        l_bwd_lat = cosine_feature_loss(bwd_out["z_prev"], z_t_d.detach(), sample_weights)
        l_bwd_prop = F.smooth_l1_loss(bwd_out["q_prev"].float(), q_curr.float().detach())
        l_bwd = l_bwd_act + tcfg.lambda_ff * l_bwd_lat + tcfg.lambda_bwd_proprio * l_bwd_prop

        rho_j, rho_f, rho_i, rho_b = tcfg.mode_probs
        total = (
            rho_j * (l_fm_fwd + tcfg.lambda_ff * l_ff)
            + rho_f * l_fdm
            + rho_i * l_idm
            + rho_b * l_bwd
            + tcfg.lambda_goal * l_goal
            + tcfg.lambda_prog * l_prog
        )

        # 7. Stage 2/3: Differentiable Cycle Consistency & Bi-RRT Midpoint Bridge Closure
        l_cycle = torch.zeros((), device=device)
        l_birrt = torch.zeros((), device=device)
        l_meet = torch.zeros((), device=device)
        l_bridge = torch.zeros((), device=device)

        if stage >= 2 and tcfg.lambda_cycle > 0.0:
            a_hat = model.differentiable_one_step_idm(
                z_src=z_t_d, z_dst=z_mid_d, q_src=q_curr, sigma_max=tcfg.sigma_max
            )
            z_cycle = model.forward_fdm(clean_actions=a_hat, q_curr=q_curr, z_src=z_t_d)
            l_cycle = cosine_feature_loss(z_cycle, z_mid_d, sample_weights) + 0.5 * F.smooth_l1_loss(
                z_cycle.float(), z_mid_d.float()
            )
            total = total + tcfg.lambda_cycle * l_cycle

        if stage >= 2 and tcfg.lambda_birrt > 0.0:
            # Backward rollout from z_far -> predicted midpoint ẑ^-_mid
            eps_far = torch.randn_like(a_mid)
            s_far = sample_logit_normal_timesteps(bsz, device, dit_dtype)
            x_far = (1.0 - s_far.view(bsz, 1, 1)) * eps_far + s_far.view(bsz, 1, 1) * a_mid
            bwd_far_out = model.forward_bwd_rollout(
                noisy_actions=x_far,
                timestep=s_far,
                z_dst=z_far_d,
                c_vlm=c_vlm_d,
            )
            z_mid_bwd = bwd_far_out["z_prev"]

            # Forward near prediction ẑ^+_mid should meet backward waypoint ẑ^-_mid
            l_meet = cosine_feature_loss(fwd_out["z_near"], z_mid_bwd, sample_weights)

            # Train IDM/Bridge to steer from z_t to *predicted* backward waypoint sg(ẑ^-_mid)
            eps_br = torch.randn_like(a_curr)
            s_br = sample_logit_normal_timesteps(bsz, device, dit_dtype)
            x_br = (1.0 - s_br.view(bsz, 1, 1)) * eps_br + s_br.view(bsz, 1, 1) * a_curr
            v_br = model.forward_idm(
                noisy_actions=x_br,
                timestep=s_br,
                q_src=q_curr,
                z_src=z_t_d,
                z_dst=z_mid_bwd.detach(),
            )
            l_bridge = weighted_mse_loss(v_br, a_curr - eps_br, sample_weights)
            l_birrt = l_meet + l_bridge
            total = total + tcfg.lambda_birrt * l_birrt

        metrics = {
            "loss_total": float(total.detach().item()),
            "loss_fm_fwd": float(l_fm_fwd.detach().item()),
            "loss_ff": float(l_ff.detach().item()),
            "loss_fdm": float(l_fdm.detach().item()),
            "loss_idm": float(l_idm.detach().item()),
            "loss_bwd": float(l_bwd.detach().item()),
            "loss_goal": float(l_goal.detach().item()),
            "loss_prog": float(l_prog.detach().item()),
            "loss_cycle": float(l_cycle.detach().item()),
            "loss_birrt": float(l_birrt.detach().item()),
            "loss_meet": float(l_meet.detach().item()),
            "loss_bridge": float(l_bridge.detach().item()),
        }
        return total, metrics
