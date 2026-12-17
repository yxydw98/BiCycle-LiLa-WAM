"""Adaptive Bidirectional RRT + Cycle Verification planner for real-time RTX 4090 inference."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from bicycle_wam.data.stats_normalizer import ActionStateNormalizer
from bicycle_wam.models import (
    BiCycleLiLaWAM,
    KVPrefixCache,
    MODE_BWD_ROLLOUT,
    MODE_FWD_JOINT,
    MODE_IDM_BRIDGE,
)


def extract_state_vector(obs: Dict[str, Any], state_dim: int = 14) -> np.ndarray:
    """Extract 14-DoF ARX X5 joint state vector from flat or nested RoboDojo obs dict."""
    if "state" in obs and isinstance(obs["state"], dict):
        st = obs["state"]
        parts = [
            np.asarray(st["left_arm_joint_states"], dtype=np.float32).reshape(-1),
            np.asarray(st["left_ee_joint_states"], dtype=np.float32).reshape(-1),
            np.asarray(st["right_arm_joint_states"], dtype=np.float32).reshape(-1),
            np.asarray(st["right_ee_joint_states"], dtype=np.float32).reshape(-1),
        ]
        vec = np.concatenate(parts, axis=0)
    elif "observation.state" in obs:
        vec = np.asarray(obs["observation.state"], dtype=np.float32).reshape(-1)
    elif "state" in obs:
        vec = np.asarray(obs["state"], dtype=np.float32).reshape(-1)
    else:
        raise KeyError("Observation dictionary missing 'state' field.")

    if vec.shape[0] < state_dim:
        vec = np.pad(vec, (0, state_dim - vec.shape[0]))
    return vec[:state_dim].copy()


def extract_camera_tensor(
    img_raw: Any,
    target_hw: Tuple[int, int],
    device: torch.device,
) -> torch.Tensor:
    """Convert decoded RGB numpy/tensor view to float [3, H, W] in [0, 1] without channel swap."""
    if torch.is_tensor(img_raw):
        t = img_raw.detach().clone().float()
        if t.ndim == 3 and t.shape[-1] in (1, 3):
            t = t.permute(2, 0, 1)
    else:
        # Explicit .copy() guarantees safety on read-only msgpack numpy views
        arr = np.asarray(img_raw).copy()
        if arr.ndim == 3 and arr.shape[-1] in (1, 3):
            t = torch.from_numpy(arr).permute(2, 0, 1).float()
        elif arr.ndim == 3 and arr.shape[0] in (1, 3):
            t = torch.from_numpy(arr).float()
        else:
            raise ValueError(f"Unsupported camera image shape: {arr.shape}")

    if t.max() > 1.0:
        t = t / 255.0
    if tuple(t.shape[-2:]) != tuple(target_hw):
        t = F.interpolate(t.unsqueeze(0), size=target_hw, mode="bilinear", align_corners=False)[0]
    return t.to(device)


@dataclass
class EpisodeMemoryBuffer:
    """Per-environment persistent episode memory (VLM KV cache, head history, GDN state, bwd tree)."""

    step_counter: int = 0
    last_hist_step: int = -999
    head_history_frames: List[torch.Tensor] = field(default_factory=list)
    head_history_timestamps: List[float] = field(default_factory=list)
    latest_images: Dict[str, torch.Tensor] = field(default_factory=dict)
    latest_state_norm: Optional[torch.Tensor] = None
    latest_instruction: str = ""
    hist_actions: Optional[torch.Tensor] = None
    gdn_states: Optional[List[Optional[torch.Tensor]]] = None
    kv_cache: KVPrefixCache = field(default_factory=KVPrefixCache)
    last_progress: float = 0.0
    stall_counter: int = 0
    cached_bwd_latents: Optional[torch.Tensor] = None
    cached_bwd_proprios: Optional[torch.Tensor] = None
    cached_bwd_goal_ref: Optional[torch.Tensor] = None

    def reset(self) -> None:
        self.step_counter = 0
        self.last_hist_step = -999
        self.head_history_frames.clear()
        self.head_history_timestamps.clear()
        self.latest_images.clear()
        self.latest_state_norm = None
        self.latest_instruction = ""
        self.hist_actions = None
        self.gdn_states = None
        self.kv_cache.reset()
        self.last_progress = 0.0
        self.stall_counter = 0
        self.cached_bwd_latents = None
        self.cached_bwd_proprios = None
        self.cached_bwd_goal_ref = None


class AdaptiveBiRRTPlanner:
    """Real-time inference planner combining Fast Latent Policy + Adaptive Cycle Bi-RRT Bridge."""

    def __init__(
        self,
        model: BiCycleLiLaWAM,
        normalizer: ActionStateNormalizer,
        device: str | torch.device = "cpu",
        control_hz: float = 25.0,
    ) -> None:
        self.model = model
        self.model.eval()
        self.normalizer = normalizer
        self.device = torch.device(device)
        self.control_hz = control_hz
        self.buffers: Dict[int, EpisodeMemoryBuffer] = {}

    def _get_buf(self, env_idx: int) -> EpisodeMemoryBuffer:
        if env_idx not in self.buffers:
            self.buffers[env_idx] = EpisodeMemoryBuffer()
        return self.buffers[env_idx]

    def reset(self, env_idx: Optional[int] = None) -> None:
        if env_idx is None:
            for buf in self.buffers.values():
                buf.reset()
            self.buffers.clear()
        elif env_idx in self.buffers:
            self.buffers[env_idx].reset()

    def update_obs(self, obs: Dict[str, Any], env_idx: int = 0) -> None:
        """Ingest one XPolicyLab / RoboDojo observation dict into env memory buffer."""
        buf = self._get_buf(env_idx)
        cfg = self.model.cfg

        vision_dict = obs.get("vision", {})
        img_hw = tuple(cfg.vision.image_size)
        vlm_hw = tuple(cfg.vlm.vlm_image_size)

        curr_imgs: Dict[str, torch.Tensor] = {}
        for cam in cfg.vision.camera_names:
            cam_entry = vision_dict.get(cam)
            if cam_entry is None:
                raise KeyError(f"Missing camera '{cam}' in obs['vision'].")
            raw_color = cam_entry["color"] if isinstance(cam_entry, dict) else cam_entry
            curr_imgs[cam] = extract_camera_tensor(raw_color, img_hw, self.device)
        buf.latest_images = curr_imgs

        # Append sparse cam_head keyframe at history_fps
        stride_steps = max(1, int(round(self.control_hz / max(0.1, cfg.vlm.history_fps))))
        if (buf.step_counter - buf.last_hist_step) >= stride_steps or not buf.head_history_frames:
            head_raw = vision_dict["cam_head"]["color"] if isinstance(vision_dict["cam_head"], dict) else vision_dict["cam_head"]
            head_vlm = extract_camera_tensor(head_raw, vlm_hw, self.device)
            buf.head_history_frames.append(head_vlm)
            buf.head_history_timestamps.append(float(buf.step_counter) / self.control_hz)
            buf.last_hist_step = buf.step_counter
            if len(buf.head_history_frames) > cfg.vlm.max_history_frames:
                buf.head_history_frames.pop(0)
                buf.head_history_timestamps.pop(0)

        state_vec = extract_state_vector(obs, state_dim=cfg.dit.state_dim)
        state_norm = self.normalizer.normalize_state(state_vec)
        buf.latest_state_norm = torch.from_numpy(state_norm).to(self.device)

        instr = obs.get("instruction", "")
        extra = obs.get("extra_info") or {}
        if not instr and isinstance(extra, dict):
            instr = extra.get("detailed_instruction", "")
        buf.latest_instruction = str(instr)

        if buf.hist_actions is None:
            buf.hist_actions = torch.zeros(
                1, cfg.dit.action_history_len, cfg.dit.action_dim, device=self.device
            )

        buf.step_counter += 1

    def update_obs_batch(self, obs_list: Sequence[Dict[str, Any]], env_idx_list: Optional[Sequence[int]] = None) -> None:
        indices = list(env_idx_list) if env_idx_list is not None else list(range(len(obs_list)))
        for env_i, obs in zip(indices, obs_list):
            self.update_obs(obs, env_idx=env_i)

    @torch.no_grad()
    def _build_backward_funnel(
        self,
        z_goal: torch.Tensor,
        c_vlm: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Expand M parallel backward trajectories of depth D from z_goal via BWD-Rollout."""
        bcfg = self.model.cfg.birrt
        m = max(1, bcfg.num_bwd_candidates)
        d = max(1, bcfg.bwd_depth)
        steps = max(2, bcfg.num_euler_steps // 2)

        curr_dst = z_goal.expand(m, -1, -1)
        c_exp = c_vlm.expand(m, -1, -1)

        all_latents: List[torch.Tensor] = [curr_dst]
        all_proprios: List[torch.Tensor] = []

        for _ in range(d):
            out = self.model.sample_flow(
                MODE_BWD_ROLLOUT,
                num_steps=steps,
                z_dst=curr_dst,
                c_vlm=c_exp,
            )
            curr_dst = out["z_prev"]
            all_latents.append(curr_dst)
            all_proprios.append(out["q_prev"])

        # Match counts: z_goal has no q_prev, duplicate earliest predicted q_prev for alignment
        q_first = all_proprios[0] if all_proprios else torch.zeros(m, self.model.cfg.dit.state_dim, device=z_goal.device)
        all_proprios.insert(0, q_first)

        bwd_latents = torch.cat(all_latents, dim=0)    # [M*(D+1), N_q, D]
        bwd_proprios = torch.cat(all_proprios, dim=0)  # [M*(D+1), state_dim]
        return bwd_latents, bwd_proprios

    @torch.no_grad()
    def predict_chunk(
        self,
        env_idx: int = 0,
        force_mode: Optional[str] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Predict next action chunk [execute_horizon, 14] and diagnostic telemetry."""
        t0 = time.perf_counter()
        buf = self._get_buf(env_idx)
        if not buf.latest_images or buf.latest_state_norm is None:
            raise RuntimeError(f"Environment {env_idx} has no observations; call update_obs() first.")

        cfg = self.model.cfg
        bcfg = cfg.birrt
        dit_dtype = self.model.dit.action_in.weight.dtype
        use_bf16 = bool(cfg.train.bf16 and self.device.type == "cuda" and torch.cuda.is_bf16_supported())
        amp_ctx = torch.amp.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=use_bf16)

        with amp_ctx:
            curr_batch = {cam: img.unsqueeze(0) for cam, img in buf.latest_images.items()}
            z_t, _ = self.model.encode_vision(curr_batch)
            z_t = z_t.to(dit_dtype)

            hist_frames = torch.stack(buf.head_history_frames, dim=0).unsqueeze(0)
            hist_ts = torch.tensor(buf.head_history_timestamps, device=self.device, dtype=torch.float32).unsqueeze(0)

            c_vlm, z_goal, progress, _ = self.model.encode_vlm(
                images_by_cam=curr_batch,
                instructions=[buf.latest_instruction],
                z_curr=z_t,
                history_frames=hist_frames,
                history_timestamps=hist_ts,
                kv_cache=buf.kv_cache,
                vlm_refresh_interval=bcfg.vlm_refresh_interval,
            )
            c_vlm = c_vlm.to(dit_dtype)
            z_goal = z_goal.to(dit_dtype)
            q_t = buf.latest_state_norm.unsqueeze(0).to(dit_dtype)
            hist_act = buf.hist_actions.to(dit_dtype)  # type: ignore[union-attr]

            prog_val = float(progress.item())
            if abs(prog_val - buf.last_progress) < bcfg.stall_progress_threshold:
                buf.stall_counter += 1
            else:
                buf.stall_counter = 0
            buf.last_progress = prog_val

            # 1. Fast default forward proposal
            fwd_out = self.model.sample_flow(
                MODE_FWD_JOINT,
                num_steps=bcfg.num_euler_steps,
                q_curr=q_t,
                z_src=z_t,
                c_vlm=c_vlm,
                z_goal=z_goal,
                hist_actions=hist_act,
                gdn_states_in=buf.gdn_states,
            )
            a_fwd = fwd_out["actions"].to(dit_dtype)
            z_near = fwd_out["z_near"].to(dit_dtype)
            gdn_next = fwd_out.get("gdn_states")

            # FDM consistency check on fast proposal
            z_fdm = self.model.forward_fdm(a_fwd, q_t, z_t)
            fdm_disagreement = float((1.0 - F.cosine_similarity(z_fdm.float(), z_near.float(), dim=-1).mean()).item())

            stalled = buf.stall_counter >= 3
            use_birrt = False
            if force_mode == "birrt":
                use_birrt = True
            elif force_mode == "fast":
                use_birrt = False
            elif bcfg.enabled and (fdm_disagreement > bcfg.adaptive_fdm_threshold or stalled):
                use_birrt = True

            chosen_action = a_fwd
            best_score = -fdm_disagreement
            birrt_bridge_dist = float("nan")
            mode_used = "fast"

            if use_birrt:
                mode_used = "birrt"
                # Refresh backward tree if absent or goal shifted significantly
                refresh_bwd = buf.cached_bwd_latents is None or buf.cached_bwd_goal_ref is None
                if not refresh_bwd and buf.cached_bwd_goal_ref is not None:
                    goal_shift = float(
                        (1.0 - F.cosine_similarity(z_goal.float(), buf.cached_bwd_goal_ref.float(), dim=-1).mean()).item()
                    )
                    refresh_bwd = goal_shift > 0.12

                if refresh_bwd:
                    bwd_lat, bwd_prop = self._build_backward_funnel(z_goal, c_vlm)
                    buf.cached_bwd_latents = bwd_lat.detach()
                    buf.cached_bwd_proprios = bwd_prop.detach()
                    buf.cached_bwd_goal_ref = z_goal.detach()

                bwd_lat = buf.cached_bwd_latents  # [N_bwd, N_q, D]
                bwd_prop = buf.cached_bwd_proprios  # [N_bwd, state_dim]
                assert bwd_lat is not None and bwd_prop is not None

                # Batched K forward candidates (include original fast sample + K-1 parallel samples)
                k = max(2, bcfg.num_fwd_candidates)
                gdn_batched = [
                    s.expand(k, -1, -1, -1).contiguous() if s is not None else None
                    for s in (buf.gdn_states or [])
                ]
                fwd_multi = self.model.sample_flow(
                    MODE_FWD_JOINT,
                    num_steps=bcfg.num_euler_steps,
                    q_curr=q_t.expand(k, -1),
                    z_src=z_t.expand(k, -1, -1),
                    c_vlm=c_vlm.expand(k, -1, -1),
                    z_goal=z_goal.expand(k, -1, -1),
                    hist_actions=hist_act.expand(k, -1, -1),
                    gdn_states_in=gdn_batched if gdn_batched else None,
                )
                cand_fwd_acts = torch.cat([a_fwd, fwd_multi["actions"][: k - 1].to(dit_dtype)], dim=0)
                cand_fwd_lats = torch.cat([z_near, fwd_multi["z_near"][: k - 1].to(dit_dtype)], dim=0)

                # Pairwise latent cosine + proprio distance between forward outcomes & backward funnel
                fwd_flat = F.normalize(cand_fwd_lats.float().mean(dim=1), dim=-1)  # [K, D]
                bwd_flat = F.normalize(bwd_lat.float().mean(dim=1), dim=-1)        # [N_bwd, D]
                lat_dist = 1.0 - torch.matmul(fwd_flat, bwd_flat.t())               # [K, N_bwd]
                prop_dist = torch.norm(q_t.float() - bwd_prop.float(), dim=-1).unsqueeze(0)  # [1, N_bwd]
                joint_dist = lat_dist + bcfg.proprio_dist_weight * prop_dist

                min_val, flat_idx = torch.min(joint_dist.reshape(-1), dim=0)
                birrt_bridge_dist = float(min_val.item())
                m_best = int((flat_idx % bwd_lat.shape[0]).item())
                z_bwd_target = bwd_lat[m_best : m_best + 1].to(dit_dtype)

                # IDM / Bridge action steering directly toward the best backward funnel node
                bridge_out = self.model.sample_flow(
                    MODE_IDM_BRIDGE,
                    num_steps=bcfg.num_euler_steps,
                    q_curr=q_t,
                    z_src=z_t,
                    z_dst=z_bwd_target,
                )
                a_bridge = bridge_out["actions"].to(dit_dtype)

                # Cycle verification re-ranking across K forward candidates + 1 IDM bridge candidate
                all_cands = torch.cat([cand_fwd_acts, a_bridge], dim=0)  # [K+1, H, A]
                n_cands = all_cands.shape[0]
                z_outcomes = self.model.forward_fdm(
                    clean_actions=all_cands,
                    q_curr=q_t.expand(n_cands, -1),
                    z_src=z_t.expand(n_cands, -1, -1),
                )
                cos_bwd = F.cosine_similarity(
                    z_outcomes.float(), z_bwd_target.expand(n_cands, -1, -1).float(), dim=-1
                ).mean(dim=-1)
                cos_goal = F.cosine_similarity(
                    z_outcomes.float(), z_goal.expand(n_cands, -1, -1).float(), dim=-1
                ).mean(dim=-1)
                scores = bcfg.cycle_score_weight * cos_bwd + bcfg.goal_dist_weight * cos_goal
                best_idx = int(torch.argmax(scores).item())
                best_score = float(scores[best_idx].item())
                chosen_action = all_cands[best_idx : best_idx + 1]
                if best_idx == n_cands - 1:
                    mode_used = "birrt_bridge"

        # Commit persistent Gated DeltaNet recurrent state + executed action history
        if gdn_next is not None:
            buf.gdn_states = [s.detach() if s is not None else None for s in gdn_next]

        exec_h = cfg.dit.execute_horizon
        exec_norm = chosen_action[:, :exec_h, :]
        l_hist = cfg.dit.action_history_len
        if exec_norm.shape[1] >= l_hist:
            buf.hist_actions = exec_norm[:, -l_hist:, :].detach().float()
        else:
            prev_h = buf.hist_actions[:, exec_norm.shape[1] :, :]  # type: ignore[index]
            buf.hist_actions = torch.cat([prev_h, exec_norm.detach().float()], dim=1)

        unnorm_chunk = self.normalizer.unnormalize_action(exec_norm[0].float().cpu().numpy())
        latency_ms = (time.perf_counter() - t0) * 1000.0
        telemetry = {
            "mode_used": mode_used,
            "fdm_disagreement": fdm_disagreement,
            "birrt_bridge_dist": birrt_bridge_dist,
            "cycle_score": best_score,
            "progress": prog_val,
            "latency_ms": latency_ms,
        }
        return unnorm_chunk, telemetry

    def predict_batch(
        self,
        env_idx_list: Sequence[int],
        force_mode: Optional[str] = None,
    ) -> Tuple[List[np.ndarray], List[Dict[str, Any]]]:
        chunks: List[np.ndarray] = []
        tels: List[Dict[str, Any]] = []
        for idx in env_idx_list:
            c, t = self.predict_chunk(env_idx=int(idx), force_mode=force_mode)
            chunks.append(c)
            tels.append(t)
        return chunks, tels
