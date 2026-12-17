"""Unified 4-mode BiCycle-DiT backbone with AdaLN-Zero and interleaved Gated DeltaNet."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from bicycle_wam.config import DiTConfig
from bicycle_wam.models.gated_deltanet import GatedDeltaNetAttention

MODE_FWD_JOINT = 0
MODE_FDM = 1
MODE_IDM_BRIDGE = 2
MODE_BWD_ROLLOUT = 3

# Token role IDs for segment/role embeddings
ROLE_MODE = 0
ROLE_ACTION = 1
ROLE_STATE = 2
ROLE_HIST_ACTION = 3
ROLE_VLM_COND = 4
ROLE_GOAL_LATENT = 5
ROLE_SRC_LATENT = 6
ROLE_DST_LATENT = 7
ROLE_NEAR_QUERY = 8
ROLE_FAR_QUERY = 9
ROLE_PREV_QUERY = 10
NUM_ROLES = 11


def sinusoidal_timestep_embedding(timesteps: torch.Tensor, dim: int) -> torch.Tensor:
    """Create sinusoidal flow-matching timestep embedding of shape [B, dim]."""
    half = dim // 2
    freqs = torch.exp(
        -math.log(10000.0) * torch.arange(half, device=timesteps.device, dtype=torch.float32) / max(1, half)
    )
    args = timesteps.float().unsqueeze(-1) * freqs.unsqueeze(0)
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2 == 1:
        emb = F.pad(emb, (0, 1))
    return emb


def _modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class BiCycleDiTBlock(nn.Module):
    """Single DiT block with AdaLN-Zero modulation and either Softmax or Gated DeltaNet attention."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        use_gdn: bool = False,
    ) -> None:
        super().__init__()
        self.use_gdn = use_gdn
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        if use_gdn:
            self.attn: nn.Module = GatedDeltaNetAttention(dim=dim, num_heads=num_heads, dropout=dropout)
        else:
            self.attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)

        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(approximate="tanh"),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim),
            nn.Dropout(dropout),
        )
        self.adaLN = nn.Sequential(
            nn.SiLU(),
            nn.Linear(dim, 6 * dim, bias=True),
        )
        nn.init.zeros_(self.adaLN[-1].weight)
        nn.init.zeros_(self.adaLN[-1].bias)
        with torch.no_grad():
            # Non-zero initial residual gates ensure cross-token attention and Cycle gradients flow at step 0
            self.adaLN[-1].bias[2 * dim : 3 * dim].fill_(0.5)
            self.adaLN[-1].bias[5 * dim : 6 * dim].fill_(0.5)

    def forward(
        self,
        x: torch.Tensor,
        cond_t: torch.Tensor,
        gdn_state: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN(cond_t).chunk(6, dim=-1)

        h = _modulate(self.norm1(x), shift_msa, scale_msa)
        new_state: Optional[torch.Tensor] = None
        if self.use_gdn:
            attn_out, new_state = self.attn(h, state_in=gdn_state)
        else:
            attn_out, _ = self.attn(h, h, h, need_weights=False)

        x = x + gate_msa.unsqueeze(1) * attn_out
        x = x + gate_mlp.unsqueeze(1) * self.mlp(_modulate(self.norm2(x), shift_mlp, scale_mlp))
        return x, new_state


class BiCycleDiT(nn.Module):
    """Unified 4-Mode Diffusion-Transformer for FWD-Joint, FDM, IDM/Bridge, and BWD-Rollout."""

    def __init__(self, cfg: DiTConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.hidden_dim
        self.grad_checkpointing = False

        # Embeddings for mode, roles, and learned future/predecessor queries
        self.mode_embed = nn.Embedding(cfg.num_modes, d)
        self.role_embed = nn.Embedding(NUM_ROLES, d)

        self.action_in = nn.Linear(cfg.action_dim, d)
        self.action_pos = nn.Parameter(torch.randn(1, cfg.action_horizon, d) * 0.02)
        self.hist_action_in = nn.Linear(cfg.action_dim, d)
        self.hist_action_pos = nn.Parameter(torch.randn(1, cfg.action_history_len, d) * 0.02)
        self.state_in = nn.Linear(cfg.state_dim, d)

        self.q_prev_query = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.near_queries = nn.Parameter(torch.randn(1, cfg.num_adapter_queries, d) * 0.02)
        self.far_queries = nn.Parameter(torch.randn(1, cfg.far_pool_tokens, d) * 0.02)
        self.prev_queries = nn.Parameter(torch.randn(1, cfg.num_adapter_queries, d) * 0.02)

        self.t_embedder = nn.Sequential(
            nn.Linear(d, d * 2),
            nn.SiLU(),
            nn.Linear(d * 2, d),
        )

        gdn_set = set(cfg.gdn_layer_indices)
        self.blocks = nn.ModuleList(
            [
                BiCycleDiTBlock(
                    dim=d,
                    num_heads=cfg.num_heads,
                    mlp_ratio=cfg.mlp_ratio,
                    dropout=cfg.dropout,
                    use_gdn=(i in gdn_set),
                )
                for i in range(cfg.num_layers)
            ]
        )

        self.final_norm = nn.LayerNorm(d, eps=1e-6)
        self.action_head = nn.Linear(d, cfg.action_dim)
        self.latent_head = nn.Linear(d, d)
        self.state_head = nn.Linear(d, cfg.state_dim)

    def _add_role(self, tensor: torch.Tensor, role_id: int) -> torch.Tensor:
        emb = self.role_embed.weight[role_id].view(1, 1, -1).to(tensor.dtype)
        return tensor + emb

    def _run_blocks(
        self,
        tokens: torch.Tensor,
        timestep: torch.Tensor,
        gdn_states_in: Optional[List[Optional[torch.Tensor]]] = None,
    ) -> Tuple[torch.Tensor, List[Optional[torch.Tensor]]]:
        t_emb = self.t_embedder(sinusoidal_timestep_embedding(timestep, self.cfg.hidden_dim).to(tokens.dtype))
        x = tokens
        states_out: List[Optional[torch.Tensor]] = []

        for idx, blk in enumerate(self.blocks):
            s_in = gdn_states_in[idx] if gdn_states_in is not None and idx < len(gdn_states_in) else None
            if self.grad_checkpointing and self.training and torch.is_grad_enabled():
                # Note: pass explicit wrapper for checkpoint compatibility
                def _fn(inp: torch.Tensor, cond: torch.Tensor, st: Optional[torch.Tensor], b=blk):
                    return b(inp, cond, st)

                x, s_out = checkpoint(_fn, x, t_emb, s_in, use_reentrant=False)
            else:
                x, s_out = blk(x, t_emb, s_in)
            states_out.append(s_out)

        return self.final_norm(x), states_out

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
    ) -> Dict[str, object]:
        bsz = noisy_actions.shape[0]
        h_len = self.cfg.action_horizon
        l_hist = self.cfg.action_history_len
        n_q = self.cfg.num_adapter_queries
        n_far = self.cfg.far_pool_tokens

        mode_tok = self.mode_embed.weight[MODE_FWD_JOINT].view(1, 1, -1).expand(bsz, -1, -1)
        mode_tok = self._add_role(mode_tok, ROLE_MODE)

        a_tok = self.action_in(noisy_actions) + self.action_pos[:, : noisy_actions.shape[1]].to(noisy_actions.dtype)
        a_tok = self._add_role(a_tok, ROLE_ACTION)

        q_tok = self._add_role(self.state_in(q_curr).unsqueeze(1), ROLE_STATE)

        if hist_actions is None:
            hist_actions = torch.zeros(bsz, l_hist, self.cfg.action_dim, device=noisy_actions.device, dtype=noisy_actions.dtype)
        h_tok = self.hist_action_in(hist_actions) + self.hist_action_pos[:, : hist_actions.shape[1]].to(noisy_actions.dtype)
        h_tok = self._add_role(h_tok, ROLE_HIST_ACTION)

        vlm_tok = self._add_role(c_vlm, ROLE_VLM_COND)
        goal_tok = self._add_role(z_goal, ROLE_GOAL_LATENT)
        src_tok = self._add_role(z_src, ROLE_SRC_LATENT)
        near_q = self._add_role(self.near_queries.expand(bsz, -1, -1).to(noisy_actions.dtype), ROLE_NEAR_QUERY)
        far_q = self._add_role(self.far_queries.expand(bsz, -1, -1).to(noisy_actions.dtype), ROLE_FAR_QUERY)

        seq = torch.cat([mode_tok, a_tok, q_tok, h_tok, vlm_tok, goal_tok, src_tok, near_q, far_q], dim=1)
        out, states_out = self._run_blocks(seq, timestep, gdn_states_in=gdn_states_in)

        v_action = self.action_head(out[:, 1 : 1 + h_len])
        z_near = self.latent_head(out[:, -(n_q + n_far) : -n_far])
        z_far = self.latent_head(out[:, -n_far:])
        return {
            "v_action": v_action,
            "z_near": z_near,
            "z_far": z_far,
            "gdn_states": states_out,
        }

    def forward_fdm(
        self,
        clean_actions: torch.Tensor,
        q_curr: torch.Tensor,
        z_src: torch.Tensor,
        timestep: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Predict next latent ẑ_{t+Δ} given (z_src, q_curr, clean_actions)."""
        bsz = clean_actions.shape[0]
        n_q = self.cfg.num_adapter_queries
        if timestep is None:
            timestep = torch.ones(bsz, device=clean_actions.device, dtype=clean_actions.dtype)

        mode_tok = self._add_role(
            self.mode_embed.weight[MODE_FDM].view(1, 1, -1).expand(bsz, -1, -1), ROLE_MODE
        )
        a_tok = self._add_role(
            self.action_in(clean_actions) + self.action_pos[:, : clean_actions.shape[1]].to(clean_actions.dtype),
            ROLE_ACTION,
        )
        q_tok = self._add_role(self.state_in(q_curr).unsqueeze(1), ROLE_STATE)
        src_tok = self._add_role(z_src, ROLE_SRC_LATENT)
        near_q = self._add_role(self.near_queries.expand(bsz, -1, -1).to(clean_actions.dtype), ROLE_NEAR_QUERY)

        seq = torch.cat([mode_tok, a_tok, q_tok, src_tok, near_q], dim=1)
        out, _ = self._run_blocks(seq, timestep)
        return self.latent_head(out[:, -n_q:])

    def forward_idm(
        self,
        noisy_actions: torch.Tensor,
        timestep: torch.Tensor,
        q_src: torch.Tensor,
        z_src: torch.Tensor,
        z_dst: torch.Tensor,
    ) -> torch.Tensor:
        """Inverse Dynamics / Bi-RRT Bridge: predict action flow connecting z_src -> z_dst."""
        bsz = noisy_actions.shape[0]
        h_len = self.cfg.action_horizon

        mode_tok = self._add_role(
            self.mode_embed.weight[MODE_IDM_BRIDGE].view(1, 1, -1).expand(bsz, -1, -1), ROLE_MODE
        )
        a_tok = self._add_role(
            self.action_in(noisy_actions) + self.action_pos[:, : noisy_actions.shape[1]].to(noisy_actions.dtype),
            ROLE_ACTION,
        )
        q_tok = self._add_role(self.state_in(q_src).unsqueeze(1), ROLE_STATE)
        src_tok = self._add_role(z_src, ROLE_SRC_LATENT)
        dst_tok = self._add_role(z_dst, ROLE_DST_LATENT)

        seq = torch.cat([mode_tok, a_tok, q_tok, src_tok, dst_tok], dim=1)
        out, _ = self._run_blocks(seq, timestep)
        return self.action_head(out[:, 1 : 1 + h_len])

    def forward_bwd_rollout(
        self,
        noisy_actions: torch.Tensor,
        timestep: torch.Tensor,
        z_dst: torch.Tensor,
        c_vlm: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Probabilistic Predecessor WAM: given target z_dst, predict (v_a, ẑ_prev, q̂_prev)."""
        bsz = noisy_actions.shape[0]
        h_len = self.cfg.action_horizon
        n_q = self.cfg.num_adapter_queries

        mode_tok = self._add_role(
            self.mode_embed.weight[MODE_BWD_ROLLOUT].view(1, 1, -1).expand(bsz, -1, -1), ROLE_MODE
        )
        a_tok = self._add_role(
            self.action_in(noisy_actions) + self.action_pos[:, : noisy_actions.shape[1]].to(noisy_actions.dtype),
            ROLE_ACTION,
        )
        q_prev_tok = self._add_role(self.q_prev_query.expand(bsz, -1, -1).to(noisy_actions.dtype), ROLE_STATE)
        vlm_tok = self._add_role(c_vlm, ROLE_VLM_COND)
        dst_tok = self._add_role(z_dst, ROLE_DST_LATENT)
        prev_q = self._add_role(self.prev_queries.expand(bsz, -1, -1).to(noisy_actions.dtype), ROLE_PREV_QUERY)

        seq = torch.cat([mode_tok, a_tok, q_prev_tok, vlm_tok, dst_tok, prev_q], dim=1)
        out, _ = self._run_blocks(seq, timestep)

        v_action = self.action_head(out[:, 1 : 1 + h_len])
        q_prev = self.state_head(out[:, 1 + h_len])
        z_prev = self.latent_head(out[:, -n_q:])
        return {
            "v_action": v_action,
            "q_prev": q_prev,
            "z_prev": z_prev,
        }
