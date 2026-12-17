"""Pure-PyTorch Gated DeltaNet linear attention layer for O(1) motor/event memory."""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).to(x.dtype) * self.weight


class GatedDeltaNetAttention(nn.Module):
    """Pure-PyTorch Gated DeltaNet linear attention block.

    Maintains a fixed-size matrix state S in R^{B, H, d_k, d_v}:
        S_t = alpha_t * S_{t-1} + beta_t * (k_t (v_t - S_{t-1}^T k_t)^T)
        o_t = S_t^T q_t

    where q_t, k_t are L2-normalized per head, alpha_t in (0, 1) is the forget/decay
    gate, and beta_t in (0, 1) is the delta-rule update rate. Pure PyTorch ensures
    identical execution across CPU tests, Google Colab GPUs, and Windows RTX 4090
    without requiring custom CUDA kernel compilation.
    """

    def __init__(self, dim: int, num_heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by num_heads ({num_heads})")
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.g_proj = nn.Linear(dim, dim, bias=False)
        self.alpha_proj = nn.Linear(dim, num_heads, bias=True)
        self.beta_proj = nn.Linear(dim, num_heads, bias=True)
        self.out_norm = RMSNorm(self.head_dim)
        self.out_proj = nn.Linear(dim, dim, bias=True)
        self.dropout = nn.Dropout(dropout)

        # Initialize alpha bias slightly positive (retain memory) and beta moderate
        nn.init.constant_(self.alpha_proj.bias, 1.5)
        nn.init.constant_(self.beta_proj.bias, 0.0)

    def init_state(
        self, batch_size: int, device: torch.device, dtype: torch.dtype = torch.float32
    ) -> torch.Tensor:
        return torch.zeros(
            batch_size,
            self.num_heads,
            self.head_dim,
            self.head_dim,
            device=device,
            dtype=dtype,
        )

    def forward(
        self,
        x: torch.Tensor,
        state_in: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass over sequence `x`.

        Args:
            x: Tensor of shape [B, T, D].
            state_in: Optional recurrent state [B, H, d_k, d_v].

        Returns:
            out: Tensor of shape [B, T, D].
            state_out: Updated state [B, H, d_k, d_v] (detached-free for backprop if needed).
        """
        bsz, seq_len, _ = x.shape
        orig_dtype = x.dtype

        q = self.q_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim)
        k = self.k_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim)
        v = self.v_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim)
        g = F.silu(self.g_proj(x)).view(bsz, seq_len, self.num_heads, self.head_dim)

        # L2-normalize q and k in float32 for numerical stability of delta updates
        q_f = F.normalize(q.float(), p=2, dim=-1)
        k_f = F.normalize(k.float(), p=2, dim=-1)
        v_f = v.float()

        alpha = torch.sigmoid(self.alpha_proj(x).float())  # [B, T, H]
        beta = torch.sigmoid(self.beta_proj(x).float())    # [B, T, H]

        if state_in is None:
            state = self.init_state(bsz, x.device, dtype=torch.float32)
        else:
            state = state_in.float()

        outputs = []
        for t in range(seq_len):
            k_t = k_f[:, t]                          # [B, H, d]
            q_t = q_f[:, t]                          # [B, H, d]
            v_t = v_f[:, t]                          # [B, H, d]
            a_t = alpha[:, t].unsqueeze(-1).unsqueeze(-1)  # [B, H, 1, 1]
            b_t = beta[:, t].unsqueeze(-1)                 # [B, H, 1]

            s_decayed = a_t * state
            # Memory readout along key: S^T k_t -> [B, H, d_v]
            retrieved = torch.einsum("bhkv,bhk->bhv", s_decayed, k_t)
            delta = b_t * (v_t - retrieved)
            state = s_decayed + torch.einsum("bhk,bhv->bhkv", k_t, delta)
            o_t = torch.einsum("bhkv,bhk->bhv", state, q_t)
            outputs.append(o_t)

        out_seq = torch.stack(outputs, dim=1)  # [B, T, H, d_v]
        out_seq = self.out_norm(out_seq.to(orig_dtype)) * g
        out_seq = out_seq.reshape(bsz, seq_len, self.dim)
        out_seq = self.dropout(self.out_proj(out_seq))
        return out_seq, state.to(orig_dtype)
