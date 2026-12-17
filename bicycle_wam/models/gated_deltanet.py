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

    def __init__(
        self,
        dim: int,
        num_heads: int,
        dropout: float = 0.0,
        chunk_size: int = 64,
    ) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by num_heads ({num_heads})")
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.chunk_size = max(1, int(chunk_size))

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

    def forward_sequential(
        self,
        x: torch.Tensor,
        state_in: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Exact token-by-token reference Gated DeltaNet recurrence."""
        bsz, seq_len, _ = x.shape
        orig_dtype = x.dtype

        q = self.q_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim)
        k = self.k_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim)
        v = self.v_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim)
        g = F.silu(self.g_proj(x)).view(bsz, seq_len, self.num_heads, self.head_dim)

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

    def forward(
        self,
        x: torch.Tensor,
        state_in: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Chunkwise Parallel WY forward pass (mathematically identical to sequential).

        Args:
            x: Tensor of shape [B, T, D].
            state_in: Optional recurrent state [B, H, d_k, d_v].

        Returns:
            out: Tensor of shape [B, T, D].
            state_out: Updated state [B, H, d_k, d_v].
        """
        bsz, seq_len, _ = x.shape
        orig_dtype = x.dtype

        q = self.q_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim)
        k = self.k_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim)
        v = self.v_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim)
        g_gate = F.silu(self.g_proj(x)).view(bsz, seq_len, self.num_heads, self.head_dim)

        # L2-normalize q and k in float32 for numerical stability of delta updates
        q_f = F.normalize(q.float(), p=2, dim=-1).transpose(1, 2)  # [B, H, T, d]
        k_f = F.normalize(k.float(), p=2, dim=-1).transpose(1, 2)  # [B, H, T, d]
        v_f = v.float().transpose(1, 2)                             # [B, H, T, d]

        log_alpha = F.logsigmoid(self.alpha_proj(x).float()).transpose(1, 2)  # [B, H, T] <= 0
        beta = torch.sigmoid(self.beta_proj(x).float()).transpose(1, 2)       # [B, H, T]

        if state_in is None:
            state = self.init_state(bsz, x.device, dtype=torch.float32)
        else:
            state = state_in.float()

        c_len = min(self.chunk_size, max(1, seq_len))
        pad = (c_len - (seq_len % c_len)) % c_len
        if pad > 0:
            q_f = F.pad(q_f, (0, 0, 0, pad))
            k_f = F.pad(k_f, (0, 0, 0, pad))
            v_f = F.pad(v_f, (0, 0, 0, pad))
            # Pad log_alpha with 0.0 (alpha=1.0) and beta with 0.0 so padded slots leave state untouched
            log_alpha = F.pad(log_alpha, (0, pad), value=0.0)
            beta = F.pad(beta, (0, pad), value=0.0)

        total_len = seq_len + pad
        num_chunks = total_len // c_len
        d = self.head_dim

        q_c = q_f.view(bsz, self.num_heads, num_chunks, c_len, d)
        k_c = k_f.view(bsz, self.num_heads, num_chunks, c_len, d)
        v_c = v_f.view(bsz, self.num_heads, num_chunks, c_len, d)
        g_c = log_alpha.view(bsz, self.num_heads, num_chunks, c_len)
        b_c = beta.view(bsz, self.num_heads, num_chunks, c_len)

        gamma = torch.cumsum(g_c, dim=-1)  # [B, H, N, C] (non-positive)
        exp_gamma = torch.exp(gamma)
        tril_mask = torch.tril(torch.ones(c_len, c_len, device=x.device, dtype=torch.bool))
        strict_tril_mask = torch.tril(
            torch.ones(c_len, c_len, device=x.device, dtype=torch.bool), diagonal=-1
        )

        # Guard upper triangle BEFORE exp to avoid inf / NaN grads
        gamma_diff = gamma.unsqueeze(-1) - gamma.unsqueeze(-2)
        safe_diff = torch.where(tril_mask, gamma_diff, torch.zeros_like(gamma_diff))
        decay_tril = torch.exp(safe_diff) * tril_mask.to(gamma.dtype)
        decay_strict = decay_tril * strict_tril_mask.to(gamma.dtype)

        kk = torch.matmul(k_c, k_c.transpose(-1, -2))  # [B, H, N, C, C]
        eye = torch.eye(c_len, device=x.device, dtype=torch.float32)
        mat_a = eye + b_c.unsqueeze(-1) * decay_strict * kk
        rhs_w = (b_c * exp_gamma).unsqueeze(-1) * k_c
        rhs_u = b_c.unsqueeze(-1) * v_c
        rhs = torch.cat([rhs_w, rhs_u], dim=-1)  # [B, H, N, C, 2*d]

        flat_chunks = bsz * self.num_heads * num_chunks
        sol = torch.linalg.solve_triangular(
            mat_a.reshape(flat_chunks, c_len, c_len),
            rhs.reshape(flat_chunks, c_len, 2 * d),
            upper=False,
            unitriangular=True,
        ).reshape(bsz, self.num_heads, num_chunks, c_len, 2 * d)
        W, U0 = sol.split([d, d], dim=-1)

        qk = torch.matmul(q_c, k_c.transpose(-1, -2))  # [B, H, N, C, C]
        L = qk * decay_tril
        q_decayed = q_c * exp_gamma.unsqueeze(-1)
        gamma_end = gamma[..., -1:]  # [B, H, N, 1]
        exp_gamma_end = torch.exp(gamma_end)
        k_to_end = k_c * torch.exp(gamma_end - gamma).unsqueeze(-1)

        chunk_outs = []
        for c in range(num_chunks):
            u_c = U0[:, :, c] - torch.matmul(W[:, :, c], state)
            o_c = torch.matmul(q_decayed[:, :, c], state) + torch.matmul(L[:, :, c], u_c)
            chunk_outs.append(o_c)
            state = exp_gamma_end[:, :, c].unsqueeze(-1) * state + torch.matmul(
                k_to_end[:, :, c].transpose(-1, -2), u_c
            )

        out_seq = torch.cat(chunk_outs, dim=2)[:, :, :seq_len, :].transpose(1, 2)  # [B, T, H, d]
        out_seq = self.out_norm(out_seq.to(orig_dtype)) * g_gate
        out_seq = out_seq.reshape(bsz, seq_len, self.dim)
        out_seq = self.dropout(self.out_proj(out_seq))
        return out_seq, state.to(orig_dtype)
