"""Query-based multi-view compression adapter and training-only Q-Former latent decoder."""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class _AdapterBlock(nn.Module):
    """Interleaved cross-attention (queries -> patches) + self-attention + FFN."""

    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 4.0, dropout: float = 0.0) -> None:
        super().__init__()
        self.norm_q1 = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.cross_attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)

        self.norm_q2 = nn.LayerNorm(dim)
        self.self_attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)

        self.norm_mlp = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim),
            nn.Dropout(dropout),
        )

    def forward(self, queries: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        q_norm = self.norm_q1(queries)
        kv_norm = self.norm_kv(context)
        attn_out, _ = self.cross_attn(q_norm, kv_norm, kv_norm, need_weights=False)
        queries = queries + attn_out

        q_norm2 = self.norm_q2(queries)
        sa_out, _ = self.self_attn(q_norm2, q_norm2, q_norm2, need_weights=False)
        queries = queries + sa_out

        queries = queries + self.mlp(self.norm_mlp(queries))
        return queries


class MultiViewQueryAdapter(nn.Module):
    """Compresses dense multi-view DINO patch tokens into N_q=64 compact latent tokens."""

    def __init__(
        self,
        dim: int = 768,
        num_queries: int = 64,
        num_layers: int = 4,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.num_queries = num_queries
        self.dim = dim
        self.queries = nn.Parameter(torch.randn(1, num_queries, dim) * 0.02)
        self.layers = nn.ModuleList(
            [_AdapterBlock(dim, num_heads, mlp_ratio=mlp_ratio, dropout=dropout) for _ in range(num_layers)]
        )
        self.out_norm = nn.LayerNorm(dim)

    def forward(self, patch_tokens: torch.Tensor) -> torch.Tensor:
        """Compress [B, N_p, D] multi-view patch tokens into [B, N_q, D]."""
        bsz = patch_tokens.shape[0]
        q = self.queries.expand(bsz, -1, -1)
        for layer in self.layers:
            q = layer(q, patch_tokens)
        return self.out_norm(q)


class NearFarLatentDecoder(nn.Module):
    """Training-only Q-Former decoder supervising predicted future/past latents in DINO patch space.

    Discarded at inference (`drop_training_decoders()`) so test-time forward passes
    incur zero decoder overhead, following LiLa-WAM while adding ThinkWAM's
    near-fine / far-coarse multi-horizon supervision.
    """

    def __init__(
        self,
        dim: int = 768,
        num_layers: int = 4,
        num_heads: int = 8,
        far_pool_tokens: int = 16,
        mlp_ratio: float = 4.0,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.far_pool_tokens = far_pool_tokens
        self.layers = nn.ModuleList(
            [_AdapterBlock(dim, num_heads, mlp_ratio=mlp_ratio) for _ in range(num_layers)]
        )
        self.far_layers = nn.ModuleList(
            [_AdapterBlock(dim, num_heads, mlp_ratio=mlp_ratio) for _ in range(max(2, num_layers // 2))]
        )
        self.out_norm = nn.LayerNorm(dim)
        self.far_norm = nn.LayerNorm(dim)

    @staticmethod
    def _build_queries(bsz: int, num_tokens: int, dim: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        pos = torch.arange(num_tokens, device=device, dtype=torch.float32).unsqueeze(-1)
        half = max(1, dim // 2)
        freq = torch.arange(half, device=device, dtype=torch.float32) / half
        freq = 1.0 / (10000.0 ** freq)
        emb = torch.cat([torch.sin(pos * freq), torch.cos(pos * freq)], dim=-1)
        if emb.shape[-1] < dim:
            emb = F.pad(emb, (0, dim - emb.shape[-1]))
        elif emb.shape[-1] > dim:
            emb = emb[:, :dim]
        return emb.unsqueeze(0).expand(bsz, -1, -1).to(dtype)

    def decode_near(self, latent: torch.Tensor, target_num_tokens: int) -> torch.Tensor:
        """Decode [B, N_q, D] latent back to dense patch space [B, target_num_tokens, D]."""
        bsz = latent.shape[0]
        q = self._build_queries(bsz, target_num_tokens, self.dim, latent.device, latent.dtype)
        for layer in self.layers:
            q = layer(q, latent)
        return self.out_norm(q)

    def decode_far(self, latent_far: torch.Tensor, target_pool_tokens: Optional[int] = None) -> torch.Tensor:
        """Decode far-horizon latent [B, N_far, D] to pooled target space [B, K, D]."""
        k = target_pool_tokens or self.far_pool_tokens
        bsz = latent_far.shape[0]
        q = self._build_queries(bsz, k, self.dim, latent_far.device, latent_far.dtype)
        for layer in self.far_layers:
            q = layer(q, latent_far)
        return self.far_norm(q)

    @staticmethod
    def pool_target_patches(patch_tokens: torch.Tensor, pool_tokens: int) -> torch.Tensor:
        """Pool dense target patch tokens [B, N_p, D] down to [B, pool_tokens, D]."""
        # [B, N_p, D] -> [B, D, N_p] -> adaptive pool -> [B, pool_tokens, D]
        x = patch_tokens.transpose(1, 2)
        pooled = F.adaptive_avg_pool1d(x, pool_tokens)
        return pooled.transpose(1, 2)
