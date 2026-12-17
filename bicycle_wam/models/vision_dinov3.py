"""Multi-level frozen geometric vision encoder (DINOv3-ViT-L/16 + DINOv2 fallback + CPU stub)."""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from bicycle_wam.config import VisionConfig

logger = logging.getLogger(__name__)


class TinyViTStub(nn.Module):
    """Lightweight offline vision backbone mimicking multi-layer ViT patch tokens."""

    def __init__(self, embed_dim: int = 64, patch_size: int = 16, num_layers: int = 4) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.patch_embed = nn.Conv2d(3, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.cls_token = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)
        self.blocks = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    d_model=embed_dim,
                    nhead=4,
                    dim_feedforward=embed_dim * 2,
                    dropout=0.0,
                    batch_first=True,
                    norm_first=True,
                )
                for _ in range(num_layers)
            ]
        )

    def forward(self, pixel_values: torch.Tensor) -> Tuple[List[torch.Tensor], int, int]:
        x = self.patch_embed(pixel_values)  # [B, D, H_p, W_p]
        b, d, h_p, w_p = x.shape
        patches = x.flatten(2).transpose(1, 2)  # [B, H_p*W_p, D]
        cls = self.cls_token.expand(b, -1, -1)
        tokens = torch.cat([cls, patches], dim=1)
        hidden_states = [tokens]
        for blk in self.blocks:
            tokens = blk(tokens)
            hidden_states.append(tokens)
        return hidden_states, h_p, w_p


def _build_2d_sincos_pos_embed(
    h_p: int, w_p: int, dim: int, device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    """Create 2D sinusoidal positional embedding of shape [1, h_p * w_p, dim]."""
    half_dim = dim // 2
    quarter_dim = max(1, half_dim // 2)
    grid_h = torch.arange(h_p, device=device, dtype=torch.float32)
    grid_w = torch.arange(w_p, device=device, dtype=torch.float32)
    yy, xx = torch.meshgrid(grid_h, grid_w, indexing="ij")
    yy = yy.reshape(-1, 1)
    xx = xx.reshape(-1, 1)

    omega = torch.arange(quarter_dim, device=device, dtype=torch.float32) / max(1, quarter_dim)
    omega = 1.0 / (10000.0 ** omega)

    out_y = yy * omega.unsqueeze(0)
    out_x = xx * omega.unsqueeze(0)
    pos = torch.cat([torch.sin(out_y), torch.cos(out_y), torch.sin(out_x), torch.cos(out_x)], dim=-1)
    if pos.shape[-1] < dim:
        pos = F.pad(pos, (0, dim - pos.shape[-1]))
    elif pos.shape[-1] > dim:
        pos = pos[:, :dim]
    return pos.unsqueeze(0).to(dtype)


class MultiLevelGeometricEncoder(nn.Module):
    """Frozen multi-view DINOv3 / DINOv2 encoder extracting mid-level geometric patch features.

    Supports:
      - `dinov3_vitl16`: facebook/dinov3-vitl16-pretrain-lvd1689m (gated; requires HF access)
      - `dinov2_vitl14_reg4`: facebook/dinov2-with-registers-large (ungated fallback)
      - `tiny_stub`: offline lightweight ViT for fast CPU tests & CI
    """

    IMAGENET_MEAN = (0.485, 0.456, 0.406)
    IMAGENET_STD = (0.229, 0.224, 0.225)

    def __init__(self, cfg: VisionConfig, output_dim: int) -> None:
        super().__init__()
        self.cfg = cfg
        self.output_dim = output_dim
        self.camera_names = list(cfg.camera_names)
        self.active_backbone_type = cfg.backbone_type
        self.backbone_id_loaded = cfg.model_id

        if cfg.backbone_type == "tiny_stub":
            self.backbone = TinyViTStub(
                embed_dim=cfg.stub_dim,
                patch_size=cfg.stub_patch_size,
                num_layers=max(4, max(cfg.feature_layers) if cfg.feature_layers else 2),
            )
            self.patch_size = cfg.stub_patch_size
            self.backbone_dim = cfg.stub_dim
            self.is_hf = False
        else:
            self.backbone, self.patch_size, self.backbone_dim, loaded_type, loaded_id = (
                self._load_hf_backbone(cfg)
            )
            self.active_backbone_type = loaded_type
            self.backbone_id_loaded = loaded_id
            self.is_hf = True

        if cfg.freeze:
            for p in self.backbone.parameters():
                p.requires_grad = False
            self.backbone.eval()

        num_layers = len(cfg.feature_layers)
        self.proj = nn.Sequential(
            nn.Linear(self.backbone_dim * num_layers, output_dim),
            nn.LayerNorm(output_dim),
        )
        self.camera_embed = nn.Embedding(len(self.camera_names), output_dim)

        mean = torch.tensor(self.IMAGENET_MEAN).view(1, 3, 1, 1)
        std = torch.tensor(self.IMAGENET_STD).view(1, 3, 1, 1)
        self.register_buffer("mean", mean, persistent=False)
        self.register_buffer("std", std, persistent=False)

    def _load_hf_backbone(
        self, cfg: VisionConfig
    ) -> Tuple[nn.Module, int, int, str, str]:
        from transformers import AutoModel

        def _try_load(model_id: str) -> nn.Module:
            return AutoModel.from_pretrained(model_id, output_hidden_states=True)

        loaded_type = cfg.backbone_type
        loaded_id = cfg.model_id
        try:
            model = _try_load(cfg.model_id)
        except Exception as exc:
            if not cfg.allow_fallback or cfg.model_id == cfg.fallback_model_id:
                raise RuntimeError(
                    f"Failed to load vision backbone '{cfg.model_id}'. "
                    "Ensure HF_TOKEN is set and DINOv3 license is accepted, or set allow_fallback=True."
                ) from exc
            logger.warning(
                "Could not load '%s' (%s). Falling back to ungated '%s'.",
                cfg.model_id,
                exc,
                cfg.fallback_model_id,
            )
            model = _try_load(cfg.fallback_model_id)
            loaded_type = "dinov2_vitl14_reg4"
            loaded_id = cfg.fallback_model_id

        patch_size = getattr(model.config, "patch_size", 16 if "dinov3" in loaded_id else 14)
        hidden_size = getattr(model.config, "hidden_size", 1024)
        return model, int(patch_size), int(hidden_size), loaded_type, loaded_id

    def train(self, mode: bool = True) -> "MultiLevelGeometricEncoder":
        super().train(mode)
        if self.cfg.freeze:
            self.backbone.eval()
        return self

    def _target_hw(self, h: int, w: int) -> Tuple[int, int]:
        th, tw = self.cfg.image_size
        # Snap to nearest multiple of patch_size (handles DINOv3=16 and DINOv2=14 seamlessly)
        th = max(self.patch_size, round(th / self.patch_size) * self.patch_size)
        tw = max(self.patch_size, round(tw / self.patch_size) * self.patch_size)
        if h != th or w != tw:
            return th, tw
        return h, w

    def _extract_single_view(self, imgs: torch.Tensor) -> Tuple[torch.Tensor, int, int]:
        """Extract multi-level patch features for one camera view.

        Args:
            imgs: Float tensor [B, 3, H, W] in [0, 1] (RGB).

        Returns:
            multi_feats: [B, N_p, backbone_dim * len(feature_layers)]
            h_p, w_p: Spatial patch grid dimensions.
        """
        b, _, h, w = imgs.shape
        th, tw = self._target_hw(h, w)
        if h != th or w != tw:
            imgs = F.interpolate(imgs, size=(th, tw), mode="bilinear", align_corners=False)

        normed = (imgs - self.mean.to(imgs.device, imgs.dtype)) / self.std.to(imgs.device, imgs.dtype)
        h_p = th // self.patch_size
        w_p = tw // self.patch_size
        expected_patches = h_p * w_p

        ctx = torch.no_grad() if self.cfg.freeze else torch.enable_grad()
        with ctx:
            if not self.is_hf:
                hidden_states, _, _ = self.backbone(normed)
            else:
                out = self.backbone(pixel_values=normed, output_hidden_states=True)
                hidden_states = out.hidden_states

        selected = []
        max_idx = len(hidden_states) - 1
        for layer_idx in self.cfg.feature_layers:
            clamped = min(max(0, layer_idx), max_idx)
            toks = hidden_states[clamped]
            # Strip CLS + register tokens dynamically by keeping the spatial patch tail
            if toks.shape[1] > expected_patches:
                toks = toks[:, -expected_patches:, :]
            selected.append(toks)

        cat_feats = torch.cat(selected, dim=-1)  # [B, N_p, backbone_dim * L]
        return cat_feats, h_p, w_p

    def forward(self, images_by_cam: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Encode all camera views into a unified geometric patch token sequence.

        Args:
            images_by_cam: Dict mapping camera name -> RGB float tensor [B, 3, H, W] in [0, 1].

        Returns:
            patch_tokens: [B, V * N_p, output_dim]
        """
        cam_tensors: List[torch.Tensor] = []
        bsz: Optional[int] = None
        for cam_name in self.camera_names:
            if cam_name not in images_by_cam:
                raise KeyError(f"Missing required camera '{cam_name}' in input dict.")
            img = images_by_cam[cam_name]
            if bsz is None:
                bsz = img.shape[0]
            th, tw = self._target_hw(img.shape[-2], img.shape[-1])
            if img.shape[-2] != th or img.shape[-1] != tw:
                img = F.interpolate(img, size=(th, tw), mode="bilinear", align_corners=False)
            cam_tensors.append(img)

        assert bsz is not None
        stacked = torch.cat(cam_tensors, dim=0)  # [V * B, 3, th, tw]
        raw_feats, h_p, w_p = self._extract_single_view(stacked)
        proj_feats = self.proj(raw_feats.to(self.proj[0].weight.dtype))
        pos = _build_2d_sincos_pos_embed(
            h_p, w_p, self.output_dim, proj_feats.device, proj_feats.dtype
        )
        proj_feats = proj_feats + pos

        num_views = len(self.camera_names)
        view_chunks = proj_feats.view(num_views, bsz, raw_feats.shape[1], self.output_dim)
        view_tokens: List[torch.Tensor] = []
        for cam_idx in range(num_views):
            cam_emb = self.camera_embed.weight[cam_idx].view(1, 1, -1).to(proj_feats.dtype)
            view_tokens.append(view_chunks[cam_idx] + cam_emb)

        return torch.cat(view_tokens, dim=1)
