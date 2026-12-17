"""Embodied VLM backbone (PhysBrain1.5-2B) with KV-cached timestamped memory & goal delta head."""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from bicycle_wam.config import VLMConfig

logger = logging.getLogger(__name__)


@dataclass
class KVPrefixCache:
    """Tracks incremental video-history KV prefix for streaming inference."""

    past_key_values: Optional[Any] = None
    cached_timestamps: List[float] = field(default_factory=list)
    cached_frame_hashes: List[str] = field(default_factory=list)
    cached_cond_tokens: Optional[torch.Tensor] = None
    cached_z_goal: Optional[torch.Tensor] = None
    cached_progress: Optional[torch.Tensor] = None
    steps_since_refresh: int = 0

    def reset(self) -> None:
        self.past_key_values = None
        self.cached_timestamps.clear()
        self.cached_frame_hashes.clear()
        self.cached_cond_tokens = None
        self.cached_z_goal = None
        self.cached_progress = None
        self.steps_since_refresh = 0


def format_multimodal_history(
    instruction: str,
    history_timestamps: Sequence[float],
    num_curr_views: int = 3,
) -> str:
    """Build byte-identical timestamped prompt string for training & streaming inference.

    Follows SimpleMemVLA's plaintext timestamp format so the VLM attends directly over
    timestamped head-camera keyframes without write-time memory compression loss.
    """
    ts_parts = [f"<{t:.1f}s>" for t in history_timestamps]
    hist_str = " ".join(ts_parts) if ts_parts else "<none>"
    return (
        f"Task: {instruction.strip() or 'Complete the manipulation task.'}\n"
        f"Head history frames: {hist_str}\n"
        f"Current observations ({num_curr_views} views): head, left_wrist, right_wrist.\n"
        "Identify the current subtask stage, target goal state, and progress."
    )


class _CrossAttnPooler(nn.Module):
    """Pools variable-length VLM hidden states into fixed N_c conditioning tokens."""

    def __init__(self, in_dim: int, out_dim: int, num_tokens: int, num_heads: int = 8) -> None:
        super().__init__()
        self.in_proj = nn.Linear(in_dim, out_dim)
        self.norm_kv = nn.LayerNorm(out_dim)
        self.queries = nn.Parameter(torch.randn(1, num_tokens, out_dim) * 0.02)
        self.norm_q = nn.LayerNorm(out_dim)
        self.attn = nn.MultiheadAttention(out_dim, num_heads, batch_first=True)
        self.mlp = nn.Sequential(
            nn.LayerNorm(out_dim),
            nn.Linear(out_dim, out_dim * 2),
            nn.GELU(),
            nn.Linear(out_dim * 2, out_dim),
        )

    def forward(self, hidden: torch.Tensor, key_padding_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        bsz = hidden.shape[0]
        kv = self.norm_kv(self.in_proj(hidden))
        q = self.queries.expand(bsz, -1, -1)
        out, _ = self.attn(self.norm_q(q), kv, kv, key_padding_mask=key_padding_mask, need_weights=False)
        q = q + out
        q = q + self.mlp(q)
        return q


class GoalDeltaHead(nn.Module):
    """Scene- and language-conditioned Visual Transition Token (generalized VTT).

    Predicts a transition residual Δz in compact DINO latent space:
        ẑ_goal = z_t + Δz(c_vlm, z_t)
    Unlike static per-task VTTs, this generalizes to unseen Open tasks and tracks
    moving targets across long-horizon subtasks.
    """

    def __init__(self, dim: int, num_heads: int = 8) -> None:
        super().__init__()
        self.norm_z = nn.LayerNorm(dim)
        self.norm_c = nn.LayerNorm(dim)
        self.cross_attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.mlp = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Linear(dim * 2, dim),
        )
        # Initialize residual projection near zero so early training starts near z_t
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, c_vlm: torch.Tensor, z_curr: torch.Tensor) -> torch.Tensor:
        attn_out, _ = self.cross_attn(
            self.norm_z(z_curr), self.norm_c(c_vlm), self.norm_c(c_vlm), need_weights=False
        )
        delta = attn_out + self.mlp(attn_out)
        return z_curr + delta


class TinyVLMStub(nn.Module):
    """Fast CPU-friendly multimodal stub simulating PhysBrain1.5-2B + timestamped history."""

    def __init__(self, stub_dim: int = 64, num_cond_tokens: int = 8) -> None:
        super().__init__()
        self.stub_dim = stub_dim
        self.frame_encoder = nn.Sequential(
            nn.Conv2d(3, stub_dim // 2, kernel_size=4, stride=4),
            nn.GELU(),
            nn.Conv2d(stub_dim // 2, stub_dim, kernel_size=4, stride=4),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.char_embed = nn.Embedding(256, stub_dim)
        self.time_mlp = nn.Sequential(nn.Linear(1, stub_dim), nn.SiLU(), nn.Linear(stub_dim, stub_dim))
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=stub_dim,
                nhead=4,
                dim_feedforward=stub_dim * 2,
                dropout=0.0,
                batch_first=True,
                norm_first=True,
            ),
            num_layers=2,
            enable_nested_tensor=False,
        )
        self.num_cond_tokens = num_cond_tokens

    def forward(
        self,
        curr_head: torch.Tensor,
        curr_left: torch.Tensor,
        curr_right: torch.Tensor,
        history_frames: Optional[torch.Tensor],
        history_timestamps: Optional[torch.Tensor],
        instructions: Sequence[str],
    ) -> torch.Tensor:
        bsz = curr_head.shape[0]
        device = curr_head.device
        dtype = curr_head.dtype

        curr_imgs = torch.cat([curr_head, curr_left, curr_right], dim=0)
        curr_feats = self.frame_encoder(curr_imgs).flatten(1).view(3, bsz, self.stub_dim).transpose(0, 1)

        tokens = [curr_feats]
        if history_frames is not None and history_frames.shape[1] > 0:
            t_len = history_frames.shape[1]
            hf = self.frame_encoder(history_frames.flatten(0, 1)).flatten(1).view(bsz, t_len, self.stub_dim)
            if history_timestamps is not None:
                ts_emb = self.time_mlp(history_timestamps.unsqueeze(-1).to(dtype))
                hf = hf + ts_emb
            tokens.append(hf)

        # Deterministic ASCII byte encoding for prompt conditioning
        max_len = 48
        byte_ids = torch.zeros(bsz, max_len, dtype=torch.long, device=device)
        for i, text in enumerate(instructions):
            raw = text.encode("utf-8", errors="ignore")[:max_len]
            if raw:
                byte_ids[i, : len(raw)] = torch.tensor(list(raw), dtype=torch.long, device=device)
        txt_emb = self.char_embed(byte_ids).to(dtype)
        tokens.append(txt_emb)

        seq = torch.cat(tokens, dim=1)
        return self.encoder(seq)


class PhysBrainMemoryEncoder(nn.Module):
    """Embodied VLM backbone with timestamped history, KV prefix caching, GoalDeltaHead, & ProgressHead."""

    def __init__(self, cfg: VLMConfig, expert_dim: int, dit_heads: int = 8) -> None:
        super().__init__()
        self.cfg = cfg
        self.expert_dim = expert_dim
        self.is_stub = cfg.backbone_type == "tiny_stub"
        self.processor = None
        self.backbone: nn.Module

        if self.is_stub:
            self.backbone = TinyVLMStub(stub_dim=cfg.stub_dim, num_cond_tokens=cfg.num_cond_tokens)
            vlm_hidden_dim = cfg.stub_dim
        else:
            self.backbone, self.processor, vlm_hidden_dim = self._load_physbrain(cfg)

        self.cond_pooler = _CrossAttnPooler(
            in_dim=vlm_hidden_dim,
            out_dim=expert_dim,
            num_tokens=cfg.num_cond_tokens,
            num_heads=min(dit_heads, max(1, expert_dim // 64)),
        )
        self.goal_delta_head = GoalDeltaHead(
            dim=expert_dim, num_heads=min(dit_heads, max(1, expert_dim // 64))
        )
        self.progress_head = nn.Sequential(
            nn.LayerNorm(expert_dim * 2),
            nn.Linear(expert_dim * 2, expert_dim // 2),
            nn.GELU(),
            nn.Linear(expert_dim // 2, 1),
        )

    def _load_physbrain(self, cfg: VLMConfig) -> Tuple[nn.Module, Any, int]:
        from transformers import AutoProcessor

        try:
            from transformers import AutoModelForImageTextToText as AutoVLM
        except ImportError:  # pragma: no cover
            from transformers import AutoModelForVision2Seq as AutoVLM

        processor = AutoProcessor.from_pretrained(cfg.model_id, trust_remote_code=True)
        load_kwargs: Dict[str, Any] = {"trust_remote_code": True}
        if cfg.load_in_4bit:
            from transformers import BitsAndBytesConfig

            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
            )
            load_kwargs["device_map"] = "auto"
        else:
            load_kwargs["dtype"] = torch.bfloat16 if torch.cuda.is_available() else torch.float32

        try:
            model = AutoVLM.from_pretrained(cfg.model_id, **load_kwargs)
        except TypeError:
            if "dtype" in load_kwargs:
                load_kwargs["torch_dtype"] = load_kwargs.pop("dtype")
                model = AutoVLM.from_pretrained(cfg.model_id, **load_kwargs)
            else:
                raise

        if cfg.freeze_backbone:
            for p in model.parameters():
                p.requires_grad = False

        if cfg.load_in_4bit and cfg.use_lora:
            from peft import prepare_model_for_kbit_training

            model = prepare_model_for_kbit_training(model)

        if cfg.use_lora:
            from peft import LoraConfig, get_peft_model

            lora_cfg = LoraConfig(
                r=cfg.lora_r,
                lora_alpha=cfg.lora_alpha,
                lora_dropout=cfg.lora_dropout,
                target_modules=list(cfg.lora_target_modules),
                bias="none",
                task_type="CAUSAL_LM",
            )
            model = get_peft_model(model, lora_cfg)
            logger.info("Applied LoRA (r=%d) to %s", cfg.lora_r, cfg.model_id)

        hidden_dim = getattr(
            getattr(model.config, "text_config", model.config),
            "hidden_size",
            2048,
        )
        return model, processor, int(hidden_dim)

    def vlm_lora_parameters(self) -> List[nn.Parameter]:
        """Return trainable parameters belonging to VLM LoRA adapters (for split LR)."""
        if self.is_stub:
            return [p for p in self.backbone.parameters() if p.requires_grad]
        return [p for p in self.backbone.parameters() if p.requires_grad]

    def head_parameters(self) -> List[nn.Parameter]:
        """Return trainable projection/goal/progress heads (trained at expert LR)."""
        params: List[nn.Parameter] = []
        for mod in (self.cond_pooler, self.goal_delta_head, self.progress_head):
            params.extend(p for p in mod.parameters() if p.requires_grad)
        return params

    @staticmethod
    def _tensor_to_pil(img_tensor: torch.Tensor, target_hw: Tuple[int, int]) -> Image.Image:
        img = img_tensor.detach().float().clamp(0.0, 1.0)
        if img.shape[-2:] != target_hw:
            img = F.interpolate(img.unsqueeze(0), size=target_hw, mode="bilinear", align_corners=False)[0]
        arr = (img.permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)
        return Image.fromarray(arr, mode="RGB")

    @staticmethod
    def _hash_frame(frame_tensor: torch.Tensor) -> str:
        small = F.interpolate(frame_tensor.unsqueeze(0).float(), size=(16, 16), mode="area")[0]
        arr = (small.clamp(0.0, 1.0) * 255).byte().cpu().numpy().tobytes()
        return hashlib.blake2b(arr, digest_size=8).hexdigest()

    def _get_vlm_base_model(self) -> Optional[nn.Module]:
        """Return underlying encoder-decoder/VLM trunk bypassing lm_head projection."""
        root = self.backbone
        if hasattr(root, "get_base_model"):
            root = root.get_base_model()
        inner = getattr(root, "model", None)
        return inner if isinstance(inner, nn.Module) else None

    def _encode_hf_vlm(
        self,
        curr_head: torch.Tensor,
        curr_left: torch.Tensor,
        curr_right: torch.Tensor,
        history_frames: Optional[torch.Tensor],
        history_timestamps: Optional[torch.Tensor],
        instructions: Sequence[str],
        kv_cache: Optional[KVPrefixCache] = None,
        history_lengths: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[KVPrefixCache]]:
        bsz = curr_head.shape[0]
        target_hw = tuple(self.cfg.vlm_image_size)
        messages_batch: List[List[Dict[str, Any]]] = []
        flat_images: List[Image.Image] = []
        plain_prompts: List[str] = []

        for b in range(bsz):
            imgs: List[Image.Image] = []
            ts_list: List[float] = []
            if history_frames is not None and history_frames.shape[1] > 0:
                max_h = history_frames.shape[1]
                n_hist = (
                    max(0, min(max_h, int(history_lengths[b].item())))
                    if history_lengths is not None
                    else max_h
                )
                for t_idx in range(n_hist):
                    imgs.append(self._tensor_to_pil(history_frames[b, t_idx], target_hw))
                    ts_val = (
                        float(history_timestamps[b, t_idx].item())
                        if history_timestamps is not None
                        else float(t_idx)
                    )
                    ts_list.append(ts_val)
            imgs.append(self._tensor_to_pil(curr_head[b], target_hw))
            imgs.append(self._tensor_to_pil(curr_left[b], target_hw))
            imgs.append(self._tensor_to_pil(curr_right[b], target_hw))
            flat_images.extend(imgs)

            prompt_text = format_multimodal_history(instructions[b], ts_list, num_curr_views=3)
            plain_prompts.append(prompt_text)
            content = [{"type": "image", "image": im} for im in imgs] + [
                {"type": "text", "text": prompt_text}
            ]
            messages_batch.append([{"role": "user", "content": content}])

        # Canonical Qwen3-VL path: apply_chat_template(tokenize=True) avoids transformers #41709 nested-image bug
        inputs = None
        if hasattr(self.processor, "apply_chat_template"):
            try:
                inputs = self.processor.apply_chat_template(
                    messages_batch,
                    tokenize=True,
                    add_generation_prompt=True,
                    return_dict=True,
                    return_tensors="pt",
                    processor_kwargs={"padding": True},
                )
            except TypeError:
                try:
                    inputs = self.processor.apply_chat_template(
                        messages_batch,
                        tokenize=True,
                        add_generation_prompt=True,
                        return_dict=True,
                        return_tensors="pt",
                        padding=True,
                    )
                except TypeError:
                    texts = [
                        self.processor.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
                        for msg in messages_batch
                    ]
                    inputs = self.processor(
                        text=texts,
                        images=flat_images,
                        return_tensors="pt",
                        padding=True,
                    )
        if inputs is None:
            inputs = self.processor(
                text=plain_prompts,
                images=flat_images,
                return_tensors="pt",
                padding=True,
            )
        device = next(self.backbone.parameters()).device
        inputs = {k: v.to(device) if torch.is_tensor(v) else v for k, v in inputs.items()}

        has_trainable = any(p.requires_grad for p in self.backbone.parameters())
        ctx = torch.enable_grad() if (self.training and has_trainable) else torch.no_grad()
        inner_vlm = self._get_vlm_base_model()
        with ctx:
            if inner_vlm is not None:
                out = inner_vlm(
                    **inputs,
                    use_cache=kv_cache is not None,
                    return_dict=True,
                )
                hidden = (
                    out.last_hidden_state
                    if hasattr(out, "last_hidden_state")
                    else out.hidden_states[-1]
                )
            else:
                try:
                    out = self.backbone(
                        **inputs,
                        output_hidden_states=True,
                        logits_to_keep=1,
                        use_cache=kv_cache is not None,
                        return_dict=True,
                    )
                except TypeError:
                    out = self.backbone(
                        **inputs,
                        output_hidden_states=True,
                        use_cache=kv_cache is not None,
                        return_dict=True,
                    )
                hidden = out.hidden_states[-1]
            if kv_cache is not None and bsz == 1:
                kv_cache.past_key_values = getattr(out, "past_key_values", None)
                if history_frames is not None:
                    n_hist0 = (
                        max(0, min(history_frames.shape[1], int(history_lengths[0].item())))
                        if history_lengths is not None
                        else history_frames.shape[1]
                    )
                    kv_cache.cached_frame_hashes = [
                        self._hash_frame(history_frames[0, i]) for i in range(n_hist0)
                    ]
                    if history_timestamps is not None:
                        kv_cache.cached_timestamps = [
                            float(x) for x in history_timestamps[0, :n_hist0].tolist()
                        ]
        return hidden.to(curr_head.device), kv_cache

    def forward(
        self,
        images_by_cam: Dict[str, torch.Tensor],
        instructions: Sequence[str],
        z_curr: torch.Tensor,
        history_frames: Optional[torch.Tensor] = None,
        history_timestamps: Optional[torch.Tensor] = None,
        kv_cache: Optional[KVPrefixCache] = None,
        vlm_refresh_interval: int = 1,
        history_lengths: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[KVPrefixCache]]:
        """Encode observation + timestamped head history + text into VLM cond, goal latent, & progress.

        Returns:
            c_vlm: [B, N_c, expert_dim]
            z_goal: [B, N_q, expert_dim]
            progress: [B, 1] in (0, 1)
            kv_cache: Updated cache if provided.
        """
        curr_head = images_by_cam["cam_head"]
        curr_left = images_by_cam["cam_left_wrist"]
        curr_right = images_by_cam["cam_right_wrist"]

        # Inference-time prefix cache reuse when within refresh window
        if (
            not self.training
            and kv_cache is not None
            and kv_cache.cached_cond_tokens is not None
            and kv_cache.steps_since_refresh < max(1, vlm_refresh_interval)
        ):
            kv_cache.steps_since_refresh += 1
            c_vlm = kv_cache.cached_cond_tokens.to(z_curr.device, z_curr.dtype)
            z_goal = self.goal_delta_head(c_vlm, z_curr)
            pooled_pair = torch.cat([c_vlm.mean(dim=1), z_curr.mean(dim=1)], dim=-1)
            progress = torch.sigmoid(self.progress_head(pooled_pair))
            return c_vlm, z_goal, progress, kv_cache

        if self.is_stub:
            hidden = self.backbone(
                curr_head=curr_head,
                curr_left=curr_left,
                curr_right=curr_right,
                history_frames=history_frames,
                history_timestamps=history_timestamps,
                instructions=instructions,
            )
        else:
            hidden, kv_cache = self._encode_hf_vlm(
                curr_head=curr_head,
                curr_left=curr_left,
                curr_right=curr_right,
                history_frames=history_frames,
                history_timestamps=history_timestamps,
                instructions=instructions,
                kv_cache=kv_cache,
                history_lengths=history_lengths,
            )

        target_dtype = self.cond_pooler.in_proj.weight.dtype
        c_vlm = self.cond_pooler(hidden.to(target_dtype))
        z_goal = self.goal_delta_head(c_vlm, z_curr.to(target_dtype))
        pooled_pair = torch.cat([c_vlm.mean(dim=1), z_curr.to(target_dtype).mean(dim=1)], dim=-1)
        progress = torch.sigmoid(self.progress_head(pooled_pair))

        if not self.training and kv_cache is not None:
            kv_cache.cached_cond_tokens = c_vlm.detach()
            kv_cache.cached_z_goal = z_goal.detach()
            kv_cache.cached_progress = progress.detach()
            kv_cache.steps_since_refresh = 1

        return c_vlm, z_goal, progress, kv_cache
