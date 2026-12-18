"""Tests for BiCycleLiLaWAM 4 modes, Cycle autograd coupling, Bi-RRT loss, & checkpoint bundles."""

from pathlib import Path

import torch

from bicycle_wam.config import BiCycleWAMConfig
from bicycle_wam.data import SyntheticRoboDojoDataset, collate_robodojo_batch
from bicycle_wam.models import (
    MODE_BWD_ROLLOUT,
    MODE_FDM,
    MODE_FWD_JOINT,
    MODE_IDM_BRIDGE,
    BiCycleLiLaWAM,
)
from bicycle_wam.training.losses import BiCycleLossComputer


def test_all_yaml_configs_parse():
    cfg_dir = Path("configs")
    yamls = sorted(cfg_dir.glob("*.yaml"))
    assert len(yamls) >= 6
    for yp in yamls:
        cfg = BiCycleWAMConfig.from_yaml(yp)
        assert cfg.dit.hidden_dim > 0
        assert cfg.dit.action_dim == 14


def test_all_four_modes_and_cycle_gradient_coupling(tmp_path: Path):
    torch.manual_seed(7)
    cfg = BiCycleWAMConfig.tiny_test_config()
    model = BiCycleLiLaWAM(cfg)
    model.configure_stage(2)
    model.train()

    ds = SyntheticRoboDojoDataset(cfg, num_episodes=4, episode_len=36, seed=7)
    batch = collate_robodojo_batch([ds[0], ds[1]])

    z_t, raw_t = model.encode_vision(batch["curr_images"])
    z_mid, _ = model.encode_vision(batch["mid_images"])
    c_vlm, z_goal, prog, _ = model.encode_vlm(
        images_by_cam=batch["curr_images"],
        instructions=batch["instruction"],
        z_curr=z_t,
        history_frames=batch["history_frames"],
        history_timestamps=batch["history_timestamps"],
    )

    assert z_t.shape == (2, cfg.dit.num_adapter_queries, cfg.dit.hidden_dim)
    assert raw_t.ndim == 3
    assert c_vlm.shape == (2, cfg.vlm.num_cond_tokens, cfg.dit.hidden_dim)
    assert z_goal.shape == z_t.shape
    assert prog.shape == (2, 1) and ((prog >= 0) & (prog <= 1)).all()

    # Strict Cycle WAM autograd check: IDM -> a_hat -> FDM must backprop into BOTH mode embeddings
    model.zero_grad(set_to_none=True)
    a_hat = model.differentiable_one_step_idm(z_t, z_mid.detach(), batch["state"])
    assert a_hat.requires_grad
    z_cyc = model.forward_fdm(a_hat, batch["state"], z_t)
    cyc_loss = (z_cyc - z_mid.detach()).pow(2).mean()
    cyc_loss.backward()

    mode_grad = model.dit.mode_embed.weight.grad
    assert mode_grad is not None
    assert mode_grad[MODE_IDM_BRIDGE].abs().sum() > 0, "Cycle loss did not backprop into IDM!"
    assert mode_grad[MODE_FDM].abs().sum() > 0, "Cycle loss did not backprop into FDM!"

    # Full Stage 2 multi-mode + Cycle + Bi-RRT loss pass
    model.zero_grad(set_to_none=True)
    loss_fn = BiCycleLossComputer()
    total_loss, metrics = loss_fn.compute(model, batch, stage=2)
    assert torch.isfinite(total_loss)
    assert metrics["loss_cycle"] > 0.0
    assert metrics["loss_birrt"] > 0.0
    total_loss.backward()

    # Verify save_bundle + load_bundle (init_only=True vs False) + decoder drop
    bundle_dir = tmp_path / "ckpt_bundle"
    opt = torch.optim.AdamW(model.parameter_groups(), lr=1e-4)
    model.save_bundle(bundle_dir, stats_dict=ds.normalizer.to_dict(), optimizer=opt, step=12)

    loaded_resume, info_resume = BiCycleLiLaWAM.load_bundle(bundle_dir, init_only=False)
    assert info_resume["step"] == 12
    assert info_resume["trainer_state"] is not None
    assert info_resume["stats"] is not None

    loaded_init, info_init = BiCycleLiLaWAM.load_bundle(bundle_dir, init_only=True)
    assert info_init["trainer_state"] is None
    loaded_init.drop_training_decoders()
    assert loaded_init.latent_decoder is None
    assert torch.allclose(
        loaded_init.dit.action_head.weight,
        model.dit.action_head.weight,
    )


def test_vlm_base_model_bypasses_lm_head():
    import torch.nn as nn

    class _DummyCausal(nn.Module):
        def __init__(self, trunk: nn.Module) -> None:
            super().__init__()
            self.model = trunk
            self.lm_head = nn.Linear(8, 1000)

    class _DummyPeft(nn.Module):
        def __init__(self, base: nn.Module) -> None:
            super().__init__()
            self.base = base

        def get_base_model(self) -> nn.Module:
            return self.base

    cfg = BiCycleWAMConfig.tiny_test_config()
    model = BiCycleLiLaWAM(cfg)
    enc = model.vlm_encoder

    inner_trunk = nn.Linear(8, 8)
    causal_wrapper = _DummyCausal(inner_trunk)
    enc.backbone = causal_wrapper
    assert enc._get_vlm_base_model() is inner_trunk

    peft_wrapper = _DummyPeft(causal_wrapper)
    enc.backbone = peft_wrapper
    assert enc._get_vlm_base_model() is inner_trunk


def test_stage2_parameter_groups_stabilize_adapter_lr():
    cfg = BiCycleWAMConfig.tiny_test_config()
    cfg.train.lr_expert = 4.0e-5
    cfg.train.lr_vlm_lora = 8.0e-6
    cfg.train.adapter_lr_scale = 0.25

    model = BiCycleLiLaWAM(cfg)

    # Stage 1: single expert group covering all trainable params
    model.configure_stage(1)
    g1 = model.parameter_groups()
    assert [g["name"] for g in g1] == ["expert"]
    g1_ids = [id(p) for g in g1 for p in g["params"]]
    req_ids_1 = {id(p) for p in model.parameters() if p.requires_grad}
    assert len(g1_ids) == len(set(g1_ids))
    assert set(g1_ids) == req_ids_1

    # Stage 2: expert (4e-5), adapter (1e-5), vlm_lora (8e-6)
    model.configure_stage(2)
    g2 = model.parameter_groups()
    by_name = {g["name"]: g for g in g2}
    assert set(by_name.keys()) == {"expert", "adapter", "vlm_lora"}
    assert abs(by_name["expert"]["lr"] - 4.0e-5) < 1e-12
    assert abs(by_name["adapter"]["lr"] - 1.0e-5) < 1e-12
    assert abs(by_name["vlm_lora"]["lr"] - 8.0e-6) < 1e-12

    g2_ids = [id(p) for g in g2 for p in g["params"]]
    assert len(g2_ids) == len(set(g2_ids))
    req_ids_2 = {id(p) for p in model.parameters() if p.requires_grad}
    assert set(g2_ids) == req_ids_2

    adapter_group_ids = {id(p) for p in by_name["adapter"]["params"]}
    for p in model.adapter.parameters():
        if p.requires_grad:
            assert id(p) in adapter_group_ids


