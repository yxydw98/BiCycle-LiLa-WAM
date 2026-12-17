"""Tests for pure-PyTorch GatedDeltaNetAttention."""

import torch

from bicycle_wam.models.gated_deltanet import GatedDeltaNetAttention


def test_gdn_shapes_and_gradients():
    torch.manual_seed(0)
    gdn = GatedDeltaNetAttention(dim=64, num_heads=4)
    x = torch.randn(2, 12, 64, requires_grad=True)
    out, state_out = gdn(x)

    assert out.shape == (2, 12, 64)
    assert state_out.shape == (2, 4, 16, 16)
    assert torch.isfinite(out).all()
    assert torch.isfinite(state_out).all()

    loss = out.pow(2).mean() + 0.1 * state_out.pow(2).mean()
    loss.backward()

    assert x.grad is not None and x.grad.abs().sum() > 0
    for name, p in gdn.named_parameters():
        assert p.grad is not None, f"Missing grad for {name}"
        assert p.grad.abs().sum() > 0, f"Zero grad for {name}"


def test_gdn_persistent_state_continuity():
    torch.manual_seed(1)
    gdn = GatedDeltaNetAttention(dim=64, num_heads=4)
    gdn.eval()

    x1 = torch.randn(1, 8, 64)
    x2 = torch.randn(1, 8, 64)

    with torch.no_grad():
        _, s1 = gdn(x1, state_in=None)
        out_with_state, s2 = gdn(x2, state_in=s1)
        out_reset, _ = gdn(x2, state_in=gdn.init_state(1, x2.device))

    assert not torch.allclose(out_with_state, out_reset, atol=1e-5)
    assert torch.isfinite(s2).all()
