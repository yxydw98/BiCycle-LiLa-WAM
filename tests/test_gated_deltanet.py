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


def test_gdn_chunkwise_matches_sequential_outputs_and_grads():
    torch.manual_seed(42)
    gdn_chunk = GatedDeltaNetAttention(dim=64, num_heads=4, chunk_size=32)
    gdn_seq = GatedDeltaNetAttention(dim=64, num_heads=4, chunk_size=32)
    gdn_seq.load_state_dict(gdn_chunk.state_dict())

    x_chunk = torch.randn(2, 137, 64, requires_grad=True)
    s_chunk_in = torch.randn(2, 4, 16, 16, requires_grad=True)
    x_seq = x_chunk.detach().clone().requires_grad_(True)
    s_seq_in = s_chunk_in.detach().clone().requires_grad_(True)

    out_chunk, state_chunk = gdn_chunk(x_chunk, state_in=s_chunk_in)
    out_seq, state_seq = gdn_seq.forward_sequential(x_seq, state_in=s_seq_in)

    assert torch.allclose(out_chunk, out_seq, atol=1e-4, rtol=1e-4)
    assert torch.allclose(state_chunk, state_seq, atol=1e-4, rtol=1e-4)

    (out_chunk.pow(2).mean() + 0.25 * state_chunk.pow(2).mean()).backward()
    (out_seq.pow(2).mean() + 0.25 * state_seq.pow(2).mean()).backward()

    assert torch.allclose(x_chunk.grad, x_seq.grad, atol=1e-4, rtol=1e-4)
    assert torch.allclose(s_chunk_in.grad, s_seq_in.grad, atol=1e-4, rtol=1e-4)
    for (name_c, p_c), (_, p_s) in zip(gdn_chunk.named_parameters(), gdn_seq.named_parameters()):
        assert p_c.grad is not None and p_s.grad is not None, f"Missing grad for {name_c}"
        assert torch.allclose(p_c.grad, p_s.grad, atol=1e-4, rtol=1e-4), (
            f"Gradient mismatch for {name_c}: max diff={(p_c.grad - p_s.grad).abs().max().item()}"
        )

    # Multi-segment persistent state streaming equivalence
    gdn_chunk.eval()
    with torch.no_grad():
        x_full = torch.randn(1, 137, 64)
        s0 = torch.randn(1, 4, 16, 16)
        out_full, s_full = gdn_chunk(x_full, state_in=s0)
        out_p1, s_mid = gdn_chunk(x_full[:, :50], state_in=s0)
        out_p2, s_end = gdn_chunk(x_full[:, 50:], state_in=s_mid)
        assert torch.allclose(torch.cat([out_p1, out_p2], dim=1), out_full, atol=1e-4, rtol=1e-4)
        assert torch.allclose(s_end, s_full, atol=1e-4, rtol=1e-4)
