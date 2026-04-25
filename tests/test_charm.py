from __future__ import annotations

import torch

from torch.utils.data import DataLoader

from charm.attention import LagBias
from charm.data import MixedLoader, SyntheticMultivariate, make_mask
from charm.jepa import JEPA
from charm.model import CHARM
from charm.tcn import ContextualKernelBlock


def _mask_frac(m, frac):
    return abs(m.float().mean().item() - frac) < 0.4


def _desc(C: int, D: int = 16, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.nn.functional.normalize(torch.randn(C, D, generator=g), dim=-1)


def test_forward_shape():
    B, C, T = 2, 4, 32
    model = CHARM(hidden=16, tcn_layers=2, attn_layers=2, n_heads=2, n_lags=1, text_dim=16, max_len=T)
    x = torch.randn(B, C, T)
    out, reg = model(x, _desc(C))
    assert out.shape == (B, C, T, 16)
    assert torch.allclose(out.norm(dim=-1), torch.ones_like(out.norm(dim=-1)), atol=1e-5)
    assert "r1" in reg and "r2" in reg


def test_lag_symmetry():
    C, D, L = 5, 16, 3
    lag = LagBias(text_dim=D, n_lags=L)
    A = lag(_desc(C, D))
    # A[i,j,Δ] == A[j,i,-Δ]
    assert torch.allclose(A, A.transpose(0, 1).flip(-1), atol=1e-6)


def test_channel_order_invariance():
    """Permuting channels (and their descriptions) should permute the output identically."""
    B, C, T = 1, 5, 24
    model = CHARM(hidden=16, tcn_layers=2, attn_layers=2, n_heads=2, n_lags=1, text_dim=16, max_len=T)
    model.eval()
    x = torch.randn(B, C, T)
    d = _desc(C, 16)
    perm = torch.tensor([3, 0, 4, 1, 2])
    with torch.no_grad():
        out_ref, _ = model(x, d)
        out_perm, _ = model(x[:, perm], d[perm])
    assert torch.allclose(out_ref[:, perm], out_perm, atol=1e-5), (
        "model is not invariant to channel order"
    )


def test_jepa_step_runs_and_decreases_loss():
    ds = SyntheticMultivariate(n_samples=32, n_channels=4, seq_len=32)
    desc = _desc(ds.C, 32)
    encoder = CHARM(
        hidden=16, tcn_layers=2, attn_layers=2, n_heads=2, n_lags=1, text_dim=32, max_len=ds.T
    )
    model = JEPA(encoder, hidden=16, lambda1=0.01, lambda2=0.01)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=3e-3)

    x = torch.stack([ds[i] for i in range(8)])
    mask = make_mask(tuple(x.shape), kind="causal")

    initial = model(x, mask, desc)["loss"].item()
    for _ in range(5):
        out = model(x, mask, desc)
        opt.zero_grad()
        out["loss"].backward()
        opt.step()
        model.ema_step()
    final = model(x, mask, desc)["loss"].item()
    assert final < initial, f"loss did not decrease: {initial:.4f} -> {final:.4f}"


def test_mask_kinds():
    shape = (8, 4, 32)
    for kind in ("causal", "smoothing", "channel_subset", "mixed"):
        m = make_mask(shape, kind=kind, frac=0.25)
        assert m.shape == shape
        assert m.dtype == torch.bool
        assert m.any(), f"{kind} produced empty mask"
        # roughly the right amount of masking on average (0.25 ± slack)
        assert _mask_frac(m, 0.25), f"{kind} masked unexpected fraction"

    # smoothing should produce per-sample variation in mask position
    m = make_mask((16, 4, 64), kind="smoothing", frac=0.25)
    starts = [int(m[b, 0].nonzero(as_tuple=False)[0].item()) for b in range(16)]
    assert len(set(starts)) > 1, "smoothing mask is not stochastic across samples"


def test_kernel_gating_changes_output():
    """The contextual kernel gate must affect the block output when desc is present."""
    block = ContextualKernelBlock(
        hidden=8, kernel_size=3, dilation=1, rank=4, text_dim=16, dropout=0.0
    )
    block.eval()
    x = torch.randn(2, 4, 8, 16)  # (B, C, H, T)
    desc = _desc(C=4, D=16)
    y_with = block(x, desc)
    y_without = block(x, None)
    assert y_with.shape == x.shape == y_without.shape
    assert not torch.allclose(y_with, y_without, atol=1e-4), (
        "kernel gating + hypernet had no effect when desc was provided"
    )


def test_mixed_loader_rotates_sources():
    ds_a = SyntheticMultivariate(n_samples=16, n_channels=3, seq_len=8, seed=1)
    ds_b = SyntheticMultivariate(n_samples=16, n_channels=5, seq_len=8, seed=2)
    la = DataLoader(ds_a, batch_size=4, shuffle=False)
    lb = DataLoader(ds_b, batch_size=4, shuffle=False)
    desc_a = _desc(3, 16)
    desc_b = _desc(5, 16)
    mixer = MixedLoader([la, lb], [desc_a, desc_b])
    seen_C = set()
    for batch, desc in mixer:
        seen_C.add(batch.shape[1])
        assert desc.shape[0] == batch.shape[1]
    assert seen_C == {3, 5}, f"mixer did not visit both sources, saw {seen_C}"
