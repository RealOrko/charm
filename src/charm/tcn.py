from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ContextualKernelBlock(nn.Module):
    """Dilated causal conv with two paper mechanisms:

    1. **Contextual kernels** — kernel generated per channel from its description
       via low-rank hypernetwork:  W[c] = Σ_r α(d_c)_r · B_r.
    2. **Contextual kernel gating** — per-layer sigmoid gate over (channel,
       hidden) dimensions also derived from the description, applied to the
       block's residual branch.

    When ``desc`` is None, falls back to a shared kernel and no gating.
    """

    def __init__(
        self,
        hidden: int,
        kernel_size: int,
        dilation: int,
        rank: int,
        text_dim: int,
        dropout: float,
    ):
        super().__init__()
        self.hidden = hidden
        self.kernel_size = kernel_size
        self.dilation = dilation
        self.pad = (kernel_size - 1) * dilation
        self.basis = nn.Parameter(torch.randn(rank, hidden, hidden, kernel_size) * 0.02)
        self.mix = nn.Linear(text_dim, rank)
        self.gate = nn.Linear(text_dim, hidden)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, desc: torch.Tensor | None) -> torch.Tensor:
        # x: (B, C, H, T)
        B, C, H, T = x.shape

        if desc is None:
            x_pad = F.pad(x.reshape(B * C, H, T), (self.pad, 0))
            W = self.basis.mean(dim=0)  # (H, H, K)
            y = F.conv1d(x_pad, W, dilation=self.dilation).reshape(B, C, H, T)
        else:
            alpha = self.mix(desc)  # (C, rank)
            W = torch.einsum("cr,rohk->cohk", alpha, self.basis)  # (C, H, H, K)
            W = W.reshape(C * H, H, self.kernel_size)
            x_pad = F.pad(x.reshape(B, C * H, T), (self.pad, 0))
            y = F.conv1d(x_pad, W, dilation=self.dilation, groups=C).reshape(B, C, H, T)

        y = F.gelu(y)
        if desc is not None:
            g = torch.sigmoid(self.gate(desc))      # (C, H)
            y = y * g.view(1, C, H, 1)
        y = self.drop(y)
        return x + y


class ContextualTCN(nn.Module):
    """Stack of ContextualKernelBlocks with exponentially growing dilation.

    Output shape is (B, C, T, H) so it can feed directly into ContextualAttention.
    """

    def __init__(
        self,
        hidden: int = 64,
        n_layers: int = 6,
        kernel_size: int = 3,
        rank: int = 8,
        text_dim: int = 384,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.in_proj = nn.Conv1d(1, hidden, 1)
        self.blocks = nn.ModuleList(
            [
                ContextualKernelBlock(hidden, kernel_size, 2**i, rank, text_dim, dropout)
                for i in range(n_layers)
            ]
        )

    def forward(self, x: torch.Tensor, desc: torch.Tensor | None = None) -> torch.Tensor:
        # x: (B, C, T), desc: (C, text_dim) | None
        B, C, T = x.shape
        h = self.in_proj(x.reshape(B * C, 1, T))  # (B*C, H, T)
        H = h.shape[1]
        h = h.reshape(B, C, H, T)
        for block in self.blocks:
            h = block(h, desc)
        return h.transpose(-1, -2).contiguous()  # (B, C, T, H)
