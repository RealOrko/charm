from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .attention import ContextualAttention
from .tcn import ContextualTCN


class CHARM(nn.Module):
    def __init__(
        self,
        hidden: int = 64,
        tcn_layers: int = 6,
        tcn_kernel: int = 3,
        tcn_rank: int = 8,
        attn_layers: int = 4,
        n_heads: int = 4,
        n_lags: int = 2,
        text_dim: int = 384,
        max_len: int = 1024,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.tcn = ContextualTCN(
            hidden=hidden,
            n_layers=tcn_layers,
            kernel_size=tcn_kernel,
            rank=tcn_rank,
            text_dim=text_dim,
            dropout=dropout,
        )
        self.attn = ContextualAttention(
            hidden=hidden,
            n_layers=attn_layers,
            n_heads=n_heads,
            n_lags=n_lags,
            dropout=dropout,
            max_len=max_len,
            text_dim=text_dim,
        )

    def forward(
        self, x: torch.Tensor, desc: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        # x: (B, C, T), desc: (C, text_dim) | None
        h = self.tcn(x, desc)
        h, reg = self.attn(h, desc)
        return F.normalize(h, dim=-1), reg
