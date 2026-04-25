from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


# -------- Rotary position embedding ----------------------------------------


def build_rope_cache(
    seq_len: int, head_dim: int, device: torch.device, base: float = 10_000.0
) -> tuple[torch.Tensor, torch.Tensor]:
    assert head_dim % 2 == 0, "head_dim must be even for RoPE"
    half = head_dim // 2
    inv_freq = 1.0 / (base ** (torch.arange(0, half, device=device).float() / half))
    t = torch.arange(seq_len, device=device).float()
    freqs = torch.outer(t, inv_freq)  # (T, half)
    return freqs.sin(), freqs.cos()


def apply_rope(x: torch.Tensor, sin: torch.Tensor, cos: torch.Tensor) -> torch.Tensor:
    # x: (..., T, head_dim); sin/cos: (T, head_dim/2)
    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]
    out_even = x_even * cos - x_odd * sin
    out_odd = x_even * sin + x_odd * cos
    return torch.stack([out_even, out_odd], dim=-1).flatten(-2)


# -------- SwiGLU MLP --------------------------------------------------------


class SwiGLU(nn.Module):
    def __init__(self, hidden: int, mult: float = 8 / 3):
        super().__init__()
        inner = int(hidden * mult)
        inner = (inner + 7) // 8 * 8
        self.w1 = nn.Linear(hidden, inner, bias=False)
        self.w2 = nn.Linear(hidden, inner, bias=False)
        self.w3 = nn.Linear(inner, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w3(F.silu(self.w1(x)) * self.w2(x))


# -------- Description-derived biases ---------------------------------------


class DescriptionGate(nn.Module):
    """(C, C) additive bias built from cosine similarity of channel descriptions.

    G[i,j] = sigmoid(α · (cos(d_i, d_j) − τ)),   bias = log G

    R₁ regularizer pushes τ toward 1, driving unrelated pairs' gates toward 0
    (sparser cross-channel attention).
    """

    def __init__(self, init_tau: float = 0.0, init_alpha: float = 4.0):
        super().__init__()
        self.tau = nn.Parameter(torch.tensor(float(init_tau)))
        self.alpha = nn.Parameter(torch.tensor(float(init_alpha)))

    def forward(self, desc: torch.Tensor) -> torch.Tensor:
        d = F.normalize(desc, dim=-1)
        sim = d @ d.T
        gate = torch.sigmoid(self.alpha * (sim - self.tau))
        return torch.log(gate.clamp_min(1e-6))

    def r1(self) -> torch.Tensor:
        return (1.0 - self.tau).pow(2)


class LagBias(nn.Module):
    """Symmetric (C, C, 2L+1) additive bias tensor with the paper's constraint

        A[i, j, Δ] = A[j, i, −Δ]

    generated from concatenated description pairs and symmetrized explicitly.
    """

    def __init__(self, text_dim: int, n_lags: int, hidden: int = 64):
        super().__init__()
        self.n_lags = n_lags
        self.width = 2 * n_lags + 1
        self.pair_mlp = nn.Sequential(
            nn.Linear(2 * text_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, self.width),
        )

    def forward(self, desc: torch.Tensor) -> torch.Tensor:
        C = desc.shape[0]
        d_i = desc.unsqueeze(1).expand(C, C, -1)
        d_j = desc.unsqueeze(0).expand(C, C, -1)
        pair = torch.cat([d_i, d_j], dim=-1)
        A = self.pair_mlp(pair)  # (C, C, W)
        return 0.5 * (A + A.transpose(0, 1).flip(-1))

    @staticmethod
    def r2(A: torch.Tensor) -> torch.Tensor:
        return A.pow(2).mean()


# -------- Attention primitives ---------------------------------------------


class TemporalSelfAttention(nn.Module):
    """Per-channel self-attention over time with RoPE and QK-norm."""

    def __init__(self, hidden: int, n_heads: int, max_len: int, dropout: float):
        super().__init__()
        assert hidden % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = hidden // n_heads
        self.qkv = nn.Linear(hidden, 3 * hidden)
        self.q_norm = nn.LayerNorm(self.head_dim)
        self.k_norm = nn.LayerNorm(self.head_dim)
        self.out = nn.Linear(hidden, hidden)
        self.dropout_p = dropout
        sin, cos = build_rope_cache(max_len, self.head_dim, torch.device("cpu"))
        self.register_buffer("rope_sin", sin, persistent=False)
        self.register_buffer("rope_cos", cos, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (N, T, H)
        N, T, H = x.shape
        qkv = self.qkv(x).reshape(N, T, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = self.q_norm(q).transpose(1, 2)  # (N, nh, T, hd)
        k = self.k_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)
        sin = self.rope_sin[:T]
        cos = self.rope_cos[:T]
        q = apply_rope(q, sin, cos)
        k = apply_rope(k, sin, cos)
        out = F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.dropout_p if self.training else 0.0
        )
        out = out.transpose(1, 2).reshape(N, T, H)
        return self.out(out)


class LaggedChannelAttention(nn.Module):
    """Cross-channel attention: channel i at time t attends to channel j at
    time t+Δ for Δ ∈ [−L, L]. Description gate and lag tensor enter as additive
    biases inside the softmax. Out-of-range (t+Δ) positions are masked to −∞.
    """

    def __init__(self, hidden: int, n_heads: int, n_lags: int, dropout: float):
        super().__init__()
        assert hidden % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = hidden // n_heads
        self.n_lags = n_lags
        self.qkv = nn.Linear(hidden, 3 * hidden)
        self.q_norm = nn.LayerNorm(self.head_dim)
        self.k_norm = nn.LayerNorm(self.head_dim)
        self.out = nn.Linear(hidden, hidden)
        self.dropout_p = dropout

    def forward(
        self,
        x: torch.Tensor,
        gate_bias: torch.Tensor | None,
        lag_bias: torch.Tensor | None,
    ) -> torch.Tensor:
        # x: (B, C, T, H)
        # Implementation note: the paper's "slice-and-tile" trick is realized
        # below as (a) `unfold` on the time axis to *slice* a width-W window
        # of keys/values per query timestep, and (b) flatten over (channel,
        # lag) to *tile* the cross-channel × cross-lag axes into a single
        # softmax dimension. The (C, C, W) bias tensor is then reshaped to
        # (C, C*W) and broadcast-added into scores in one shot.
        B, C, T, H = x.shape
        L = self.n_lags
        W = 2 * L + 1
        nh, hd = self.n_heads, self.head_dim

        qkv = self.qkv(x).reshape(B, C, T, 3, nh, hd)
        q, k, v = qkv.unbind(dim=3)
        q = self.q_norm(q)
        k = self.k_norm(k)

        # Pad T by L on each side so we can unfold a window of width W per query.
        # F.pad orders pads from last dim; x axes are (..., T, nh, hd).
        k_pad = F.pad(k, (0, 0, 0, 0, L, L))  # (B, C, T+2L, nh, hd)
        v_pad = F.pad(v, (0, 0, 0, 0, L, L))

        # Unfold along T -> (B, C, T, nh, hd, W); move W up to (B, C, T, W, nh, hd)
        k_unf = k_pad.unfold(dimension=2, size=W, step=1).permute(0, 1, 2, 5, 3, 4)
        v_unf = v_pad.unfold(dimension=2, size=W, step=1).permute(0, 1, 2, 5, 3, 4)

        # Rearrange for head-major attention
        q_h = q.permute(0, 3, 2, 1, 4)         # (B, nh, T, C, hd)
        k_h = k_unf.permute(0, 4, 2, 1, 3, 5)  # (B, nh, T, C, W, hd)
        v_h = v_unf.permute(0, 4, 2, 1, 3, 5)

        k_flat = k_h.reshape(B, nh, T, C * W, hd)
        v_flat = v_h.reshape(B, nh, T, C * W, hd)

        # Scores (B, nh, T, C_query, C*W)
        scores = torch.einsum("bntch,bntkh->bntck", q_h, k_flat) / (hd**0.5)

        # Build additive bias over (query_channel, key_channel, lag) then flatten to (C, C*W)
        bias = torch.zeros(C, C, W, device=x.device, dtype=scores.dtype)
        if lag_bias is not None:
            bias = bias + lag_bias
        if gate_bias is not None:
            bias = bias + gate_bias.unsqueeze(-1)
        scores = scores + bias.reshape(C, C * W)

        # Mask out-of-range (t + Δ) positions per query time
        t_idx = torch.arange(T, device=x.device).unsqueeze(1)
        delta = torch.arange(-L, L + 1, device=x.device).unsqueeze(0)
        valid = (t_idx + delta >= 0) & (t_idx + delta < T)  # (T, W)
        invalid = torch.where(
            valid,
            torch.zeros((), device=x.device, dtype=scores.dtype),
            torch.full((), float("-inf"), device=x.device, dtype=scores.dtype),
        )
        # (T, W) -> (T, C*W) by repeating over key-channel axis
        invalid = invalid.unsqueeze(1).expand(T, C, W).reshape(T, C * W)
        scores = scores + invalid.view(1, 1, T, 1, C * W)

        attn = F.softmax(scores, dim=-1)
        if self.training and self.dropout_p > 0:
            attn = F.dropout(attn, p=self.dropout_p)

        out = torch.einsum("bntck,bntkh->bntch", attn, v_flat)
        out = out.permute(0, 3, 2, 1, 4).reshape(B, C, T, H)
        return self.out(out)


# -------- Blocks & stack ----------------------------------------------------


class TemporalBlock(nn.Module):
    def __init__(self, hidden: int, n_heads: int, max_len: int, dropout: float):
        super().__init__()
        self.ln1 = nn.LayerNorm(hidden)
        self.attn = TemporalSelfAttention(hidden, n_heads, max_len, dropout)
        self.ln2 = nn.LayerNorm(hidden)
        self.mlp = SwiGLU(hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, T, H = x.shape
        h = x.reshape(B * C, T, H)
        h = h + self.attn(self.ln1(h))
        h = h + self.mlp(self.ln2(h))
        return h.reshape(B, C, T, H)


class ChannelBlock(nn.Module):
    def __init__(self, hidden: int, n_heads: int, n_lags: int, dropout: float):
        super().__init__()
        self.ln1 = nn.LayerNorm(hidden)
        self.attn = LaggedChannelAttention(hidden, n_heads, n_lags, dropout)
        self.ln2 = nn.LayerNorm(hidden)
        self.mlp = SwiGLU(hidden)

    def forward(
        self,
        x: torch.Tensor,
        gate_bias: torch.Tensor | None,
        lag_bias: torch.Tensor | None,
    ) -> torch.Tensor:
        h = x + self.attn(self.ln1(x), gate_bias, lag_bias)
        h = h + self.mlp(self.ln2(h))
        return h


class ContextualAttention(nn.Module):
    def __init__(
        self,
        hidden: int = 64,
        n_layers: int = 4,
        n_heads: int = 4,
        n_lags: int = 2,
        dropout: float = 0.1,
        max_len: int = 1024,
        text_dim: int = 384,
    ):
        super().__init__()
        self.gate = DescriptionGate()
        self.lag = LagBias(text_dim, n_lags)
        self.temporal = nn.ModuleList(
            [TemporalBlock(hidden, n_heads, max_len, dropout) for _ in range(n_layers)]
        )
        self.channel = nn.ModuleList(
            [ChannelBlock(hidden, n_heads, n_lags, dropout) for _ in range(n_layers)]
        )

    def forward(
        self, x: torch.Tensor, desc: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        gate_bias: torch.Tensor | None = None
        lag_bias: torch.Tensor | None = None
        reg: dict[str, torch.Tensor] = {}
        if desc is not None:
            gate_bias = self.gate(desc)
            lag_bias = self.lag(desc)
            reg["r1"] = self.gate.r1()
            reg["r2"] = LagBias.r2(lag_bias)

        for t_blk, c_blk in zip(self.temporal, self.channel):
            x = t_blk(x)
            x = c_blk(x, gate_bias, lag_bias)
        return x, reg
