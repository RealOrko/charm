"""Forecasting eval: encode a context window with a frozen CHARM, fit a linear
head to predict the next ``horizon`` timesteps, report MSE/MAE on the test split.

Supports the standard ETT (Informer/Autoformer) protocol — context_len=96,
horizon ∈ {96, 192, 336, 720}, train/val/test split — and a generic UEA
windowed protocol (split each sample's sequence into context + horizon).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from charm.data import ETTDataset, UEADataset
from charm.model import CHARM


def _load_pair(args, split: str):
    if args.dataset_kind == "ett":
        return ETTDataset(
            args.ett_name, split=split, seq_len=args.context_len + args.horizon, stride=args.stride
        )
    ds = UEADataset(args.uea_name, split=split)
    if ds.T < args.context_len + args.horizon:
        raise ValueError(
            f"{args.uea_name} sequence length {ds.T} < context+horizon"
            f" {args.context_len + args.horizon}"
        )
    return ds


@torch.no_grad()
def encode_contexts(
    encoder: nn.Module,
    X: torch.Tensor,
    desc: torch.Tensor | None,
    context_len: int,
    device: str,
    batch_size: int,
    pool: str = "last_mean",
) -> torch.Tensor:
    """``pool``: how to collapse (B, C, T, H) → (B, F).

    - last:        last-step embedding per channel
    - mean:        mean over time per channel
    - last_mean:   concat last-step and mean (default; richer, still cheap)
    """
    feats: list[torch.Tensor] = []
    for i in range(0, X.shape[0], batch_size):
        ctx = X[i : i + batch_size, :, :context_len].to(device)
        emb, _ = encoder(ctx, desc)            # (B, C, context_len, H)
        if pool == "last":
            f = emb[:, :, -1, :]
        elif pool == "mean":
            f = emb.mean(dim=2)
        elif pool == "last_mean":
            f = torch.cat([emb[:, :, -1, :], emb.mean(dim=2)], dim=-1)
        else:
            raise ValueError(pool)
        feats.append(f.cpu())
    return torch.cat(feats, dim=0)


def fit_linear_forecaster(
    Etr: torch.Tensor,
    Ytr: torch.Tensor,
    Ete: torch.Tensor,
    Yte: torch.Tensor,
    epochs: int = 50,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    batch_size: int = 256,
) -> tuple[float, float]:
    head = nn.Linear(Etr.shape[1], Ytr.shape[1])
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)
    for _ in range(epochs):
        idx = torch.randperm(Etr.shape[0])
        for i in range(0, len(idx), batch_size):
            b = idx[i : i + batch_size]
            loss = F.mse_loss(head(Etr[b]), Ytr[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        pred = head(Ete)
        return F.mse_loss(pred, Yte).item(), (pred - Yte).abs().mean().item()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--dataset-kind", choices=["uea", "ett"], default="ett")
    ap.add_argument("--ett-name", default="ETTh1")
    ap.add_argument("--uea-name", default="BasicMotions")
    ap.add_argument("--context-len", type=int, default=96)
    ap.add_argument("--horizon", type=int, default=96)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--probe-epochs", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--no-text", action="store_true")
    ap.add_argument("--pool", choices=["last", "mean", "last_mean"], default="last_mean")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    train_args = ckpt["args"]

    train_ds = _load_pair(args, "train")
    test_ds = _load_pair(args, "test")

    if args.no_text:
        desc = None
        text_dim = 384
    else:
        from charm.text import encode_channel_descriptions

        desc = encode_channel_descriptions(train_ds.descriptions, device=device)
        text_dim = desc.shape[-1]

    encoder = CHARM(
        hidden=train_args["hidden"],
        tcn_layers=train_args["tcn_layers"],
        attn_layers=train_args["attn_layers"],
        n_heads=train_args.get("n_heads", 4),
        n_lags=train_args["n_lags"],
        text_dim=text_dim,
        max_len=max(train_args.get("seq_len", args.context_len), args.context_len),
    ).to(device)
    encoder.load_state_dict(ckpt["model"], strict=False)
    encoder.eval()

    Xtr = train_ds.X
    Xte = test_ds.X
    print(f"train windows: {Xtr.shape}   test windows: {Xte.shape}")

    Etr = encode_contexts(
        encoder, Xtr, desc, args.context_len, device, args.batch_size, pool=args.pool
    ).flatten(1)
    Ete = encode_contexts(
        encoder, Xte, desc, args.context_len, device, args.batch_size, pool=args.pool
    ).flatten(1)
    Ytr = Xtr[:, :, args.context_len : args.context_len + args.horizon].flatten(1)
    Yte = Xte[:, :, args.context_len : args.context_len + args.horizon].flatten(1)

    mse, mae = fit_linear_forecaster(
        Etr, Ytr, Ete, Yte, epochs=args.probe_epochs, batch_size=args.batch_size
    )

    name = args.ett_name if args.dataset_kind == "ett" else args.uea_name
    print(
        f"{name} forecasting "
        f"(context={args.context_len}, horizon={args.horizon}, channels={train_ds.C}): "
        f"MSE={mse:.4f}  MAE={mae:.4f}"
    )


if __name__ == "__main__":
    main()
