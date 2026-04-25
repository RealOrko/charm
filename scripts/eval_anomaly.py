"""Anomaly-detection eval: encode windows with a frozen CHARM, score each by
distance from the training mean, report ROC-AUC against injected anomalies.

Synthetic injection: random spike or step-shift in a random channel of a random
test window. Replace the injection with a real anomaly source (e.g. SKAB CSVs
streamed into windows) by changing ``inject_anomalies`` and the loader.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn as nn

from charm.data import UEADataset
from charm.model import CHARM


def inject_anomalies(
    X: torch.Tensor, frac: float = 0.3, magnitude: float = 4.0, seed: int = 0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (X_corrupted, labels). Labels = 1 where an anomaly was injected."""
    g = torch.Generator().manual_seed(seed)
    N, C, T = X.shape
    n_anom = int(N * frac)
    perm = torch.randperm(N, generator=g)
    anom_idx = perm[:n_anom]
    labels = torch.zeros(N, dtype=torch.long)
    labels[anom_idx] = 1
    X = X.clone()
    for i in anom_idx.tolist():
        c = int(torch.randint(0, C, (1,), generator=g).item())
        t0 = int(torch.randint(T // 4, 3 * T // 4, (1,), generator=g).item())
        width = max(1, T // 20)
        sign = 1.0 if torch.rand((), generator=g).item() < 0.5 else -1.0
        X[i, c, t0 : t0 + width] = X[i, c, t0 : t0 + width] + sign * magnitude
    return X, labels


def roc_auc(scores: torch.Tensor, labels: torch.Tensor) -> float:
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    # Mann-Whitney U formulation
    total = 0.0
    for s in pos:
        total += float((neg < s).float().sum() + 0.5 * (neg == s).float().sum())
    return total / (len(pos) * len(neg))


@torch.no_grad()
def embed(
    encoder: nn.Module, X: torch.Tensor, desc: torch.Tensor | None, device: str, bs: int = 32
) -> torch.Tensor:
    feats = []
    for i in range(0, X.shape[0], bs):
        x = X[i : i + bs].to(device)
        emb, _ = encoder(x, desc)            # (B, C, T, H)
        feats.append(emb.mean(dim=2).flatten(1).cpu())  # (B, C*H)
    return torch.cat(feats, dim=0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--uea-name", default="BasicMotions")
    ap.add_argument("--anom-frac", type=float, default=0.3)
    ap.add_argument("--magnitude", type=float, default=4.0)
    ap.add_argument("--no-text", action="store_true")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    train_args = ckpt["args"]

    train_ds = UEADataset(args.uea_name, split="train")
    test_ds = UEADataset(args.uea_name, split="test")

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
        max_len=max(train_ds.T, test_ds.T),
    ).to(device)
    encoder.load_state_dict(ckpt["model"], strict=False)
    encoder.eval()

    Xte_corrupt, labels = inject_anomalies(
        test_ds.X, frac=args.anom_frac, magnitude=args.magnitude
    )

    train_emb = embed(encoder, train_ds.X, desc, device)
    test_emb = embed(encoder, Xte_corrupt, desc, device)

    mu = train_emb.mean(dim=0, keepdim=True)
    scores = (test_emb - mu).pow(2).sum(dim=-1).sqrt()  # L2 distance from train mean

    auc = roc_auc(scores, labels)
    print(
        f"{args.uea_name} anomaly detection "
        f"(injected frac={args.anom_frac}, magnitude={args.magnitude}): "
        f"ROC-AUC={auc:.4f}"
    )


if __name__ == "__main__":
    main()
