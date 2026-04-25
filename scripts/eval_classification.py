"""Linear-probe classification eval on a UEA dataset.

Loads a CHARM checkpoint, freezes the encoder, mean-pools embeddings over time
and concatenates over channels, then fits a linear classifier on the train split
and reports test accuracy.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from charm.data import UEADataset
from charm.model import CHARM


@torch.no_grad()
def embed_dataset(
    encoder: nn.Module,
    ds: UEADataset,
    desc: torch.Tensor | None,
    device: str,
    batch_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    feats: list[torch.Tensor] = []
    labels: list[torch.Tensor] = []
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False)
    for x, y in dl:
        x = x.to(device)
        emb, _ = encoder(x, desc)             # (B, C, T, H)
        pooled = emb.mean(dim=2).flatten(1)    # (B, C*H)
        feats.append(pooled.cpu())
        labels.append(y)
    return torch.cat(feats), torch.cat(labels)


def fit_linear_probe(
    Xtr: torch.Tensor,
    ytr: torch.Tensor,
    Xte: torch.Tensor,
    yte: torch.Tensor,
    epochs: int = 200,
    lr: float = 1e-2,
    weight_decay: float = 1e-4,
    batch_size: int = 64,
) -> float:
    n_classes = int(max(ytr.max().item(), yte.max().item())) + 1
    clf = nn.Linear(Xtr.shape[1], n_classes)
    opt = torch.optim.AdamW(clf.parameters(), lr=lr, weight_decay=weight_decay)
    for _ in range(epochs):
        idx = torch.randperm(Xtr.shape[0])
        for i in range(0, len(idx), batch_size):
            b = idx[i : i + batch_size]
            loss = F.cross_entropy(clf(Xtr[b]), ytr[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        return (clf(Xte).argmax(-1) == yte).float().mean().item()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--uea-name", default="BasicMotions")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--probe-epochs", type=int, default=200)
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

    Xtr, ytr = embed_dataset(encoder, train_ds, desc, device, args.batch_size)
    Xte, yte = embed_dataset(encoder, test_ds, desc, device, args.batch_size)

    acc = fit_linear_probe(Xtr, ytr, Xte, yte, epochs=args.probe_epochs)
    print(f"{args.uea_name}: linear-probe test accuracy = {acc:.4f}")


if __name__ == "__main__":
    main()
