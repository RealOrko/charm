from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from charm.data import ETTDataset, MixedLoader, SyntheticMultivariate, UEADataset, make_mask
from charm.jepa import JEPA
from charm.model import CHARM


def _extract_x(batch):
    return batch[0] if isinstance(batch, (tuple, list)) else batch


def _build_sources(args, device: str):
    """Returns (loaders, descs, descriptions_per_src, max_T)."""
    if args.dataset == "synthetic":
        ds = SyntheticMultivariate(
            n_samples=args.n_samples, n_channels=args.n_channels, seq_len=args.seq_len
        )
        return [ds], [ds.descriptions], ds.T

    if args.dataset == "ett":
        names = [n.strip() for n in args.ett_names.split(",") if n.strip()]
        datasets = [
            ETTDataset(n, split="train", seq_len=args.seq_len, stride=args.ett_stride)
            for n in names
        ]
        descriptions = [ds.descriptions for ds in datasets]
        return datasets, descriptions, args.seq_len

    names = [n.strip() for n in args.uea_names.split(",") if n.strip()]
    datasets = [UEADataset(n, split="train") for n in names]
    descriptions = [ds.descriptions for ds in datasets]
    max_T = max(ds.T for ds in datasets)
    return datasets, descriptions, max_T


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["synthetic", "uea", "ett"], default="synthetic")
    ap.add_argument("--uea-names", default="BasicMotions",
                    help="comma-separated UEA dataset names for foundation-style mixing")
    ap.add_argument("--ett-names", default="ETTh1",
                    help="comma-separated ETT names: ETTh1,ETTh2,ETTm1,ETTm2")
    ap.add_argument("--ett-stride", type=int, default=1,
                    help="window stride for ETT pretraining")
    ap.add_argument("--n-samples", type=int, default=2048)
    ap.add_argument("--n-channels", type=int, default=6)
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--n-heads", type=int, default=4)
    ap.add_argument("--n-lags", type=int, default=2)
    ap.add_argument("--tcn-layers", type=int, default=6)
    ap.add_argument("--attn-layers", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lambda1", type=float, default=0.01)
    ap.add_argument("--lambda2", type=float, default=0.01)
    ap.add_argument("--mask-kind",
                    choices=["causal", "smoothing", "channel_subset", "mixed"],
                    default="mixed")
    ap.add_argument("--no-text", action="store_true")
    ap.add_argument("--out", type=Path, default=Path("checkpoints/charm.pt"))
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    datasets, descriptions, max_T = _build_sources(args, device)

    if args.no_text:
        descs: list[torch.Tensor | None] = [None] * len(datasets)
        text_dim = 384
    else:
        from charm.text import encode_channel_descriptions

        descs = [encode_channel_descriptions(d, device=device) for d in descriptions]
        text_dim = descs[0].shape[-1]

    loaders = [
        DataLoader(ds, batch_size=args.batch_size, shuffle=True, drop_last=True)
        for ds in datasets
    ]
    mixer = MixedLoader(loaders, descs)

    encoder = CHARM(
        hidden=args.hidden,
        tcn_layers=args.tcn_layers,
        attn_layers=args.attn_layers,
        n_heads=args.n_heads,
        n_lags=args.n_lags,
        text_dim=text_dim,
        max_len=max_T,
    ).to(device)
    model = JEPA(
        encoder, hidden=args.hidden, lambda1=args.lambda1, lambda2=args.lambda2
    ).to(device)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)

    step = 0
    for epoch in range(args.epochs):
        for batch, desc in mixer:
            x = _extract_x(batch).to(device)
            mask = make_mask(tuple(x.shape), kind=args.mask_kind).to(device)
            out = model(x, mask, desc)
            opt.zero_grad()
            out["loss"].backward()
            opt.step()
            model.ema_step()
            if step % 20 == 0:
                print(
                    f"epoch={epoch} step={step} "
                    f"loss={out['loss'].item():.4f} "
                    f"ssl={out['ssl'].item():.4f} "
                    f"r1={out['r1'].item():.4f} "
                    f"r2={out['r2'].item():.4f}"
                )
            step += 1

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": encoder.state_dict(),
            "args": vars(args),
            "descriptions": descriptions,
        },
        args.out,
    )
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
