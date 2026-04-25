from __future__ import annotations

import csv
import os
import urllib.request
from pathlib import Path
from typing import Iterator

import torch
from torch.utils.data import DataLoader, Dataset


class SyntheticMultivariate(Dataset):
    """Toy generator: each channel is a distinct sinusoid + noise, paired with a
    textual description. Useful to smoke-test the pipeline before wiring UEA."""

    def __init__(
        self,
        n_samples: int = 2048,
        n_channels: int = 6,
        seq_len: int = 256,
        seed: int = 0,
    ):
        self.n = n_samples
        self.C = n_channels
        self.T = seq_len
        g = torch.Generator().manual_seed(seed)
        self.freqs = torch.rand(n_channels, generator=g) * 0.2 + 0.02
        self.phases = torch.rand(n_samples, n_channels, generator=g) * 6.2832
        self.noise = torch.randn(n_samples, n_channels, seq_len, generator=g) * 0.1

    @property
    def descriptions(self) -> list[str]:
        return [f"sinusoidal sensor at frequency {float(f):.3f} Hz" for f in self.freqs]

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, i: int) -> torch.Tensor:
        t = torch.arange(self.T, dtype=torch.float32)
        base = torch.sin(self.freqs[:, None] * t[None, :] * 6.2832 + self.phases[i][:, None])
        return base + self.noise[i]


class UEADataset(Dataset):
    """Multivariate UEA classification archive loaded via aeon.

    Channel descriptions default to ``"{name} channel {i}"``; pass real names
    to actually exercise CHARM's description-conditioning.
    """

    def __init__(
        self,
        name: str,
        split: str = "train",
        descriptions: list[str] | None = None,
    ):
        try:
            from aeon.datasets import load_classification
        except ImportError as e:  # pragma: no cover
            raise ImportError(
                "UEADataset requires aeon. Install with `pip install 'charm[uea]'`."
            ) from e

        result = load_classification(name=name, split=split)
        X, y = result[0], result[1]

        self.X = torch.as_tensor(X, dtype=torch.float32)
        labels = sorted(set(y.tolist()))
        label_to_idx = {lbl: i for i, lbl in enumerate(labels)}
        self.y = torch.tensor([label_to_idx[lbl] for lbl in y.tolist()], dtype=torch.long)
        self.label_names = labels

        self.name = name
        self.C = self.X.shape[1]
        self.T = self.X.shape[-1]
        if descriptions is not None and len(descriptions) != self.C:
            raise ValueError(f"expected {self.C} descriptions, got {len(descriptions)}")
        self.descriptions = descriptions or [f"{name} channel {i}" for i in range(self.C)]

    def __len__(self) -> int:
        return self.X.shape[0]

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.X[i], self.y[i]


# --- ETT (Electricity Transformer Temperature) ----------------------------

ETT_URLS = {
    "ETTh1": "https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTh1.csv",
    "ETTh2": "https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTh2.csv",
    "ETTm1": "https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTm1.csv",
    "ETTm2": "https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTm2.csv",
}

ETT_DESCRIPTIONS = [
    "high useful load on the electricity transformer",
    "high useless load on the electricity transformer",
    "middle useful load on the electricity transformer",
    "middle useless load on the electricity transformer",
    "low useful load on the electricity transformer",
    "low useless load on the electricity transformer",
    "oil temperature of the electricity transformer (target)",
]

# Standard Informer/Autoformer split: 12 / 4 / 4 months.
_ETTH = (12 * 30 * 24, 16 * 30 * 24)
_ETTM = (12 * 30 * 24 * 4, 16 * 30 * 24 * 4)
ETT_SPLITS = {"ETTh1": _ETTH, "ETTh2": _ETTH, "ETTm1": _ETTM, "ETTm2": _ETTM}


def _ett_cache_dir() -> Path:
    d = Path(os.environ.get("CHARM_DATA_DIR", str(Path.home() / ".charm_data"))) / "ett"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _download_ett(name: str) -> Path:
    if name not in ETT_URLS:
        raise ValueError(f"unknown ETT dataset: {name!r}")
    path = _ett_cache_dir() / f"{name}.csv"
    if not path.exists():
        with urllib.request.urlopen(ETT_URLS[name], timeout=60) as resp:
            path.write_bytes(resp.read())
    return path


def _load_ett_csv(path: Path) -> torch.Tensor:
    rows: list[list[float]] = []
    with open(path, newline="") as f:
        reader = csv.reader(f)
        next(reader)  # header: date, HUFL, HULL, MUFL, MULL, LUFL, LULL, OT
        for row in reader:
            rows.append([float(x) for x in row[1:]])
    return torch.tensor(rows, dtype=torch.float32)  # (T_total, 7)


class ETTDataset(Dataset):
    """ETT forecasting archive sliced into overlapping windows.

    Standardised with **train-split** statistics (so val/test see the train
    distribution as the encoder did). Returns ``(C, seq_len)`` windows.
    """

    def __init__(
        self,
        name: str,
        split: str,
        seq_len: int,
        stride: int = 1,
        descriptions: list[str] | None = None,
    ):
        path = _download_ett(name)
        data = _load_ett_csv(path)  # (T_total, 7)
        train_end, val_end = ETT_SPLITS[name]

        mu = data[:train_end].mean(dim=0)
        sigma = data[:train_end].std(dim=0).clamp_min(1e-8)
        data = (data - mu) / sigma

        if split == "train":
            data = data[:train_end]
        elif split == "val":
            data = data[train_end:val_end]
        elif split == "test":
            data = data[val_end:]
        else:
            raise ValueError(split)

        self.name = name
        self.split = split
        self.data = data
        self.seq_len = seq_len
        self.stride = stride
        self.C = data.shape[1]
        self.T = seq_len
        self.mu = mu
        self.sigma = sigma
        self.descriptions = descriptions or ETT_DESCRIPTIONS
        self._X: torch.Tensor | None = None

    def __len__(self) -> int:
        return max(0, (self.data.shape[0] - self.seq_len) // self.stride + 1)

    def __getitem__(self, i: int) -> torch.Tensor:
        start = i * self.stride
        return self.data[start : start + self.seq_len].t().contiguous()

    @property
    def X(self) -> torch.Tensor:
        if self._X is None:
            self._X = torch.stack([self[i] for i in range(len(self))])
        return self._X


class MixedLoader:
    """Foundation-model style mixer over multiple sources. Each step samples one
    source loader (proportional to ``weights``, default = uniform), draws a
    batch from it, and yields ``(batch, desc)``. Different sources may have
    different channel counts, sequence lengths, and channel descriptions —
    CHARM's description-conditioning is what lets the same encoder serve all
    of them.
    """

    def __init__(
        self,
        loaders: list[DataLoader],
        descs: list[torch.Tensor | None],
        weights: list[float] | None = None,
        steps_per_epoch: int | None = None,
    ):
        if len(loaders) != len(descs):
            raise ValueError("loaders and descs must align")
        self.loaders = loaders
        self.descs = descs
        if weights is None:
            weights = [1.0] * len(loaders)
        w = torch.tensor(weights, dtype=torch.float32)
        self.probs = (w / w.sum()).tolist()
        self.steps_per_epoch = steps_per_epoch or sum(len(l) for l in loaders)

    def __iter__(self) -> Iterator[tuple[object, torch.Tensor | None]]:
        iters = [iter(l) for l in self.loaders]
        probs = torch.tensor(self.probs)
        for _ in range(self.steps_per_epoch):
            i = int(torch.multinomial(probs, 1).item())
            try:
                batch = next(iters[i])
            except StopIteration:
                iters[i] = iter(self.loaders[i])
                batch = next(iters[i])
            yield batch, self.descs[i]

    def __len__(self) -> int:
        return self.steps_per_epoch


_MASK_KINDS = ("causal", "smoothing", "channel_subset")


def make_mask(
    shape: tuple[int, int, int],
    kind: str = "causal",
    frac: float = 0.25,
    channel_frac: float = 0.5,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Boolean mask (B, C, T), True at positions hidden from the online encoder.

    Kinds (paper §3.4 perturbation menu):
      - causal:           hide a frac-tail of the sequence on every channel
      - smoothing:        hide a random contiguous frac-window inside every channel
      - channel_subset:   hide a random window in a random subset of channels
      - mixed:            sample one of the above per sample
    """
    B, C, T = shape
    if kind == "mixed":
        out = torch.zeros(B, C, T, dtype=torch.bool)
        for b in range(B):
            k = _MASK_KINDS[int(torch.randint(0, 3, (1,), generator=generator).item())]
            out[b] = make_mask(
                (1, C, T), kind=k, frac=frac, channel_frac=channel_frac, generator=generator
            )[0]
        return out

    out = torch.zeros(B, C, T, dtype=torch.bool)
    n_t = max(1, int(T * frac))

    if kind == "causal":
        out[..., -n_t:] = True
    elif kind == "smoothing":
        for b in range(B):
            start = int(torch.randint(0, T - n_t + 1, (1,), generator=generator).item())
            out[b, :, start : start + n_t] = True
    elif kind == "channel_subset":
        n_c = max(1, int(C * channel_frac))
        for b in range(B):
            chans = torch.randperm(C, generator=generator)[:n_c]
            start = int(torch.randint(0, T - n_t + 1, (1,), generator=generator).item())
            out[b, chans, start : start + n_t] = True
    else:
        raise ValueError(f"unknown mask kind: {kind!r}")
    return out
