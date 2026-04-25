from __future__ import annotations

import copy

import torch
import torch.nn as nn


@torch.no_grad()
def ema_update(target: nn.Module, online: nn.Module, decay: float) -> None:
    for p_t, p_o in zip(target.parameters(), online.parameters()):
        p_t.data.mul_(decay).add_(p_o.data, alpha=1 - decay)


class Predictor(nn.Module):
    def __init__(self, hidden: int, depth: int = 2):
        super().__init__()
        layers: list[nn.Module] = []
        for _ in range(depth):
            layers += [nn.Linear(hidden, hidden), nn.GELU()]
        layers += [nn.Linear(hidden, hidden)]
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def multi_resolution_l1(
    pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    """Paper §3.3 multi-resolution L1: per (t,c), per-time channel mean, global mean."""
    m = mask.unsqueeze(-1).float()
    denom_elems = m.sum().clamp_min(1.0) * pred.shape[-1]
    loss_fine = ((pred - target).abs() * m).sum() / denom_elems

    denom_c = m.sum(dim=1).clamp_min(1.0)
    pred_c = (pred * m).sum(dim=1) / denom_c
    tgt_c = (target * m).sum(dim=1) / denom_c
    loss_mid = (pred_c - tgt_c).abs().mean()

    loss_coarse = (pred.mean(dim=(1, 2)) - target.mean(dim=(1, 2))).abs().mean()
    return loss_fine + loss_mid + loss_coarse


class JEPA(nn.Module):
    def __init__(
        self,
        encoder: nn.Module,
        hidden: int,
        ema_decay: float = 0.996,
        lambda1: float = 0.01,
        lambda2: float = 0.01,
    ):
        super().__init__()
        self.online = encoder
        self.target = copy.deepcopy(encoder)
        for p in self.target.parameters():
            p.requires_grad_(False)
        self.predictor = Predictor(hidden)
        self.ema_decay = ema_decay
        self.lambda1 = lambda1
        self.lambda2 = lambda2

    def ema_step(self) -> None:
        ema_update(self.target, self.online, self.ema_decay)

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        desc: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        x_ctx = x.masked_fill(mask, 0.0)
        ctx, reg = self.online(x_ctx, desc)
        pred = self.predictor(ctx)
        with torch.no_grad():
            tgt, _ = self.target(x, desc)
        loss_ssl = multi_resolution_l1(pred, tgt, mask)
        r1 = reg.get("r1", torch.zeros((), device=x.device))
        r2 = reg.get("r2", torch.zeros((), device=x.device))
        loss = loss_ssl + self.lambda1 * r1 + self.lambda2 * r2
        return {"loss": loss, "ssl": loss_ssl.detach(), "r1": r1.detach(), "r2": r2.detach()}
