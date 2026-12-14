from __future__ import annotations

import torch
import torch.nn.functional as F


def spectral_distance(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    px = torch.fft.rfft(x, dim=-1).abs().square().mean(dim=1)
    py = torch.fft.rfft(y, dim=-1).abs().square().mean(dim=1)
    lx = torch.log1p(px)
    ly = torch.log1p(py)
    return F.smooth_l1_loss(ly, lx)


def correlation_distance(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    if x.shape[1] == 1:
        return x.new_zeros(())
    xn = x - x.mean(dim=-1, keepdim=True)
    yn = y - y.mean(dim=-1, keepdim=True)
    xn = xn / (xn.std(dim=-1, keepdim=True) + 1e-5)
    yn = yn / (yn.std(dim=-1, keepdim=True) + 1e-5)
    cx = torch.bmm(xn, xn.transpose(1, 2)) / x.shape[-1]
    cy = torch.bmm(yn, yn.transpose(1, 2)) / y.shape[-1]
    return F.smooth_l1_loss(cy, cx)


def watermark_loss(
    x: torch.Tensor,
    marked: torch.Tensor,
    message: torch.Tensor,
    clean_logits: torch.Tensor,
    attacked_logits: torch.Tensor,
    bit_clean_weight: float = 1.0,
    bit_attack_weight: float = 2.0,
    mse_weight: float = 200.0,
    spectral_weight: float = 0.10,
    correlation_weight: float = 0.05,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    clean = F.binary_cross_entropy_with_logits(clean_logits, message)
    attacked = F.binary_cross_entropy_with_logits(attacked_logits, message)
    mse = F.mse_loss(marked, x)
    spectral = spectral_distance(x, marked)
    correlation = correlation_distance(x, marked)
    total = (
        bit_clean_weight * clean
        + bit_attack_weight * attacked
        + mse_weight * mse
        + spectral_weight * spectral
        + correlation_weight * correlation
    )
    return total, {
        "total": total.detach(),
        "bit_clean": clean.detach(),
        "bit_attack": attacked.detach(),
        "mse": mse.detach(),
        "spectral": spectral.detach(),
        "correlation": correlation.detach(),
    }
