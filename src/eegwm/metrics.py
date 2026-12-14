from __future__ import annotations

import torch


def bit_accuracy(logits: torch.Tensor, message: torch.Tensor) -> torch.Tensor:
    prediction = (logits >= 0).to(message.dtype)
    return (prediction == message).to(torch.float32).mean()


def signal_metrics(x: torch.Tensor, marked: torch.Tensor) -> dict[str, float]:
    dims = tuple(range(1, x.ndim))
    noise_power = (marked - x).square().mean(dim=dims).clamp_min(1e-12)
    signal_power = x.square().mean(dim=dims).clamp_min(1e-12)
    dynamic_range = (x.amax(dim=dims) - x.amin(dim=dims)).clamp_min(1e-6)
    snr = 10.0 * torch.log10(signal_power / noise_power)
    psnr = 10.0 * torch.log10(dynamic_range.square() / noise_power)
    return {
        "snr_db": float(snr.mean().item()),
        "psnr_db": float(psnr.mean().item()),
        "mse": float(noise_power.mean().item()),
    }
