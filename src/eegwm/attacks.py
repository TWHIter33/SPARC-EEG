from __future__ import annotations

import random
from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class AttackConfig:
    sample_rate: int = 160
    max_noise_std: float = 0.08
    max_packet_fraction: float = 0.30
    min_channel_keep: float = 0.40


def fft_bandpass(x: torch.Tensor, low: float, high: float, fs: int) -> torch.Tensor:
    spectrum = torch.fft.rfft(x, dim=-1)
    freq = torch.fft.rfftfreq(x.shape[-1], d=1.0 / fs).to(x.device)
    mask = ((freq >= low) & (freq <= high)).to(x.dtype)[None, None, :]
    return torch.fft.irfft(spectrum * mask, n=x.shape[-1], dim=-1)


def resample_roundtrip(x: torch.Tensor, factor: float) -> torch.Tensor:
    target = max(16, int(round(x.shape[-1] * factor)))
    down = F.interpolate(x, size=target, mode="linear", align_corners=False)
    return F.interpolate(down, size=x.shape[-1], mode="linear", align_corners=False)


def packet_mask(x: torch.Tensor, fraction: float, blocks: int = 2) -> torch.Tensor:
    if fraction <= 0:
        return x
    length = x.shape[-1]
    block_len = max(1, int(length * fraction / blocks))
    mask = torch.ones_like(x)
    for _ in range(blocks):
        start = random.randint(0, max(0, length - block_len))
        mask[..., start:start + block_len] = 0
    return x * mask


def drop_channels(x: torch.Tensor, keep_fraction: float) -> tuple[torch.Tensor, torch.Tensor]:
    b, c, _ = x.shape
    keep = torch.rand(b, c, device=x.device) < keep_fraction
    # Retain at least one channel for every item.
    missing = ~keep.any(dim=1)
    if missing.any():
        keep[missing, 0] = True
    return x * keep.unsqueeze(-1), keep


def quantize_ste(x: torch.Tensor, bits: int = 10, limit: float = 8.0) -> torch.Tensor:
    levels = float(2 ** bits - 1)
    clipped = x.clamp(-limit, limit)
    quantized = torch.round((clipped + limit) / (2 * limit) * levels) / levels * (2 * limit) - limit
    return x + (quantized - x).detach()


class OpenWorldAttack:
    def __init__(self, config: AttackConfig | None = None):
        self.config = config or AttackConfig()

    def __call__(self, x: torch.Tensor, severity: float = 1.0) -> tuple[torch.Tensor, torch.Tensor]:
        severity = float(max(0.0, min(1.0, severity)))
        out = x
        # Shift changes the detector's frame origin without changing content.
        if random.random() < 0.70 * severity:
            max_shift = max(1, int(0.9 * self.config.sample_rate * severity))
            out = torch.roll(out, random.randint(-max_shift, max_shift), dims=-1)
        if random.random() < 0.65 * severity:
            factor = random.choice([0.50, 0.625, 0.80, 1.25])
            out = resample_roundtrip(out, factor)
        if random.random() < 0.50 * severity:
            out = fft_bandpass(out, 4.0, 40.0, self.config.sample_rate)
        if random.random() < 0.55 * severity:
            std = random.uniform(0.005, self.config.max_noise_std * severity)
            out = out + torch.randn_like(out) * std
        if random.random() < 0.55 * severity:
            fraction = random.uniform(0.05, self.config.max_packet_fraction * severity)
            out = packet_mask(out, fraction=fraction, blocks=random.choice([1, 2, 3]))
        if out.shape[1] > 1 and random.random() < 0.45 * severity:
            out = out - out.mean(dim=1, keepdim=True)
        if random.random() < 0.40 * severity:
            out = out * random.uniform(0.7, 1.3)
        if random.random() < 0.30 * severity:
            out = quantize_ste(out, bits=random.choice([8, 10, 12]))
        if out.shape[1] > 1 and random.random() < 0.65 * severity:
            keep_fraction = random.uniform(self.config.min_channel_keep, 0.9)
            out, channel_mask = drop_channels(out, keep_fraction)
        else:
            channel_mask = torch.ones(out.shape[:2], dtype=torch.bool, device=out.device)
        return out, channel_mask


def named_attack(x: torch.Tensor, name: str, fs: int = 160) -> tuple[torch.Tensor, torch.Tensor]:
    mask = torch.ones(x.shape[:2], dtype=torch.bool, device=x.device)
    if name == "clean":
        return x, mask
    if name == "shift_0.75s":
        return torch.roll(x, int(round(0.75 * fs)), dims=-1), mask
    if name == "resample_50":
        return resample_roundtrip(x, 0.5), mask
    if name == "bandpass_4_40":
        return fft_bandpass(x, 4.0, 40.0, fs), mask
    if name == "noise_0.08":
        generator = torch.Generator(device=x.device).manual_seed(2026)
        return x + torch.randn(x.shape, generator=generator, device=x.device, dtype=x.dtype) * 0.08, mask
    if name == "packet_25":
        return packet_mask(x, 0.25, blocks=2), mask
    if name == "channels_50":
        keep = max(1, x.shape[1] // 2)
        mask[:, keep:] = False
        return x * mask.unsqueeze(-1), mask
    if name == "rereference":
        return x - x.mean(dim=1, keepdim=True), mask
    if name == "combined":
        out = torch.roll(x, int(round(0.43 * fs)), dims=-1)
        out = resample_roundtrip(out, 0.625)
        out = fft_bandpass(out, 4.0, 40.0, fs)
        out = packet_mask(out, 0.20, blocks=2)
        if out.shape[1] > 1:
            out = out - out.mean(dim=1, keepdim=True)
            keep = max(1, int(round(out.shape[1] * 0.6)))
            mask[:, keep:] = False
            out = out * mask.unsqueeze(-1)
        return out, mask
    raise KeyError(name)
