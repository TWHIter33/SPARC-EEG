from __future__ import annotations

import math

import torch
from torch import nn
import torch.nn.functional as F


class SpectralPairEncoder(nn.Module):
    """Electrode-indexed frequency-pair code repeated every two seconds.

    Each bit selects one of two adjacent FFT bins. Bit information is carried by
    relative energy. A constant temporal offset preserves the symbol.
    Electrode-specific phases keep the carrier visible after rereferencing.
    """

    def __init__(self, payload_bits: int = 32, sample_rate: int = 160,
                 frame_samples: int = 320, strength: float = 0.04,
                 start_hz: float = 6.0, end_hz: float | None = None):
        super().__init__()
        if frame_samples / sample_rate != 2.0:
            raise ValueError("spectral pair encoder currently expects two-second frames")
        resolution = sample_rate / frame_samples
        start_bin = int(round(start_hz / resolution))
        if end_hz is None:
            start_bins = torch.arange(start_bin, start_bin + payload_bits * 2, 2)
        else:
            max_start = int(round(end_hz / resolution)) - 1
            start_bins = torch.linspace(start_bin, max_start, payload_bits).round().long()
            if torch.unique(start_bins).numel() != payload_bits:
                raise ValueError("requested payload does not fit the shared frequency span")
        bins = torch.stack((start_bins, start_bins + 1), dim=1)
        final_bin = int(bins.max())
        if final_bin >= frame_samples // 2:
            raise ValueError("payload frequency pairs exceed Nyquist")
        self.payload_bits = payload_bits
        self.sample_rate = sample_rate
        self.frame_samples = frame_samples
        self.register_buffer("embedding_strength", torch.tensor(float(strength)))
        self.register_buffer("pair_bins", bins)
        self.bit_amplitude_logits = nn.Parameter(torch.zeros(payload_bits))

    @property
    def strength(self) -> torch.Tensor:
        return self.embedding_strength

    def forward(self, x: torch.Tensor, message: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b, c, t = x.shape
        if message.shape != (b, self.payload_bits):
            raise ValueError(f"Expected a payload of shape ({b}, {self.payload_bits})")
        length = self.frame_samples
        frames = int(math.ceil(t / length))
        padded = frames * length
        time = torch.arange(padded, device=x.device, dtype=x.dtype) / self.sample_rate
        frequencies = self.pair_bins.to(x.dtype) * (self.sample_rate / self.frame_samples)
        # Golden-ratio phases are deterministic for arbitrary montage sizes and
        # have a near-zero circular mean across channels.
        channel = torch.arange(c, device=x.device, dtype=x.dtype)
        phase = torch.remainder(channel * 2.0 * math.pi * 0.61803398875, 2.0 * math.pi)
        angles = (
            2.0 * math.pi * frequencies[None, :, :, None] * time[None, None, None, :]
            + phase[:, None, None, None]
        )
        waves = torch.sin(angles)  # C x K x 2 x T
        selector = torch.stack((1.0 - message, message), dim=2)  # B x K x 2
        amplitudes = torch.softmax(self.bit_amplitude_logits, dim=0) * self.payload_bits
        selected = selector[:, None, :, :, None] * waves[None, :, :, :, :]
        carrier = (selected * amplitudes[None, None, :, None, None]).sum(dim=(2, 3))
        rms = carrier.square().mean(dim=-1, keepdim=True).add(1e-8).sqrt()
        residual = carrier / rms * self.strength
        residual = residual[..., :t]
        return x + residual, residual


class SpectralPairDecoder(nn.Module):
    """Decode a constant token. Coherent accumulation assumes gap-free frame timing."""

    def __init__(self, payload_bits: int = 32, sample_rate: int = 160,
                 frame_samples: int = 320, start_hz: float = 6.0,
                 end_hz: float | None = None, *, accumulation: str = "coherent_whitened"):
        super().__init__()
        if accumulation not in ("magnitude", "coherent", "coherent_whitened"):
            raise ValueError(f"Unknown spectral accumulation mode: {accumulation}")
        self.accumulation = accumulation
        self.payload_bits = payload_bits
        self.sample_rate = sample_rate
        self.frame_samples = frame_samples
        resolution = sample_rate / frame_samples
        start_bin = int(round(start_hz / resolution))
        if end_hz is None:
            start_bins = torch.arange(start_bin, start_bin + payload_bits * 2, 2)
        else:
            max_start = int(round(end_hz / resolution)) - 1
            start_bins = torch.linspace(start_bin, max_start, payload_bits).round().long()
        bins = torch.stack((start_bins, start_bins + 1), dim=1)
        self.register_buffer("pair_bins", bins)
        self.log_scale = nn.Parameter(torch.full((payload_bits,), 2.0))
        self.bias = nn.Parameter(torch.zeros(payload_bits))
        self.calibrator = nn.Sequential(
            nn.Linear(payload_bits, payload_bits * 2),
            nn.SiLU(),
            nn.Linear(payload_bits * 2, payload_bits),
        )
        # Start as an analytic pair-energy detector; learn only the residual
        # correction needed for dataset-specific EEG spectral backgrounds.
        nn.init.zeros_(self.calibrator[-1].weight)
        nn.init.zeros_(self.calibrator[-1].bias)

    @staticmethod
    def _spatial_weights(frames: torch.Tensor, folded: torch.Tensor,
                         key: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Estimate a spatial filter from the non-repeating part of the received EEG.

        Subtracting the across-frame mean cancels an exactly repeated token.
        Remove common mode on both data and steering vector so the null direction
        after common-average referencing does not dominate the inverse. Use 1%
        diagonal loading relative to mean variance, and unit response to the code.
        """
        active = mask.to(frames.dtype).unsqueeze(-1)
        count = active.sum(1, keepdim=True).clamp_min(1)

        def center(v):
            return (v - (v * active).sum(1, keepdim=True) / count) * active

        residual = center((frames - folded).flatten(2))
        covariance = residual @ residual.transpose(1, 2) / residual.shape[-1]
        variance = covariance.diagonal(dim1=-2, dim2=-1).sum(1) / count[:, 0, 0]
        eye = torch.eye(frames.size(1), dtype=frames.dtype, device=frames.device)
        loading = (0.01 * variance).clamp_min(1e-7)
        steering = center(torch.view_as_real(key).unsqueeze(0))
        weights = torch.linalg.solve(covariance + loading[:, None, None] * eye, steering)
        gain = (weights * steering).sum((1, 2), keepdim=True)
        weights = torch.where(count > 1, weights / gain.clamp_min(1e-12),
                              torch.view_as_real(key).unsqueeze(0) * active)
        return torch.view_as_complex(weights.contiguous())

    def forward(self, x: torch.Tensor, channel_mask: torch.Tensor | None = None) -> torch.Tensor:
        b, c, t = x.shape
        length = self.frame_samples
        frames = max(1, t // length)
        usable = frames * length
        if t < length:
            raise ValueError("At least one complete two-second frame is required.")
        x = x[..., :usable]
        if channel_mask is None:
            channel_mask = x.std(dim=-1) > 1e-4
        elif channel_mask.shape != (b, c):
            raise ValueError("channel_mask must match the batch and electrode dimensions.")
        unfolded = x.reshape(b, c, frames, length)
        xf = unfolded
        whiten = self.accumulation == "coherent_whitened" and frames > 1
        if self.accumulation != "magnitude" and frames > 1:
            # Each carrier completes an integer number of cycles in one frame.
            # An unknown starting offset therefore rotates all frames equally
            # at each bin. Fold before the FFT by linearity: |mean_r Z_r|,
            # retaining the phase until after both time and spatial reduction.
            xf = unfolded.mean(dim=2, keepdim=True)
            frames = 1
        spectrum = torch.fft.rfft(xf, dim=-1)
        pairs = spectrum[..., self.pair_bins.reshape(-1)].reshape(
            b, c, frames, self.payload_bits, 2
        )
        # Undo the encoder's deterministic channel phase before aggregation.
        # The watermark then adds coherently while native EEG and sensor noise
        # largely cancel. A global time shift adds only a shared phase at each
        # frequency and therefore disappears after taking the magnitude.
        channel = torch.arange(c, device=x.device, dtype=x.dtype)
        phase = torch.remainder(channel * 2.0 * math.pi * 0.61803398875, 2.0 * math.pi)
        phase_key = torch.polar(torch.ones_like(phase), -phase).to(pairs.dtype)
        if whiten:
            weights = self._spatial_weights(unfolded, xf, phase_key, channel_mask)
            coherent = (pairs * weights[:, :, None, None, None]).sum(dim=1)
        else:
            weight = channel_mask.to(x.dtype)[:, :, None, None, None]
            coherent = (pairs * phase_key[None, :, None, None, None] * weight).sum(dim=1)
            coherent = coherent / weight.sum(dim=1).clamp_min(1.0)
        magnitude = coherent.abs().mean(dim=1)
        # Relative adjacent-bin contrast removes spectral slope and global gain.
        feature = (magnitude[..., 1] - magnitude[..., 0]) / (
            magnitude.sum(dim=-1) + 1e-5
        )
        analytic = torch.exp(self.log_scale).clamp_max(100.0) * feature + self.bias
        return analytic + self.calibrator(feature)


class SpectralOpenWatermarkNet(nn.Module):
    """Physics-guided neural EEG watermark with learned spectral calibration."""

    def __init__(self, payload_bits: int = 32, sample_rate: int = 160,
                 frame_samples: int = 320, strength: float = 0.04,
                 start_hz: float = 6.0, end_hz: float | None = None, *,
                 accumulation: str = "coherent_whitened"):
        super().__init__()
        self.encoder = SpectralPairEncoder(
            payload_bits, sample_rate, frame_samples, strength, start_hz, end_hz
        )
        self.decoder = SpectralPairDecoder(
            payload_bits, sample_rate, frame_samples, start_hz, end_hz,
            accumulation=accumulation,
        )

    def embed(self, x: torch.Tensor, message: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.encoder(x, message)

    def decode(self, x: torch.Tensor, channel_mask: torch.Tensor | None = None) -> torch.Tensor:
        return self.decoder(x, channel_mask)

    def decode_at_rate(self, x: torch.Tensor, sample_rate: float,
                       channel_mask: torch.Tensor | None = None) -> torch.Tensor:
        """Decode after canonicalizing an arbitrary recorded sampling rate."""
        if sample_rate <= 0 or x.shape[-1] < 2 * sample_rate:
            raise ValueError("Supply a positive sample rate and at least two seconds.")
        if abs(float(sample_rate) - float(self.encoder.sample_rate)) > 1e-6:
            target = max(
                self.encoder.frame_samples,
                int(round(x.shape[-1] * self.encoder.sample_rate / float(sample_rate))),
            )
            x = F.interpolate(x, size=target, mode="linear", align_corners=False)
        return self.decoder(x, channel_mask)

    def verify_and_restore(
        self, x: torch.Tensor, channel_mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Subtract a decoded carrier for aligned excerpts at the original frame origin only."""
        logits = self.decode(x, channel_mask)
        message = (logits >= 0).to(x.dtype)
        _, estimated_residual = self.encoder(torch.zeros_like(x), message)
        return x - estimated_residual, logits, message

    def forward(self, x: torch.Tensor, message: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        marked, residual = self.embed(x, message)
        return marked, self.decode(marked), residual


def parameter_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
