"""SPARC-EEG: coherent accumulation and residual spatial whitening."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch

from .models import SpectralOpenWatermarkNet

__all__ = ["SpectralOpenWatermarkNet", "build_model", "load_pretrained"]
ROOT = Path(__file__).resolve().parents[2]


def build_model(config: dict) -> SpectralOpenWatermarkNet:
    """Build an untrained receiver. The paper inference mode is the default."""
    if config.get("architecture", "spectral_pair") != "spectral_pair":
        raise ValueError("Expected the spectral_pair architecture.")
    return SpectralOpenWatermarkNet(
        payload_bits=int(config.get("payload_bits", 32)),
        sample_rate=160,
        frame_samples=int(config.get("frame_samples", 320)),
        strength=float(config.get("max_strength", 0.04)),
        start_hz=float(config.get("start_hz", 6.0)),
        accumulation=config.get("accumulation", "coherent_whitened"),
    )


def load_pretrained(device: torch.device | str = "cpu") -> SpectralOpenWatermarkNet:
    """Check the released weights and load the paper receiver in evaluation mode."""
    config = json.loads((ROOT / "configs/paper_receiver.json").read_text(encoding="utf-8"))
    path = ROOT / config["checkpoint"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != config["checkpoint_sha256"]:
        raise ValueError(f"Checkpoint SHA-256 mismatch for {path.name}")
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = build_model(config)
    model.load_state_dict(state["model"], strict=True)
    return model.to(device).eval()
