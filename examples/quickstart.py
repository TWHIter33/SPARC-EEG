"""Embed and recover one 32-bit identifier on a synthetic CPU input."""
import sys
from pathlib import Path

import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from eegwm import load_pretrained


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    net = load_pretrained()
    rng = torch.Generator().manual_seed(42)
    # Simulated common-mode background plus independent sensor noise.
    background = torch.randn(1, 1, 1600, generator=rng)
    x = background + 0.15 * torch.randn(1, 64, 1600, generator=rng)
    message = torch.randint(2, (1, 32), generator=rng).float()
    marked, residual = net.embed(x, message)

    # Start inside a frame. Preserve channel positions, even for missing electrodes.
    excerpt = marked[..., 137:137 + 8 * 160]
    keep = torch.zeros(1, 64, dtype=torch.bool)
    keep[:, torch.randperm(64, generator=rng)[:32]] = True
    active = keep.unsqueeze(-1)
    reference = (excerpt * active).sum(1, keepdim=True) / active.sum(1, keepdim=True)
    received = F.interpolate((excerpt - reference) * active, size=8 * 80,
                             mode="linear", align_corners=False)
    bits = net.decode_at_rate(received, sample_rate=80, channel_mask=keep) >= 0
    print("Embedded  ", "".join(map(str, message[0].int().tolist())))
    print("Decoded   ", "".join(map(str, bits[0].int().tolist())))
    print(f"Carrier RMS {residual.square().mean().sqrt():.4f}")
    correct = int((bits == message.bool()).sum())
    print(f"Correct bits {correct}/32 on synthetic data")
    if correct != 32:
        raise SystemExit("Unexpected synthetic round-trip error.")


if __name__ == "__main__":
    main()
