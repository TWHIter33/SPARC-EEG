from __future__ import annotations

import unittest
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from eegwm.models import SpectralOpenWatermarkNet


class SpectralWatermarkTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(123)
        self.model = SpectralOpenWatermarkNet(strength=0.10).eval()
        self.message = torch.randint(0, 2, (2, 32), dtype=torch.float32)

    def test_non_aligned_crop_is_decodable(self) -> None:
        clean = torch.zeros(2, 22, 8 * 160)
        marked, _ = self.model.embed(clean, self.message)
        crop = marked[..., 37:37 + 4 * 160]
        prediction = self.model.decode(crop) >= 0
        self.assertTrue(torch.equal(prediction, self.message.bool()))

    def test_known_channel_ids_survive_half_channel_loss(self) -> None:
        clean = torch.zeros(2, 64, 4 * 160)
        marked, _ = self.model.embed(clean, self.message)
        mask = torch.zeros(2, 64, dtype=torch.bool)
        mask[:, ::2] = True
        prediction = self.model.decode(marked * mask.unsqueeze(-1), mask) >= 0
        self.assertTrue(torch.equal(prediction, self.message.bool()))

    def test_decode_after_rate_change(self) -> None:
        clean = torch.zeros(2, 22, 4 * 160)
        marked, _ = self.model.embed(clean, self.message)
        received = F.interpolate(marked, size=4 * 80, mode="linear", align_corners=False)
        prediction = self.model.decode_at_rate(received, 80) >= 0
        self.assertTrue(torch.equal(prediction, self.message.bool()))

    def test_blind_restore_removes_carrier_when_payload_is_correct(self) -> None:
        clean = torch.zeros(2, 22, 4 * 160)
        marked, _ = self.model.embed(clean, self.message)
        restored, _, decoded = self.model.verify_and_restore(marked)
        self.assertTrue(torch.equal(decoded, self.message))
        self.assertLess(float(restored.detach().abs().max()), 1e-5)


if __name__ == "__main__":
    unittest.main()
