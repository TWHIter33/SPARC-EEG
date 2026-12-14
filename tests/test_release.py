"""Exercise the shipped configuration and inference contract."""
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from eegwm import build_model, load_pretrained


class PaperReceiverTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.net = load_pretrained()

    def test_inference_defaults(self):
        self.assertFalse(self.net.training)
        self.assertEqual(self.net.decoder.accumulation, "coherent_whitened")
        self.assertEqual(build_model({}).decoder.accumulation, "coherent_whitened")
        self.assertEqual(self.net.encoder.frame_samples, 320)
        self.assertEqual(self.net.encoder.sample_rate, 160)

    @torch.inference_mode()
    def test_released_weights(self):
        x = torch.zeros(2, 22, 640)
        bits = torch.arange(64).reshape(2, 32).remainder(2).float()
        bits[1] = 1 - bits[0]
        marked, residual = self.net.embed(x, bits)
        self.assertAlmostEqual(residual.square().mean().sqrt().item(), 0.04, places=6)
        self.assertTrue(torch.equal(self.net.decode(marked) >= 0, bits.bool()))

    def test_input_dimensions(self):
        x = torch.zeros(1, 22, 640)
        with self.assertRaisesRegex(ValueError, "payload"):
            self.net.embed(x, torch.ones(1, 31))
        with self.assertRaisesRegex(ValueError, "channel_mask"):
            self.net.decode(x, torch.ones(1, 11, dtype=torch.bool))
        with self.assertRaisesRegex(ValueError, "frame"):
            self.net.decode(x[..., :319])
        with self.assertRaisesRegex(ValueError, "sample rate"):
            self.net.decode_at_rate(x, 0)


if __name__ == "__main__":
    unittest.main()
