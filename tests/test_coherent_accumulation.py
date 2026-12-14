"""CPU regression tests for frame accumulation with the existing spectral weights."""
import math
import unittest
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from eegwm import build_model


class CoherentAccumulationTests(unittest.TestCase):
    def setUp(self):
        self.rng = torch.Generator().manual_seed(321)
        config = {"architecture": "spectral_pair", "accumulation": "magnitude"}
        self.legacy = build_model(config).eval()
        self.models = {}
        for mode in ("coherent", "coherent_whitened"):
            model = build_model(dict(config, accumulation=mode)).eval()
            model.load_state_dict(self.legacy.state_dict(), strict=True)
            self.assertEqual(model.decoder.accumulation, mode)
            self.models[mode] = model

    def test_invalid_mode_is_not_silently_ignored(self):
        with self.assertRaisesRegex(ValueError, "accumulation"):
            build_model({"architecture": "spectral_pair", "accumulation": "misspelled"})

    @torch.inference_mode()
    def test_opposite_phase_interference_cancels_only_before_magnitude(self):
        # A tone in the opposite bit slot has higher amplitude in both frames
        # but changes sign. The token retains its phase across the frame boundary.
        x = torch.zeros(1, 22, 640)
        msg = torch.zeros(1, 32)
        carrier, _ = self.legacy.embed(x, msg)
        distractor, _ = self.legacy.embed(x, 1 - msg)
        distractor[..., 320:] *= -1
        received = carrier + 2 * distractor
        self.assertTrue((self.legacy.decode(received) > 0).all())
        self.assertTrue((self.models["coherent"].decode(received) < 0).all())

    @torch.inference_mode()
    def test_single_frame_matches_legacy(self):
        self.assertEqual(self.legacy.decoder.accumulation, "magnitude")
        x = torch.randn(2, 10, 320, generator=self.rng)
        mask = torch.rand(2, 10, generator=self.rng) > .3
        expected = self.legacy.decode(x, mask)
        for mode, model in self.models.items():
            with self.subTest(mode=mode):
                torch.testing.assert_close(model.decode(x, mask), expected, rtol=0, atol=0)

    @torch.inference_mode()
    def test_complex_frame_mean_matches_direct_fft(self):
        # Reference transforms each full frame separately and discards the trailing 19 samples.
        net = self.models["coherent"].double()
        d = net.decoder
        d.calibrator[-1].weight.normal_(std=.05, generator=self.rng)
        x = torch.randn(2, 9, 5 * 320 + 19, dtype=torch.float64, generator=self.rng)
        mask = torch.rand(2, 9, generator=self.rng) > .35
        fft = torch.fft.rfft(x.unfold(-1, 320, 320))
        phase = 2 * math.pi * .61803398875 * torch.arange(9, dtype=x.dtype)
        key = mask * torch.exp(-1j * phase)
        z = (fft * key[:, :, None, None]).sum(1).mean(1) / mask.sum(1, keepdim=True)
        lo, hi = z[:, d.pair_bins].abs().unbind(-1)
        feature = (hi - lo) / (hi + lo + 1e-5)
        expected = d.log_scale.exp() * feature + d.bias + d.calibrator(feature)
        torch.testing.assert_close(net.decode(x, mask), expected, rtol=1e-10, atol=1e-10)

    @torch.inference_mode()
    def test_unknown_offset_half_channels_rereference_and_80_hz(self):
        message = torch.randint(2, (2, 32), generator=self.rng).float()
        marked, _ = self.legacy.embed(torch.zeros(2, 22, 8 * 160), message)
        crop = torch.stack([row[:, start:start + 6 * 160]
                            for row, start in zip(marked, (37, 189))])
        mask = torch.zeros(2, 22, dtype=torch.bool)
        for row in mask:
            row[torch.randperm(22, generator=self.rng)[:11]] = True
        active = mask.unsqueeze(-1)
        mean = (crop * active).sum(1, keepdim=True) / active.sum(1, keepdim=True)
        rx = F.interpolate((crop - mean) * active, size=6 * 80, mode="linear", align_corners=False)
        for mode, model in self.models.items():
            with self.subTest(mode=mode):
                logits = model.decode_at_rate(rx, 80, mask)
                self.assertTrue(torch.equal(logits >= 0, message.bool()))

    @torch.inference_mode()
    def test_whitening_is_per_record_and_ignores_missing_channels(self):
        net = self.models["coherent_whitened"].double()
        x = torch.randn(4, 8, 960, dtype=torch.float64, generator=self.rng)
        mask = torch.zeros(4, 8, dtype=torch.bool)
        mask[1, 3] = True
        mask[2, ::2] = True
        mask[3] = True
        zeroed = x * mask.unsqueeze(-1)
        out = net.decode(x, mask)
        self.assertTrue(torch.isfinite(out).all())
        single = torch.cat([net.decode(row[None]) for row in zeroed])
        torch.testing.assert_close(out, single)
        # Common mode must cancel even if it dominates the unprojected covariance.
        common = torch.randn(1, 1, 960, dtype=x.dtype, generator=self.rng)
        torch.testing.assert_close(net.decode(x[2:] + 10 * common, mask[2:]), out[2:])


if __name__ == "__main__":
    unittest.main()
