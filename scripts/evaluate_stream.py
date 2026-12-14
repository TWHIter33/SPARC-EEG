"""Reproduce the paper's eight-second, 32-bit PhysioNet R12 comparisons."""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.signal import butter, resample_poly, sosfiltfilt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from eegwm import load_pretrained

RATE, FRAME, LENGTH, BITS = 160, 320, 1280, 32
GROUPS = {"primary": range(91, 110), "independent": range(76, 91)}
MAIN = "coherent_whitened"
RECEIVERS = ("magnitude", "coherent", "magnitude_whitened", MAIN)

# Fixed random inputs, in participant order, most significant bit first.
# Generated with torch.randint(0, 2, (1, 32), dtype=torch.float32) on CUDA.
# CPU and CUDA generators use different streams even with the same seed.
PAYLOADS = {
    "primary": (
        0xBC888B53, 0x9B420D20, 0x275292F9, 0xA773F185, 0x45DA7DF4,
        0x5516E0C7, 0x3E156E98, 0x0588A317, 0xB5647B6F, 0x22AF96F0,
        0x5726E3CC, 0x45B27692, 0x28ED81AC, 0x12391158, 0xD4432711,
        0x8F105747, 0x99D30075, 0x176B40D3, 0xD8273F98,
    ),
    "independent": (
        0xC74B5A1D, 0xC4420A3C, 0x2D5C6553, 0x3E6A455B, 0x41469760,
        0xD8B3B8C9, 0xD4B053E1, 0x05AAD65E, 0x8203B806, 0x9BCA3496,
        0x16310EAD, 0x5DB4A0A9, 0x8DC447CB, 0x8ACCEF10, 0x9F1AFA64,
    ),
}


def find_recordings(root: Path, groups: list[str]) -> dict[int, Path]:
    """Accept either the top-level dataset directory or a nested PhysioNet copy."""
    if not root.is_dir():
        raise FileNotFoundError(f"Not a dataset directory: {root}")
    wanted = {f"S{s:03d}R12.EDF": s for group in groups for s in GROUPS[group]}
    found = {}
    for path in root.rglob("*"):
        subject = wanted.get(path.name.upper())
        if subject is not None and path.is_file():
            if subject in found:
                raise ValueError(f"Two copies of {path.name}. Specify one dataset version.")
            found[subject] = path
    missing = [name for name, subject in wanted.items() if subject not in found]
    if missing:
        raise FileNotFoundError("Missing R12 files: " + ", ".join(missing))
    return found


def preprocess(path: Path) -> tuple[torch.Tensor, int]:
    """Filter the full run at its native rate, then calibrate on its first 8 s."""
    import mne

    with mne.io.read_raw_edf(path, preload=True, verbose="ERROR") as raw:
        raw.pick("eeg")
        rate = int(round(raw.info["sfreq"]))
        x = raw.get_data() * 1e6  # V to microvolts
    if x.shape[0] != 64 or rate not in (128, 160) or not np.isfinite(x).all():
        raise ValueError(f"Expected 64 finite EEG channels at 128 or 160 Hz in {path.name}")
    sos = butter(4, [0.5, 45.0], fs=rate, btype="bandpass", output="sos")
    x = sosfiltfilt(sos, x, axis=-1).astype(np.float32)
    if rate != RATE:
        divisor = math.gcd(rate, RATE)
        x = resample_poly(x, RATE // divisor, rate // divisor, axis=-1).astype(np.float32)
    calibration = x[:, :LENGTH]
    x = (x - calibration.mean(1, keepdims=True)) / (calibration.std(1, keepdims=True) + 1e-6)
    return torch.from_numpy(np.ascontiguousarray(x.clip(-8, 8))), rate


def window_starts(group: str, subject: int, samples: int) -> np.ndarray:
    if group == "primary":
        # Strength 0.04 occupies index 2 in the original strength sweep.
        rng = np.random.default_rng(120000 + 101 * subject + 17 * 2 + LENGTH)
        starts = rng.choice(samples - LENGTH + 1, 24, replace=False)
        starts[starts % FRAME == 0] += 1
        starts.sort()
    else:
        rng = np.random.default_rng(324000 + subject)
        first = LENGTH + rng.integers(1, FRAME)
        starts = first + np.arange(12) * LENGTH
    if starts[-1] + LENGTH > samples or len(set(starts)) != len(starts) or (starts % FRAME == 0).any():
        raise ValueError(f"Cannot construct the published windows for S{subject:03d}")
    return starts


def transform(clips: torch.Tensor, mask_seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Keep 32 electrode identities, rereference over those 32 and sample at 80 Hz."""
    keep = torch.randperm(64, generator=torch.Generator().manual_seed(mask_seed))[:32]
    mask = torch.zeros(clips.shape[:2], dtype=torch.bool, device=clips.device)
    mask[:, keep.to(clips.device)] = True
    active = mask.unsqueeze(-1)
    avg = (clips * active).sum(1, keepdim=True) / 32
    received = F.interpolate((clips - avg) * active, size=LENGTH // 2, mode="linear", align_corners=False)
    return received, mask


def whitened_magnitudes(decoder, received, mask):
    """Table 2 control: apply the main filter before averaging per-frame magnitudes."""
    x = F.interpolate(received, size=LENGTH, mode="linear", align_corners=False)
    frames = x.unflatten(-1, (-1, FRAME))
    phase = torch.arange(x.size(1), device=x.device, dtype=x.dtype) * 2 * math.pi * 0.61803398875
    key = torch.polar(torch.ones_like(phase), -phase.remainder(2 * math.pi))
    weights = decoder._spatial_weights(frames, frames.mean(2, keepdim=True), key, mask)
    pairs = torch.fft.rfft(frames, dim=-1)[..., decoder.pair_bins]
    mag = (pairs * weights[:, :, None, None, None]).sum(1).abs().mean(1)
    h = (mag[..., 1] - mag[..., 0]) / (mag.sum(-1) + 1e-5)
    return decoder.log_scale.exp().clamp_max(100.0) * h + decoder.bias + decoder.calibrator(h)


def evaluate_subject(models, device, path, group, subject, payload):
    x, rate = preprocess(path)
    starts = window_starts(group, subject, x.shape[-1])
    mask_seed = (130000 if group == "primary" else 326000) + subject
    message_seed = (110000 if group == "primary" else 325000) + subject
    message = torch.tensor([[int(b) for b in f"{payload:032b}"]], dtype=torch.float32, device=device)
    if device.type == "cuda":
        gen = torch.Generator(device=device).manual_seed(message_seed)
        drawn = torch.randint(2, (1, BITS), generator=gen, device=device, dtype=torch.float32)
        if not torch.equal(message, drawn):
            print(f"CUDA RNG differs for S{subject:03d}. Using the original payload.", file=sys.stderr)

    # Mark the *whole* recording before taking excerpts. Every chunk spans four
    # complete carrier periods apart from the potentially shorter final chunk.
    marked = torch.cat([models[MAIN].embed(part[None].to(device), message)[0][0]
                        for part in x.split(LENGTH, dim=1)], dim=1)
    clips = torch.stack([marked[:, start:start + LENGTH] for start in starts])
    received, mask = transform(clips, mask_seed)
    scores = {}
    for mode in RECEIVERS:
        if mode == "magnitude_whitened":
            if group == "independent":  # Three receivers in the independent experiment.
                continue
            logits = whitened_magnitudes(models[MAIN].decoder, received, mask)
        else:
            logits = models[mode].decode_at_rate(received, 80, mask)
        if not torch.isfinite(logits).all():
            raise ValueError(f"Non-finite {mode} logits for S{subject:03d}")
        scores[mode] = ((logits >= 0) == message.bool()).sum(-1).cpu().numpy()
    details = dict(subject=subject, native_rate=rate, starts=starts.tolist(), payload=f"{payload:08X}",
                   message_seed=message_seed, mask_seed=mask_seed,
                   retained_indices=mask[0].nonzero().flatten().tolist())
    return scores, details


def summarize(group, subject_scores):
    """Bootstrap participants. All receivers use the same participants in every resample."""
    rng = np.random.default_rng(20261213)
    n = len(subject_scores)
    draws = rng.integers(0, n, (20000, n))

    def interval(values):
        return np.percentile(values[draws].mean(axis=1) * 100, [2.5, 97.5]).tolist()

    uniform = np.stack([s["magnitude"] == BITS for s in subject_scores])
    for mode in subject_scores[0]:
        counts = np.stack([s[mode] for s in subject_scores])
        exact = counts == BITS
        rates = exact.mean(axis=1)
        delta = rates - uniform.mean(axis=1)
        low, high = interval(rates)
        lower, upper = interval(delta)
        yield dict(cohort=group, receiver=mode, participants=n, windows=counts.size,
                   hits=int(exact.sum()), correct_bits=int(counts.sum()), ba_pct=counts.mean() * 100 / BITS,
                   er_pct=rates.mean() * 100, er_low_pct=low, er_high_pct=high,
                   gain_pp=delta.mean() * 100, gain_low_pp=lower, gain_high_pp=upper)


def verify(rows):
    """Compare computed scores with published totals only after all predictions are made."""
    expected = {"primary": {"magnitude": (42, 12703), "coherent": (103, 13493),
                            "magnitude_whitened": (427, 14557), MAIN: (448, 14584)},
                "independent": {"magnitude": (27, 5065), "coherent": (50, 5361), MAIN: (173, 5753)}}
    for row in rows:
        target = expected[row["cohort"]][row["receiver"]]
        observed = row["hits"], row["correct_bits"]
        if observed != target:
            raise SystemExit(f"{row['cohort']} {row['receiver']} (hits, correct bits): "
                             f"observed {observed}, expected {target}")
    print("All selected recovery and bit counts match the paper.")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path, help="Directory containing the R12 EDF files")
    parser.add_argument("--cohort", choices=(*GROUPS, "both"), default="both")
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="auto")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "stream")
    parser.add_argument("--verify", action="store_true", help="Check all selected counts against reference totals")
    args = parser.parse_args()
    groups = list(GROUPS) if args.cohort == "both" else [args.cohort]
    paths = find_recordings(args.data_root, groups)
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    torch.set_num_threads(3)
    net = load_pretrained(device)
    if net.decoder.accumulation != MAIN or not math.isclose(net.encoder.strength.item(), 0.04, abs_tol=1e-7):
        raise ValueError("Expected the coherent_whitened receiver at RMS 0.04")
    models = {MAIN: net}
    for mode in ("magnitude", "coherent"):
        models[mode] = copy.deepcopy(net)
        models[mode].decoder.accumulation = mode

    rows, windows = [], []
    manifest = dict(conditions="combined_known_ids", seed=42, draw=0, seconds=8, rms=0.04,
                    rate=RATE, received_rate=80, payload_bits=BITS, bootstrap_seed=20261213,
                    bootstrap_samples=20000, device=str(device), torch_version=str(torch.__version__),
                    numpy_version=np.__version__, recordings={})
    for group in groups:
        subjects = []
        manifest["recordings"][group] = []
        for sid, payload in zip(GROUPS[group], PAYLOADS[group], strict=True):
            scores, details = evaluate_subject(models, device, paths[sid], group, sid, payload)
            subjects.append(scores)
            details["edf_sha256"] = hashlib.sha256(paths[sid].read_bytes()).hexdigest()
            manifest["recordings"][group].append(details)
            for i, start in enumerate(details["starts"]):
                windows.append(dict(cohort=group, subject=sid, start=start,
                                    **{key: int(values[i]) for key, values in scores.items()}))
        for row in summarize(group, subjects):
            rows.append(row)
            print(f"{group:11} {row['receiver']:21} {row['hits']:3}/{row['windows']}  "
                  f"ER {row['er_pct']:6.2f}%  BA {row['ba_pct']:6.2f}%", flush=True)

    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    for name, records in [("summary", rows), ("windows", windows)]:
        with (out / f"{name}.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    (out / "protocol.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    if args.verify:
        verify(rows)


if __name__ == "__main__":
    main()
