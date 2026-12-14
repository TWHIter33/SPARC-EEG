"""Reproduce the SPARC-EEG measurements on aligned four-second test epochs."""
from __future__ import annotations

import argparse
import csv
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from eegwm import load_pretrained
from eegwm.attacks import named_attack
from eegwm.data import CachedEEGDataset

COUNTS = {"bci2a": 1036, "physionet": 286}
# packet_25 consumes two draws before combined. Preserve this order.
CONDITIONS = (
    "clean", "shift_0.75s", "resample_50", "bandpass_4_40", "noise_0.08",
    "packet_25", "channels_50", "rereference", "combined",
)


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def draw_bits(size, seed, device):
    generator = torch.Generator(device=device).manual_seed(seed)
    return torch.randint(2, (size, 32), generator=generator, device=device).float()


def fixed_bits(dataset, device):
    """Use the original CUDA draws on all devices, including CPU."""
    with (ROOT / "configs/fixed_messages.csv").open(encoding="utf-8", newline="") as handle:
        rows = [r for r in csv.DictReader(handle) if r["dataset"] == dataset]
    if [int(r["trial"]) for r in rows] != list(range(COUNTS[dataset])):
        raise ValueError(f"Missing or out-of-order message rows for {dataset}")
    messages = {}
    for strength, key in ((0.06, "comparison_bits"), (0.04, "fidelity_bits")):
        strings = [r[key] for r in rows]
        if any(len(s) != 32 or set(s) - {"0", "1"} for s in strings):
            raise ValueError(f"Invalid {key} in fixed_messages.csv")
        messages[strength] = torch.tensor(
            [list(map(int, s)) for s in strings], dtype=torch.float32, device=device
        )
    return messages


def fidelity(x, marked):
    """Return one value per epoch before any receiver-side transformations."""
    a, b = [signal - signal.mean(-1, keepdim=True) for signal in (x, marked)]
    denom = a.std(-1, unbiased=False) * b.std(-1, unbiased=False)
    mse = (marked - x).square().mean((1, 2))
    span = x.amax((1, 2)) - x.amin((1, 2))
    cov_a, cov_b = [torch.bmm(c, c.transpose(1, 2)) / x.shape[-1] for c in (a, b)]
    norm = torch.linalg.matrix_norm
    values = {
        "mse": mse,
        "waveform_correlation": ((a * b).mean(-1) / denom.clamp_min(1e-8)).mean(1),
        "psnr_db": 10 * torch.log10(span.square() / mse.clamp_min(1e-12)),
        "covariance_relative_error_pct": norm(cov_b - cov_a) / norm(cov_a).clamp_min(1e-8) * 100,
    }
    freq = torch.fft.rfftfreq(x.size(-1), 1 / 160).to(x.device)
    powers = [torch.fft.rfft(s, dim=-1).abs().square() for s in (x, marked)]
    totals = [p[..., (freq >= 0.5) & (freq <= 40)].sum(-1).clamp_min(1e-8) for p in powers]
    for band, low, high in (("delta", 0.5, 4), ("theta", 4, 8), ("alpha", 8, 13),
                            ("beta", 13, 30), ("low_gamma", 30, 40)):
        keep = (freq >= low) & (freq < high)
        u, v = [p[..., keep].sum(-1) / total for p, total in zip(powers, totals)]
        values[f"{band}_relative_power_mae_pp"] = (v - u).abs().mean(1) * 100
    return values


def save_waveform(output, batch, x, marked):
    if int(batch["subject"][0]) != 8 or batch["session"][0] != "T3":
        raise ValueError("Expected S008, T3 at the start of the BCI2a cache")
    # C3 has zero-based index 7 in the BCI2a preprocessing order.
    clean, watermarked = [signal[0, 7].cpu().tolist() for signal in (x, marked)]
    write_csv(output / "round2_waveform.csv", [
        dict(sample=i, time_s=i / 160, clean=c, marked=m, difference=m - c)
        for i, (c, m) in enumerate(zip(clean, watermarked))
    ])


def correct_bits(net, signal, mask, message):
    logits = net.decode(signal, mask)
    if logits.shape != message.shape or not torch.isfinite(logits).all():
        raise ValueError("Invalid decoder output")
    return ((logits >= 0) == message.bool()).sum(1).cpu()


def recovery_row(counts):
    n = len(counts)
    hits = int((counts == 32).sum())
    bits = int(counts.sum())
    return dict(n=n, correct_bits=bits, exact_count=hits, ba=bits / (32 * n), exact=hits / n)


def evaluate(dataset, loader, net, device, args, results):
    messages = fixed_bits(dataset, device)
    ids, scores = [], defaultdict(list)
    quality = {strength: defaultdict(list) for strength in messages}
    for i, batch in enumerate(loader):
        x = batch["x"].to(device)
        ids.extend(batch["subject"].tolist())
        for strength, payloads in messages.items():
            bits = payloads[32 * i:32 * i + len(x)]
            if args.check_messages:
                seed = (91000 if strength == 0.06 else 94000) + i
                if not torch.equal(bits, draw_bits(len(x), seed, device)):
                    raise ValueError(f"CUDA draw differs from archived bits for {dataset}, seed {seed}")
            net.encoder.embedding_strength.fill_(strength)
            marked, _ = net.embed(x, bits)
            for name, values in fidelity(x, marked).items():
                quality[strength][name].append(values.cpu())
            if strength == 0.04:
                if args.waveform and dataset == "bci2a" and i == 0:
                    save_waveform(args.output_dir, batch, x, marked)
                continue
            random.seed(7301 + i)
            for condition in CONDITIONS:
                received, mask = named_attack(marked, condition)
                scores[condition].append(correct_bits(net, received, mask, bits))

    ids = np.asarray(ids)
    people = np.unique(ids)
    for condition, chunks in scores.items():
        counts = torch.cat(chunks).numpy()
        header = dict(dataset=dataset, strength=0.06, condition=condition)
        for sid in people:
            results["recovery_subjects"].append(
                dict(**header, subject=int(sid), **recovery_row(counts[ids == sid]))
            )
        row = dict(**header, subjects=len(people), **recovery_row(counts))
        results["recovery"].append(row)
        print(f"{dataset:10} {condition:14} BA {row['ba']:.4%}  ER {row['exact_count']}/{row['n']}")

    for strength, metrics in quality.items():
        values = {k: torch.cat(chunks).double().numpy() for k, chunks in metrics.items()}
        if not all(np.isfinite(v).all() for v in values.values()):
            raise ValueError("Non-finite fidelity measurement")
        mse = values.pop("mse")
        header = dict(dataset=dataset, strength=strength)
        rows = []
        for sid in people:
            keep = ids == sid
            rows.append(dict(**header, subject=int(sid), n=int(keep.sum()),
                             rmse=np.sqrt(mse[keep].mean()),
                             **{k: v[keep].mean() for k, v in values.items()}))
        results["fidelity_subjects"].extend(rows)
        results["fidelity"].append(dict(
            **header, subjects=len(people), n=len(ids), rmse=np.sqrt(mse.mean()),
            **{k: np.mean([r[k] for r in rows]) for k in values},
        ))


def repeat_combined(dataset, loader, net, device, results):
    """Draw separate mask positions for each trial, paired across strengths."""
    for repeat in range(10):
        base = (1_000_000 if dataset == "physionet" else 0) + 10_000 * repeat
        counts = {0.04: [], 0.06: []}
        for i, batch in enumerate(loader):
            x = batch["x"].to(device)
            bits = draw_bits(len(x), 4_100_000 + base + i, device)
            for strength, chunks in counts.items():
                net.encoder.embedding_strength.fill_(strength)
                marked, _ = net.embed(x, bits)
                trials, masks = [], []
                for j, trial in enumerate(marked.split(1)):
                    random.seed(6_100_000 + base + 32 * i + j)
                    signal, mask = named_attack(trial, "combined")
                    trials.append(signal)
                    masks.append(mask)
                chunks.append(correct_bits(net, torch.cat(trials), torch.cat(masks), bits))
        for strength, chunks in counts.items():
            results["repeat_fixed"].append(dict(
                dataset=dataset, strength=strength, repeat=repeat,
                **recovery_row(torch.cat(chunks).numpy()),
            ))
        print(f"{dataset} combined repeat {repeat + 1}/10", flush=True)


def verify(results, device):
    """Load reference counts only after writing all independently computed outputs."""
    folder = ROOT / "research_data/comparison"
    with (folder / "external.csv").open(encoding="utf-8", newline="") as handle:
        expected = {(r["dataset"], r["condition"]): r for r in csv.DictReader(handle)
                    if r["receiver"] == "coherent_whitened" and r["seconds"] == "4"
                    and r["budget"] == "0.06"}
    checked = 0
    for row in results["recovery"]:
        if row["condition"] == "noise_0.08" and device == "cpu":
            # The Gaussian sequence differs between the CPU and CUDA generators.
            continue
        key = row["dataset"], row["condition"]
        for field in ("n", "correct_bits", "exact_count"):
            ref = int(expected[key][field])
            if row[field] != ref:
                raise SystemExit(f"{key}, {field}: observed {row[field]}, expected {ref}")
        checked += 1
    print(f"Verified {checked} fixed comparison rows against the published counts.")
    if device == "cpu":
        print("Excluded noise_0.08 from verification because the paper used CUDA noise.")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-root", type=Path, default=ROOT / "data/cache")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/fixed")
    parser.add_argument("--dataset", choices=["both", *COUNTS], default="both")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--waveform", action="store_true", help="Locally export the BCI2a C3 trace.")
    parser.add_argument("--verify", action="store_true", help="Check the main recovery counts after inference.")
    parser.add_argument("--check-messages", action="store_true", help="Check archived bits against CUDA draws.")
    parser.add_argument("--repeats", action="store_true", help="Run ten extra draws with per-trial masking.")
    args = parser.parse_args()
    if args.waveform and args.dataset == "physionet":
        parser.error("--waveform requires --dataset bci2a or both")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.device != "auto":
        device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Choose --device cpu or auto.")
    if args.check_messages and device != "cuda":
        parser.error("--check-messages requires CUDA")
    torch.set_num_threads(3)
    torch.backends.cudnn.allow_tf32 = True
    net = load_pretrained(device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results = defaultdict(list)
    print(f"Device {device}, PyTorch {torch.__version__}")
    for name in (COUNTS if args.dataset == "both" else [args.dataset]):
        sessions = ["R12"] if name == "physionet" else None
        ds = CachedEEGDataset(name, split="test", sessions=sessions, cache_root=args.cache_root)
        if len(ds) != COUNTS[name]:
            raise ValueError(f"Expected {COUNTS[name]} {name} test epochs, found {len(ds)}")
        loader = DataLoader(ds, batch_size=32, shuffle=False)
        evaluate(name, loader, net, device, args, results)
        if args.repeats:
            repeat_combined(name, loader, net, device, results)
    for key, rows in results.items():
        write_csv(args.output_dir / f"{key}.csv", rows)
    print(f"Results saved to {args.output_dir}")
    if args.verify:
        verify(results, device)


if __name__ == "__main__":
    main()
