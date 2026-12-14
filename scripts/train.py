"""Fit the source-only watermark and select an epoch using BCI2a S007."""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from eegwm.attacks import AttackConfig, OpenWorldAttack, named_attack
from eegwm.data import CACHE_ROOT, CachedEEGDataset, ROOT
from eegwm.losses import watermark_loss
from eegwm.metrics import bit_accuracy, signal_metrics
from eegwm.models import SpectralOpenWatermarkNet, parameter_count
from eegwm import build_model


CONDITIONS = [
    "clean", "shift_0.75s", "resample_50", "bandpass_4_40", "noise_0.08",
    "packet_25", "channels_50", "rereference", "combined",
]


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@contextmanager
def preserve_rng_state():
    """Keep diagnostic evaluation from changing subsequent training attacks."""
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    torch_state = torch.random.get_rng_state()
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    try:
        yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        torch.random.set_rng_state(torch_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)


def make_loader(dataset: str, split: str, batch_size: int, shuffle: bool,
                sessions: list[str] | None = None, *, cache_root: Path) -> DataLoader:
    ds = CachedEEGDataset(dataset, split=split, sessions=sessions, cache_root=cache_root)
    return DataLoader(
        ds, batch_size=batch_size, shuffle=shuffle, num_workers=0,
        pin_memory=torch.cuda.is_available(), drop_last=shuffle,
    )


@torch.inference_mode()
def evaluate(model: SpectralOpenWatermarkNet, loader: DataLoader, device: torch.device,
             payload_bits: int, max_batches: int | None = None) -> dict:
    model.eval()
    sums: dict[str, float] = defaultdict(float)
    count = 0
    for batch_idx, batch in enumerate(loader):
        if max_batches is not None and batch_idx >= max_batches:
            break
        x = batch["x"].to(device, non_blocking=True)
        generator = torch.Generator(device=device).manual_seed(91000 + batch_idx)
        message = torch.randint(0, 2, (x.shape[0], payload_bits), generator=generator,
                                device=device, dtype=x.dtype)
        marked, residual = model.embed(x, message)
        quality = signal_metrics(x, marked)
        n = x.shape[0]
        sums["psnr_db"] += quality["psnr_db"] * n
        sums["snr_db"] += quality["snr_db"] * n
        sums["mse"] += quality["mse"] * n
        for condition in CONDITIONS:
            attacked, channel_mask = named_attack(marked, condition)
            logits = model.decode(attacked, channel_mask)
            sums[f"ba_{condition}"] += float(bit_accuracy(logits, message).item()) * n
        count += n
    return {key: value / max(1, count) for key, value in sums.items()} | {"n": count}


def train(config: dict, cache_root: Path, output_dir: Path) -> Path:
    seed = int(config.get("seed", 42))
    seed_all(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    source = config["source_dataset"]
    payload_bits = int(config.get("payload_bits", 32))
    batch_size = int(config.get("batch_size", 16))
    train_sessions = config.get("train_sessions")
    train_loader = make_loader(source, "train", batch_size, True, train_sessions, cache_root=cache_root)
    val_loader = make_loader(source, "val", batch_size, False, config.get("val_sessions"),
                             cache_root=cache_root)
    model = build_model(config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(config.get("learning_rate", 3e-4)), weight_decay=1e-4
    )
    epochs = int(config.get("epochs", 40))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    attacker = OpenWorldAttack(AttackConfig(sample_rate=160))
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    run_name = config.get("run_name", f"{source}_{int(time.time())}")
    run_dir = output_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "metrics.jsonl"
    if log_path.exists():
        raise FileExistsError(f"{log_path} exists. Choose a new run_name in the training config.")
    (run_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    best_score = -1.0
    print(json.dumps({
        "device": str(device), "parameters": parameter_count(model),
        "source_train": len(train_loader.dataset), "source_val": len(val_loader.dataset),
        "run_dir": str(run_dir),
    }), flush=True)

    for epoch in range(1, epochs + 1):
        model.train()
        aggregate: dict[str, float] = defaultdict(float)
        seen = 0
        # First establish a decodable local code, then ramp to the full
        # open-world composition. This avoids a zero-signal equilibrium.
        clean_warmup = int(config.get("clean_warmup_epochs", 3))
        if epoch <= clean_warmup:
            severity = 0.0
        else:
            severity = min(1.0, (epoch - clean_warmup) / max(1.0, epochs * 0.35))
        start = time.time()
        for batch in train_loader:
            x = batch["x"].to(device, non_blocking=True)
            message = torch.randint(0, 2, (x.shape[0], payload_bits), device=device,
                                    dtype=x.dtype)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                marked, residual = model.embed(x, message)
                clean_logits = model.decode(marked)
                attacked, channel_mask = attacker(marked, severity=severity)
                attacked_logits = model.decode(attacked, channel_mask)
                loss, parts = watermark_loss(
                    x, marked, message, clean_logits, attacked_logits,
                    mse_weight=float(config.get("mse_weight", 200.0)),
                    spectral_weight=float(config.get("spectral_weight", 0.10)),
                    correlation_weight=float(config.get("correlation_weight", 0.05)),
                )
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
            n = x.shape[0]
            seen += n
            for key, value in parts.items():
                aggregate[key] += float(value.item()) * n
            aggregate["ba_clean_train"] += float(bit_accuracy(clean_logits, message).item()) * n
            aggregate["ba_attack_train"] += float(bit_accuracy(attacked_logits, message).item()) * n
        scheduler.step()
        record = {
            "epoch": epoch,
            "severity": severity,
            "seconds": time.time() - start,
            "lr": optimizer.param_groups[0]["lr"],
            "strength": float(model.encoder.strength.detach().item()),
            **{f"train_{k}": v / max(1, seen) for k, v in aggregate.items()},
        }
        if epoch == 1 or epoch % int(config.get("eval_every", 2)) == 0 or epoch == epochs:
            with preserve_rng_state():
                source_metrics = evaluate(
                    model, val_loader, device, payload_bits,
                    max_batches=config.get("val_max_batches"),
                )
            record.update({f"source_{k}": v for k, v in source_metrics.items()})
            # Model selection depends only on the source validation split.
            score = (
                source_metrics["ba_clean"]
                + source_metrics["ba_channels_50"]
                + source_metrics["ba_combined"]
            ) / 3.0
            if score > best_score:
                best_score = score
                checkpoint = {
                    "model": model.state_dict(), "epoch": epoch, "score": score,
                    "config": config, "source_metrics": source_metrics,
                }
                torch.save(checkpoint, run_dir / "best.pt")
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        print(json.dumps(record), flush=True)
    torch.save({"model": model.state_dict(), "epoch": epochs, "config": config}, run_dir / "last.pt")
    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/train.json")
    parser.add_argument("--cache-root", type=Path, default=CACHE_ROOT)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/training")
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    train(config, args.cache_root, args.output_dir)


if __name__ == "__main__":
    main()
