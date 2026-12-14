"""Prepare the aligned 4 s data used for SPARC-EEG training, testing and EEGNet."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.signal import butter, resample_poly, sosfiltfilt


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CACHE = ROOT / "data" / "cache"
TARGET_FS = 160
EPOCH_SECONDS = 4.0

BCI_CHANNELS = [
    "Fz", "FC3", "FC1", "FCz", "FC2", "FC4", "C5", "C3", "C1",
    "Cz", "C2", "C4", "C6", "CP3", "CP1", "CPz", "CP2", "CP4",
    "P1", "Pz", "P2", "POz",
]


def _filter_resample(epoch: np.ndarray, native_fs: int) -> np.ndarray:
    """Filter CxT microvolt data and resample it to the canonical rate."""
    nyquist = native_fs / 2.0
    high = min(45.0, nyquist - 1.0)
    sos = butter(4, [0.5 / nyquist, high / nyquist], btype="band", output="sos")
    epoch = sosfiltfilt(sos, epoch, axis=-1)
    if native_fs != TARGET_FS:
        divisor = int(np.gcd(native_fs, TARGET_FS))
        epoch = resample_poly(epoch, TARGET_FS // divisor, native_fs // divisor, axis=-1)
    wanted = int(TARGET_FS * EPOCH_SECONDS)
    if epoch.shape[-1] < wanted:
        epoch = np.pad(epoch, ((0, 0), (0, wanted - epoch.shape[-1])), mode="edge")
    return np.asarray(epoch[..., :wanted], dtype=np.float32)


def _save_subject(cache: Path, dataset: str, subject: int, x: list[np.ndarray], y: list[int],
                  sessions: list[str], native_fs: int, channels: list[str]) -> dict:
    out_dir = cache / dataset
    out_dir.mkdir(parents=True, exist_ok=True)
    x_arr = np.stack(x).astype(np.float32, copy=False)
    y_arr = np.asarray(y, dtype=np.int64)
    session_arr = np.asarray(sessions, dtype="U8")
    path = out_dir / f"S{subject:03d}.npz"
    np.savez(path, x=x_arr, y=y_arr, session=session_arr)
    return {
        "subject": subject,
        "epochs": int(len(x_arr)),
        "shape": list(x_arr.shape),
        "native_fs": native_fs,
        "target_fs": TARGET_FS,
        "channels": channels,
        "path": path.relative_to(cache).as_posix(),
        "bytes": path.stat().st_size,
    }


def preprocess_bci2a(root: Path, cache: Path, *, test_only: bool, cue: bool) -> list[dict]:
    records: list[dict] = []
    name = "bci2a_cue" if cue else "bci2a"
    for subject in range(8 if test_only or cue else 1, 10):
        xs: list[np.ndarray] = []
        ys: list[int] = []
        sessions: list[str] = []
        for split in ("T", "E"):
            path = root / f"A{subject:02d}{split}.mat"
            mat = loadmat(path, squeeze_me=True, struct_as_record=False)
            if "data" not in mat:
                raise ValueError(f"{path.name} must be a Graz MAT recording with a data field.")
            blocks = np.atleast_1d(mat["data"])
            for run_idx, block in enumerate(blocks):
                trials = np.atleast_1d(getattr(block, "trial", np.asarray([])))
                labels = np.atleast_1d(getattr(block, "y", np.asarray([])))
                if trials.size == 0 or labels.size == 0:
                    continue
                artifacts = np.atleast_1d(getattr(block, "artifacts", np.zeros_like(labels)))
                signal = np.asarray(block.X[:, :22], dtype=np.float64).T
                native_fs = int(block.fs)
                # Match both published indexing conventions exactly. The watermark
                # cache uses the stored trial index directly (one sample later).
                # EEGNet uses the MATLAB onset converted to zero-based indexing.
                offset = 2 * native_fs - 1 if cue else 3 * native_fs
                length = int(round(EPOCH_SECONDS * native_fs))
                for trial, label, artifact in zip(trials, labels, artifacts, strict=True):
                    if int(artifact) != 0:
                        continue
                    start = int(trial) + offset
                    stop = start + length
                    if stop > signal.shape[-1]:
                        continue
                    xs.append(_filter_resample(signal[:, start:stop], native_fs))
                    ys.append(int(label) - 1)
                    sessions.append(f"{split}{run_idx}")
        records.append(_save_subject(cache, name, subject, xs, ys, sessions, 250, BCI_CHANNELS))
        print(f"{name} S{subject:02d}: {len(xs)} epochs", flush=True)
    return records


def _clean_channel_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9]", "", name)


def preprocess_physionet(root: Path, cache: Path, *, eegnet: bool) -> list[dict]:
    import mne
    records: list[dict] = []
    for subject in range(91, 110):
        subject_dir = root / f"S{subject:03d}"
        xs: list[np.ndarray] = []
        ys: list[int] = []
        sessions: list[str] = []
        channel_names: list[str] | None = None
        for run in ((4, 8, 12) if eegnet else (12,)):
            path = subject_dir / f"S{subject:03d}R{run:02d}.edf"
            raw = mne.io.read_raw_edf(path, preload=True, verbose="ERROR")
            raw.pick(picks="eeg")
            native_fs = int(round(raw.info["sfreq"]))
            signal = raw.get_data() * 1e6  # volts -> microvolts
            channel_names = [_clean_channel_name(c) for c in raw.ch_names]
            length = int(round(EPOCH_SECONDS * native_fs))
            for onset, description in zip(raw.annotations.onset, raw.annotations.description):
                if description not in {"T1", "T2"}:
                    continue
                start = int(round(float(onset) * native_fs))
                stop = start + length
                if stop > signal.shape[-1]:
                    continue
                xs.append(_filter_resample(signal[:, start:stop], native_fs))
                ys.append(0 if description == "T1" else 1)
                sessions.append(f"R{run:02d}")
            raw.close()
        assert channel_names is not None
        records.append(_save_subject(
            cache, "physionet", subject, xs, ys, sessions, native_fs, channel_names
        ))
        print(f"PhysioNet S{subject:03d}: {len(xs)} epochs", flush=True)
    return records


def _write_manifest(cache: Path, dataset: str, records: list[dict]) -> None:
    manifest = {
        "dataset": dataset,
        "target_fs": TARGET_FS,
        "epoch_seconds": EPOCH_SECONDS,
        "subjects": len(records),
        "epochs": sum(r["epochs"] for r in records),
        "bytes": sum(r["bytes"] for r in records),
        "records": records,
    }
    path = cache / dataset / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bci-root", type=Path, help="Graz MAT recording directory")
    parser.add_argument("--physionet-root", type=Path, help="EDF directory containing S091 to S109")
    parser.add_argument("--cache-root", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--test-only", action="store_true", help="Skip BCI2a training and validation")
    parser.add_argument("--eegnet", action="store_true", help="Include BCI2a cue epochs and R04/R08")
    args = parser.parse_args()
    if not (args.bci_root or args.physionet_root):
        parser.error("provide --bci-root and/or --physionet-root")
    cache = args.cache_root
    if args.bci_root:
        for cue in ([False, True] if args.eegnet else [False]):
            records = preprocess_bci2a(args.bci_root, cache, test_only=args.test_only, cue=cue)
            _write_manifest(cache, "bci2a_cue" if cue else "bci2a", records)
    if args.physionet_root:
        records = preprocess_physionet(args.physionet_root, cache, eegnet=args.eegnet)
        _write_manifest(cache, "physionet", records)


if __name__ == "__main__":
    main()
