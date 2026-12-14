from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from torch.utils.data import Dataset


ROOT = Path(__file__).resolve().parents[2]
CACHE_ROOT = ROOT / "data" / "cache"

SPLITS = {
    "bci2a": {
        "train": tuple(range(1, 7)),
        "val": (7,),
        "test": (8, 9),
    },
    "physionet": {
        "test": tuple(range(91, 110)),
    },
}


class CachedEEGDataset(Dataset):
    """Subject-indexed epochs standardized per electrode within each trial."""

    def __init__(self, dataset: str, split: str | None = None,
                 subjects: Iterable[int] | None = None,
                 sessions: Iterable[str] | None = None,
                 cache_root: str | Path = CACHE_ROOT):
        if subjects is None:
            if split is None:
                raise ValueError("provide split or subjects")
            subjects = SPLITS[dataset][split]
        session_set = set(sessions) if sessions is not None else None
        self.dataset = dataset
        self.samples: list[tuple[Path, int, int, str]] = []
        self._arrays: dict[Path, dict[str, np.ndarray]] = {}
        for subject in subjects:
            path = Path(cache_root) / dataset / f"S{int(subject):03d}.npz"
            if not path.is_file():
                raise FileNotFoundError(f"Missing {path}. Run scripts/preprocess.py for {dataset} first.")
            with np.load(path, allow_pickle=False) as pack:
                session_values = pack["session"]
                for idx, session in enumerate(session_values):
                    session_str = str(session)
                    if session_set is None or session_str in session_set:
                        self.samples.append((path, idx, int(subject), session_str))

    def __len__(self) -> int:
        return len(self.samples)

    def _load(self, path: Path) -> dict[str, np.ndarray]:
        if path not in self._arrays:
            with np.load(path, allow_pickle=False) as pack:
                self._arrays[path] = {"x": pack["x"], "y": pack["y"]}
        return self._arrays[path]

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | int | str]:
        path, local_idx, subject, session = self.samples[index]
        arrays = self._load(path)
        x = np.asarray(arrays["x"][local_idx], dtype=np.float32)
        mean = x.mean(axis=-1, keepdims=True)
        std = x.std(axis=-1, keepdims=True)
        x = np.clip((x - mean) / (std + 1e-6), -8.0, 8.0)
        return {
            "x": torch.from_numpy(np.ascontiguousarray(x)),
            "y": torch.tensor(int(arrays["y"][local_idx]), dtype=torch.long),
            "subject": subject,
            "session": session,
            "dataset": self.dataset,
        }
