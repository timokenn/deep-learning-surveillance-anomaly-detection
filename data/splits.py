"""Train/validation split from the official training set, stratified by class.

The split is written once to ``<root>/splits.csv`` and reused afterwards, so every experiment and
encoder sees the same videos. The test split is the official test list and is never resampled.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from utils.io import atomic_write_csv


def make_splits(manifest: pd.DataFrame, val_fraction: float, seed: int) -> pd.DataFrame:
    train = manifest[manifest.official_split == "train"].sort_values("video_id")
    test = manifest[manifest.official_split == "test"]
    tr_ids, va_ids = train_test_split(train.video_id.tolist(), test_size=val_fraction,
                                      stratify=train.crime_class.tolist(), random_state=seed)
    rows = [{"video_id": v, "split": "train"} for v in tr_ids]
    rows += [{"video_id": v, "split": "val"} for v in va_ids]
    rows += [{"video_id": v, "split": "test"} for v in test.video_id]
    out = pd.DataFrame(rows)
    out["seed"] = seed
    out["val_fraction"] = val_fraction
    return out


def load_or_make_splits(manifest: pd.DataFrame, path: Path, val_fraction: float, seed: int) -> pd.DataFrame:
    path = Path(path)
    if path.exists():
        sp = pd.read_csv(path)
        if int(sp.seed.iloc[0]) != seed or float(sp.val_fraction.iloc[0]) != float(val_fraction):
            raise ValueError(f"{path} was made with seed={sp.seed.iloc[0]}, val_fraction={sp.val_fraction.iloc[0]}. "
                             "Delete it deliberately if you really want a new split.")
        missing = set(manifest.video_id) - set(sp.video_id)
        if missing:
            raise ValueError(f"{len(missing)} manifest videos are not in {path}: {sorted(missing)[:5]}")
        return sp
    sp = make_splits(manifest, val_fraction, seed)
    atomic_write_csv(path, sp)
    return sp
