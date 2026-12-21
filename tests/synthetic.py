"""Synthetic features in the real on-disk format, for tests and CPU smoke runs.

Not used for any reported result.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from data.clips import clip_boundaries, clips_table
from utils.constants import ANOMALY_CLASSES


def make_synthetic_root(root: Path, dim: int = 64, seed: int = 0, n_train=(12, 12, 24), n_test=(6, 6, 10),
                        signal: float = 1.5) -> dict:
    """Write manifest, splits, metadata, annotations and features under ``root``.

    n_train/n_test: (Shoplifting, Shooting, Normal) counts. Returns config overrides.
    """
    rng = np.random.default_rng(seed)
    feat_dir = root / "features" / "synthetic"
    feat_dir.mkdir(parents=True, exist_ok=True)
    base = rng.normal(size=dim)
    dirs = {c: rng.normal(size=dim) for c in ANOMALY_CLASSES}
    meta, ann, splits = [], [], []
    fps = 30.0

    def make(vid, cls, split):
        n_clips = int(rng.integers(40, 160))
        num_frames = n_clips * 16 - int(rng.integers(0, 15))
        bounds = clip_boundaries(num_frames, 16)
        clips = clips_table(bounds, fps)
        T = len(clips)
        x = base + rng.normal(scale=1.0, size=(T, dim))
        segs = []
        if cls != "Normal":
            s = int(rng.integers(T // 4, T // 2))
            e = min(T - 1, s + int(rng.integers(5, 20)))
            x[s:e + 1] += signal * dirs[cls]
            segs = [(int(clips.start_frame[s]), int(clips.end_frame[e] - 1))]
        x = x / np.linalg.norm(x, axis=1, keepdims=True)
        np.save(feat_dir / f"{vid}.npy", x.astype(np.float32))
        clips.to_csv(feat_dir / f"{vid}_clips.csv", index=False)
        official = "test" if split == "test" else "train"
        meta.append({"video_id": vid, "split": split, "binary_label": int(cls != "Normal"), "crime_class": cls,
                     "fps": fps, "num_frames": num_frames, "duration_s": num_frames / fps, "num_clips": T,
                     "width": 320, "height": 240, "fps_fallback": False, "brightness_mean": float(rng.uniform(40, 160)),
                     "sharpness_mean": float(rng.uniform(10, 300)), "official_split": official,
                     "has_temporal_annotation": split == "test", "feature_file": f"{vid}.npy",
                     "clips_file": f"{vid}_clips.csv", "local_path": ""})
        splits.append({"video_id": vid, "split": split, "seed": 42, "val_fraction": 0.2})
        if split == "test":
            for i, (a, b) in enumerate(segs):
                ann.append({"video_id": vid, "crime_class": cls, "segment": i, "start_frame": a, "end_frame": b})

    for split, counts in (("train", n_train), ("test", n_test)):
        for cls, n in zip(ANOMALY_CLASSES + ["Normal"], counts):
            for i in range(n):
                vid = f"{cls}{split}{i:03d}_x264"
                s = split
                if split == "train" and i < max(1, n // 5):
                    s = "val"
                make(vid, cls, s)
    pd.DataFrame(meta).to_csv(feat_dir / "metadata.csv", index=False)
    pd.DataFrame(splits).to_csv(root / "splits.csv", index=False)
    pd.DataFrame(ann, columns=["video_id", "crime_class", "segment", "start_frame", "end_frame"]).to_csv(
        root / "annotations.csv", index=False)
    return {"paths.root": str(root), "paths.features": str(feat_dir), "paths.metadata": str(feat_dir / "metadata.csv")}


def overrides_list(d: dict) -> list[str]:
    return [f"{k}={v}" for k, v in d.items()]
