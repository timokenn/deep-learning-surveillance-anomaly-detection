"""Clip segmentation rules shared by extraction, inference and evaluation.

Rule: a video with N decoded frames is cut into non-overlapping clips of ``clip_len`` frames,
starting at frame 0. The final clip keeps the remaining ``N mod clip_len`` frames if there are at
least ``min_last_clip_frames`` of them (default 1, so every frame belongs to a clip). Frames for the
encoder are sampled uniformly inside each clip; a short final clip samples from the frames it has,
repeating frames if it has fewer than ``frames_per_clip``.

Timestamps: a clip covering frames [start, end) has ``start_ts = start / fps`` and
``end_ts = end / fps``. Its score becomes available at ``end_ts`` (causal).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def clip_boundaries(num_frames: int, clip_len: int = 16, min_last_clip_frames: int = 1) -> list[tuple[int, int]]:
    bounds = [(s, s + clip_len) for s in range(0, num_frames - clip_len + 1, clip_len)]
    rem_start = len(bounds) * clip_len
    if num_frames - rem_start >= max(1, min_last_clip_frames):
        bounds.append((rem_start, num_frames))
    return bounds


def sample_offsets(length: int, n: int) -> list[int]:
    """Uniform sample positions inside a clip of ``length`` frames (centre of n equal bins)."""
    return [min(length - 1, int((k + 0.5) * length / n)) for k in range(n)]


def clips_table(bounds: list[tuple[int, int]], fps: float) -> pd.DataFrame:
    s = np.array([b[0] for b in bounds], dtype=np.int64)
    e = np.array([b[1] for b in bounds], dtype=np.int64)
    return pd.DataFrame({
        "clip_idx": np.arange(len(bounds)),
        "start_frame": s,
        "end_frame": e,               # exclusive
        "n_frames": e - s,
        "start_ts": s / fps,
        "end_ts": e / fps,
    })


def frame_labels(num_frames: int, segments: list[tuple[int, int]]) -> np.ndarray:
    """Binary per-frame ground truth. Annotation segments are inclusive frame ranges."""
    y = np.zeros(num_frames, dtype=np.int8)
    for s, e in segments:
        s, e = max(0, int(s)), min(num_frames - 1, int(e))
        if e >= s:
            y[s:e + 1] = 1
    return y


def clip_label_counts(clips: pd.DataFrame, frame_y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Number of positive and negative frames inside each clip (for exact frame-level AUC)."""
    csum = np.concatenate([[0], np.cumsum(frame_y, dtype=np.int64)])
    s = clips.start_frame.to_numpy()
    e = np.minimum(clips.end_frame.to_numpy(), len(frame_y))
    pos = csum[e] - csum[s]
    neg = (e - s) - pos
    return pos, neg
