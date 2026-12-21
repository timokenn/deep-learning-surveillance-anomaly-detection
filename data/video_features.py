"""Decode a video, cut it into clips, encode sampled frames and mean-pool them per clip.

Shared by feature extraction, robustness tests and the demo so all three use identical rules.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable

import cv2
import numpy as np
import pandas as pd

from data.clips import clips_table, sample_offsets

DEFAULT_FPS = 30.0   # used only if the container reports no fps; flagged in the output


@dataclass
class VideoFeatures:
    features: np.ndarray            # (T, D) float32, mean of L2-normalised frame embeddings
    clips: pd.DataFrame             # clip_idx, start_frame, end_frame, n_frames, start_ts, end_ts
    info: dict                      # fps, num_frames, width, height, quality stats
    timing: dict = field(default_factory=dict)


def probe_video(path: str) -> dict:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return {"ok": False}
    info = {
        "ok": True,
        "fps": float(cap.get(cv2.CAP_PROP_FPS) or 0.0),
        "frame_count_header": int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0),
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0),
    }
    cap.release()
    return info


def extract_video_features(path: str, encoder, clip_len: int = 16, frames_per_clip: int = 4,
                           min_last_clip_frames: int = 1, batch_frames: int = 256,
                           corruption: Callable[[np.ndarray], np.ndarray] | None = None,
                           max_frames: int | None = None) -> VideoFeatures:
    """Stream-decode ``path``; every frame is read once, only sampled frames are encoded."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError(f"Cannot open video {path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    fps_fallback = not (np.isfinite(fps) and fps > 0)
    if fps_fallback:
        fps = DEFAULT_FPS

    t_decode = t_encode = 0.0
    pending: list[np.ndarray] = []      # sampled frames waiting to be encoded
    pending_clip: list[int] = []        # clip index of each pending frame
    sums: list[np.ndarray] = []
    counts: list[int] = []
    bounds: list[tuple[int, int]] = []
    bright, sharp = [], []
    width = height = 0

    def flush():
        nonlocal t_encode, pending, pending_clip
        if not pending:
            return
        t0 = time.perf_counter()
        z = encoder.encode_frames(pending)
        t_encode += time.perf_counter() - t0
        for ci, vec in zip(pending_clip, z):
            sums[ci] += vec
            counts[ci] += 1
        pending, pending_clip = [], []

    def close_clip(buf: list[np.ndarray], start: int):
        L = len(buf)
        ci = len(bounds)
        bounds.append((start, start + L))
        sums.append(np.zeros(encoder.embed_dim, dtype=np.float64))
        counts.append(0)
        for j, off in enumerate(sample_offsets(L, frames_per_clip)):
            rgb = cv2.cvtColor(buf[off], cv2.COLOR_BGR2RGB)
            if ci % 8 == 0 and j == 0:          # cheap quality statistics on a subsample
                gray = cv2.cvtColor(buf[off], cv2.COLOR_BGR2GRAY)
                bright.append(float(gray.mean()))
                sharp.append(float(cv2.Laplacian(gray, cv2.CV_64F).var()))
            if corruption is not None:
                rgb = corruption(rgb)
            pending.append(rgb)
            pending_clip.append(ci)
        if len(pending) >= batch_frames:
            flush()

    buf: list[np.ndarray] = []
    frame_idx = 0
    clip_start = 0
    while True:
        if max_frames is not None and frame_idx >= max_frames:
            break
        t0 = time.perf_counter()
        ok, frame = cap.read()
        t_decode += time.perf_counter() - t0
        if not ok:
            break
        if not width:
            height, width = frame.shape[:2]
        buf.append(frame)
        frame_idx += 1
        if len(buf) == clip_len:
            close_clip(buf, clip_start)
            clip_start += clip_len
            buf = []
    cap.release()
    if buf and len(buf) >= max(1, min_last_clip_frames):
        close_clip(buf, clip_start)
    flush()

    num_frames = frame_idx
    if num_frames == 0 or not bounds:
        raise IOError(f"No frames decoded from {path}")
    feats = np.stack([s / max(c, 1) for s, c in zip(sums, counts)]).astype(np.float32)
    clips = clips_table(bounds, fps)
    info = {
        "fps": fps,
        "fps_fallback": fps_fallback,
        "num_frames": num_frames,
        "duration_s": num_frames / fps,
        "width": width,
        "height": height,
        "num_clips": len(bounds),
        "brightness_mean": float(np.mean(bright)) if bright else float("nan"),
        "sharpness_mean": float(np.mean(sharp)) if sharp else float("nan"),
    }
    timing = {"decode_s": t_decode, "encode_s": t_encode, "num_clips": len(bounds)}
    return VideoFeatures(features=feats, clips=clips, info=info, timing=timing)
