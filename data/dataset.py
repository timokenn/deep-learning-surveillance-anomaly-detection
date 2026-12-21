"""Load extracted features and labels for training and evaluation."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from data.clips import frame_labels
from utils.constants import CLASS_TO_IDX, NORMAL_LABEL


@dataclass
class VideoRecord:
    video_id: str
    split: str
    crime_class: str
    binary_label: int
    features: np.ndarray            # (T, D)
    clips: pd.DataFrame
    fps: float
    num_frames: int
    segments: list[tuple[int, int]] = field(default_factory=list)  # inclusive frame ranges
    has_temporal_annotation: bool = False
    meta: dict = field(default_factory=dict)

    @property
    def class_idx(self) -> int:
        return CLASS_TO_IDX.get(self.crime_class, -1)

    @property
    def duration_s(self) -> float:
        return self.num_frames / self.fps

    def frame_gt(self) -> np.ndarray:
        return frame_labels(self.num_frames, self.segments)

    def segments_s(self) -> list[tuple[float, float]]:
        """Annotated segments in seconds. End uses the frame after the last annotated frame."""
        return [(s / self.fps, (e + 1) / self.fps) for s, e in self.segments]


def load_annotations(path: str | Path) -> dict[str, list[tuple[int, int]]]:
    path = Path(path)
    if not path.exists():
        return {}
    df = pd.read_csv(path)
    out: dict[str, list[tuple[int, int]]] = {}
    for r in df.sort_values(["video_id", "segment"]).itertuples():
        out.setdefault(r.video_id, []).append((int(r.start_frame), int(r.end_frame)))
    return out


def load_split(cfg: dict, split: str | list[str], feature_dir: str | Path | None = None) -> list[VideoRecord]:
    """Load all videos of ``split`` from metadata.csv. ``feature_dir`` lets robustness reuse this."""
    paths = cfg["paths"]
    meta = pd.read_csv(paths["metadata"])
    splits = [split] if isinstance(split, str) else list(split)
    meta = meta[meta.split.isin(splits)].sort_values("video_id")
    fdir = Path(feature_dir) if feature_dir else Path(paths["features"])
    ann = load_annotations(paths["annotations"])
    recs = []
    for r in meta.to_dict(orient="records"):
        npy = fdir / f"{r['video_id']}.npy"
        if not npy.exists():
            continue
        clips_p = fdir / f"{r['video_id']}_clips.csv"
        if not clips_p.exists():
            clips_p = Path(paths["features"]) / f"{r['video_id']}_clips.csv"
        has_ann = bool(r.get("has_temporal_annotation")) or r["video_id"] in ann
        segs = ann.get(r["video_id"], []) if r["crime_class"] != NORMAL_LABEL else []
        recs.append(VideoRecord(
            video_id=r["video_id"], split=r["split"], crime_class=r["crime_class"],
            binary_label=int(r["binary_label"]), features=np.load(npy).astype(np.float32),
            clips=pd.read_csv(clips_p), fps=float(r["fps"]), num_frames=int(r["num_frames"]),
            segments=segs,
            # Normal test videos are fully annotated as normal by definition (no segments).
            has_temporal_annotation=has_ann or (r["split"] == "test" and r["crime_class"] == NORMAL_LABEL),
            meta=r,
        ))
    return recs


def split_has_frame_annotations(records: list[VideoRecord]) -> bool:
    """True only if every anomalous video in the split has temporal annotations."""
    anom = [r for r in records if r.binary_label == 1]
    return bool(anom) and all(r.has_temporal_annotation and r.segments for r in anom)
