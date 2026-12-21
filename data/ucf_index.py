"""Pure functions for parsing UCF-Crime split files and annotations and selecting the subset.

Observed layout of the Kaggle mirror ``minmints/ufc-crime-full-dataset`` (checked from its
public file list):

* ``Anomaly_Train.txt`` at the root (the copy under ``UCF_Crimes-Train-Test-Split/`` is 0 bytes).
* ``UCF_Crimes-Train-Test-Split/Anomaly_Detection_splits/Anomaly_Test.txt``.
* ``Temporal_Anomaly_Annotation_for_Testing_Videos.txt`` at the root.
* Videos under ``Anomaly-Videos-Part-N/Anomaly-Videos-Part-N/<Class>/``,
  ``Training-Normal-Videos-Part-N/Training-Normal-Videos-Part-N/`` and
  ``Testing_Normal_Videos/Testing_Normal_Videos_Anomaly/``.
* Some normal test videos also appear under ``Normal_Videos_for_Event_Recognition/``. We always
  take the copy from ``Testing_Normal_Videos``.
"""
from __future__ import annotations

import posixpath
from dataclasses import dataclass

import numpy as np
import pandas as pd

from utils.constants import ANOMALY_CLASSES, NORMAL_LABEL

TRAIN_NORMAL_TAG = "Training_Normal_Videos_Anomaly"
TEST_NORMAL_TAG = "Testing_Normal_Videos_Anomaly"


@dataclass
class SplitEntry:
    split: str          # "train" or "test" (official)
    entry: str          # line from the split file, e.g. "Shooting/Shooting002_x264.mp4"
    filename: str
    crime_class: str    # Normal, Shoplifting or Shooting

    @property
    def video_id(self) -> str:
        return self.filename.rsplit(".", 1)[0]


def parse_split_file(text: str, split: str) -> list[SplitEntry]:
    out = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        folder, filename = posixpath.split(line)
        if folder in (TRAIN_NORMAL_TAG, TEST_NORMAL_TAG) or filename.startswith("Normal_Videos"):
            cls = NORMAL_LABEL
        else:
            cls = folder
        out.append(SplitEntry(split=split, entry=line, filename=filename, crime_class=cls))
    return out


def parse_annotations(text: str) -> pd.DataFrame:
    """Return one row per annotated segment. Frame numbers are kept as given (inclusive).

    Normal videos (all -1) produce no rows. Every video seen is listed in ``attrs['videos']``.
    """
    rows, videos = [], {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) < 6:
            continue
        filename, cls = parts[0], parts[1]
        vid = filename.rsplit(".", 1)[0]
        videos[vid] = cls
        nums = [int(x) for x in parts[2:6]]
        seg = 0
        for s, e in ((nums[0], nums[1]), (nums[2], nums[3])):
            if s >= 0 and e >= 0:
                rows.append({"video_id": vid, "crime_class": cls, "segment": seg,
                             "start_frame": s, "end_frame": e})
                seg += 1
    df = pd.DataFrame(rows, columns=["video_id", "crime_class", "segment", "start_frame", "end_frame"])
    df.attrs["videos"] = videos
    return df


def seeded_sample(items: list, n: int, seed: int) -> list:
    items = sorted(items, key=lambda e: e.filename)
    if len(items) <= n:
        return items
    rng = np.random.default_rng(seed)
    idx = sorted(rng.choice(len(items), size=n, replace=False).tolist())
    return [items[i] for i in idx]


def select_subset(train: list[SplitEntry], test: list[SplitEntry], cfg_ds: dict, seed: int) -> list[SplitEntry]:
    sel: list[SplitEntry] = []
    for i, cls in enumerate(ANOMALY_CLASSES):
        cls_train = [e for e in train if e.crime_class == cls]
        sel += seeded_sample(cls_train, cfg_ds["max_train_per_anomaly_class"], seed + i)
    sel += seeded_sample([e for e in train if e.crime_class == NORMAL_LABEL], cfg_ds["num_train_normal"], seed + 100)
    for cls in ANOMALY_CLASSES:
        sel += sorted([e for e in test if e.crime_class == cls], key=lambda e: e.filename)
    sel += seeded_sample([e for e in test if e.crime_class == NORMAL_LABEL], cfg_ds["num_test_normal"], seed + 200)
    return sel


def resolve_kaggle_path(entry: SplitEntry, listing: dict[str, int]) -> str | None:
    """Map a split-file entry to its path in the Kaggle file list, or None if absent."""
    candidates = [p for p in listing if posixpath.basename(p) == entry.filename]
    if entry.crime_class == NORMAL_LABEL:
        prefix = "Training-Normal-Videos" if entry.split == "train" else "Testing_Normal_Videos"
        candidates = [p for p in candidates if p.startswith(prefix)]
    else:
        candidates = [p for p in candidates
                      if p.startswith("Anomaly-Videos") and posixpath.basename(posixpath.dirname(p)) == entry.crime_class]
    if not candidates:
        return None
    return sorted(candidates)[0]


def pick_text_file(name: str, listing: dict[str, int]) -> str | None:
    """Pick the non-empty copy of a text file (some copies in the mirror are 0 bytes)."""
    cands = [p for p, size in listing.items() if posixpath.basename(p) == name and size > 0]
    if not cands:
        return None
    return sorted(cands, key=lambda p: (p.count("/"), p))[0]
