"""Run the trained temporal model causally on native clips.

Output per video: ``scores`` (T,) anomaly scores and ``probs`` (T, C) class probabilities over the
anomaly classes. Each value at clip t uses clips <= t only.

Usage:
    python -m inference.predict --checkpoint <run>/best.pt --splits val test
"""
from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np
import torch

from utils.io import _atomic_replace


@torch.no_grad()
def predict_features(model, features: np.ndarray, segment_clips: int, device: str = "cpu",
                     chunk: int | None = 4096) -> tuple[np.ndarray, np.ndarray]:
    """Full-sequence causal inference. Long videos are processed in overlapping chunks whose
    overlap equals the receptive field, so the result is identical to one pass."""
    model.eval()
    T = len(features)
    x = torch.from_numpy(np.ascontiguousarray(features, dtype=np.float32)).to(device)
    if chunk is None or T <= chunk:
        out = model(x.unsqueeze(0), segment_clips=segment_clips)
        return out["scores"][0, :, 0].cpu().numpy(), out["logits"][0].softmax(-1).cpu().numpy()
    rf = model.receptive_field(segment_clips)
    scores, probs = [], []
    for start in range(0, T, chunk):
        lo = max(0, start - rf)
        out = model(x[lo:start + chunk].unsqueeze(0), segment_clips=segment_clips)
        keep = start - lo
        scores.append(out["scores"][0, keep:, 0].cpu().numpy())
        probs.append(out["logits"][0, keep:].softmax(-1).cpu().numpy())
    return np.concatenate(scores), np.concatenate(probs)


class StreamingPredictor:
    """Clip-by-clip inference for live use. Keeps only the receptive field in memory."""

    def __init__(self, model, segment_clips: int, device: str = "cpu"):
        self.model, self.s, self.device = model, segment_clips, device
        self.rf = model.receptive_field(segment_clips)
        self.buffer: list[np.ndarray] = []

    @torch.no_grad()
    def step(self, clip_feature: np.ndarray) -> tuple[float, np.ndarray]:
        self.buffer.append(np.asarray(clip_feature, dtype=np.float32))
        self.buffer = self.buffer[-self.rf:]
        x = torch.from_numpy(np.stack(self.buffer)).unsqueeze(0).to(self.device)
        out = self.model(x, segment_clips=self.s)
        return float(out["scores"][0, -1, 0]), out["logits"][0, -1].softmax(-1).cpu().numpy()


def predict_records(model, records, segment_clips: int, device: str) -> dict[str, dict]:
    return {r.video_id: dict(zip(("scores", "probs"), predict_features(model, r.features, segment_clips, device)))
            for r in records}


def save_predictions(path: Path, preds: dict) -> None:
    _atomic_replace(Path(path), lambda f: pickle.dump(preds, f))


def load_predictions(path: Path) -> dict:
    with open(path, "rb") as f:
        return pickle.load(f)


def main(argv=None) -> int:
    from data.dataset import load_split
    from models.baseline import load_checkpoint
    from utils.config import add_config_args, config_from_args

    ap = argparse.ArgumentParser(description=__doc__)
    add_config_args(ap)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--splits", nargs="+", default=["val", "test"])
    ap.add_argument("--feature-dir", default=None)
    ap.add_argument("--out-dir", default=None, help="Default: folder of the checkpoint")
    args = ap.parse_args(argv)
    cfg = config_from_args(args)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, ck = load_checkpoint(args.checkpoint, device)
    out_dir = Path(args.out_dir or Path(args.checkpoint).parent)
    for split in args.splits:
        recs = load_split(cfg, split, args.feature_dir)
        preds = predict_records(model, recs, ck["segment_clips"], device)
        save_predictions(out_dir / f"predictions_{split}.pkl", preds)
        print(f"{split}: {len(preds)} videos -> {out_dir / f'predictions_{split}.pkl'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
