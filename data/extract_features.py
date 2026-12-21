"""Extract frozen OpenCLIP clip features for every video in the manifest.

Outputs in ``paths.features`` (one folder per encoder tag):
  <video_id>.npy         float32 (T, D) clip embeddings (mean of L2-normalised frame embeddings)
  <video_id>_clips.csv   clip_idx, start_frame, end_frame (exclusive), n_frames, start_ts, end_ts
  <video_id>_info.json   fps, num_frames, resolution, quality statistics, timing
  metadata.csv           video_id, split, binary_label, crime_class, fps, num_frames, ... (one row per video)
  failed.json            videos that could not be decoded (reported, never substituted)

Resumable: the ``.npy`` file is written last and atomically, so a video counts as done only when its
``.npy`` exists. Rerunning skips finished videos.

Usage:
    python -m data.extract_features
    python -m data.extract_features --experiment configs/experiments/e3_vitl14.yaml
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

from data.splits import load_or_make_splits
from data.video_features import extract_video_features
from utils.config import add_config_args, config_from_args, save_config
from utils.io import atomic_save_npy, atomic_write_csv, atomic_write_json, read_json
from utils.seed import environment_info, set_seed

META_COLS = ["video_id", "split", "binary_label", "crime_class", "fps", "num_frames", "duration_s",
             "num_clips", "width", "height", "fps_fallback", "brightness_mean", "sharpness_mean",
             "official_split", "has_temporal_annotation", "feature_file", "clips_file", "local_path"]


def build_metadata(manifest: pd.DataFrame, splits: pd.DataFrame, feat_dir: Path) -> pd.DataFrame:
    m = manifest.merge(splits[["video_id", "split"]], on="video_id", how="left")
    rows = []
    for r in m.itertuples():
        info_p = feat_dir / f"{r.video_id}_info.json"
        npy_p = feat_dir / f"{r.video_id}.npy"
        if not (info_p.exists() and npy_p.exists()):
            continue
        info = read_json(info_p)
        rows.append({**{k: getattr(r, k) for k in ("video_id", "split", "binary_label", "crime_class",
                                                   "official_split", "has_temporal_annotation", "local_path")},
                     **{k: info.get(k) for k in ("fps", "num_frames", "duration_s", "num_clips", "width",
                                                 "height", "fps_fallback", "brightness_mean", "sharpness_mean")},
                     "feature_file": npy_p.name, "clips_file": f"{r.video_id}_clips.csv"})
    return pd.DataFrame(rows, columns=META_COLS)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(ap)
    ap.add_argument("--limit", type=int, default=None, help="Process at most N videos (smoke test)")
    args = ap.parse_args(argv)
    cfg = config_from_args(args)
    set_seed(cfg["seed"])
    ex, paths = cfg["extraction"], cfg["paths"]
    feat_dir = Path(paths["features"])
    feat_dir.mkdir(parents=True, exist_ok=True)

    manifest = pd.read_csv(paths["manifest"])
    manifest = manifest[manifest.local_path.notna()]
    splits = load_or_make_splits(manifest, Path(paths["splits"]), cfg["dataset"]["val_fraction"], cfg["seed"])
    save_config(cfg, feat_dir / "extraction_config.yaml")
    atomic_write_json(feat_dir / "environment.json", environment_info())

    todo = [r for r in manifest.itertuples() if not (feat_dir / f"{r.video_id}.npy").exists()]
    if args.limit is not None:
        todo = todo[: args.limit]
    print(f"{len(manifest) - len(todo)} videos already done, {len(todo)} to process -> {feat_dir}")

    failed_p = feat_dir / "failed.json"
    failed = read_json(failed_p) if failed_p.exists() else {}
    encoder = None
    if todo:
        from data.encoder import ClipEncoder

        encoder = ClipEncoder(ex["encoder"], ex["pretrained"], precision=ex["precision"])
        print(f"Encoder {ex['encoder']} ({ex['pretrained']}) on {encoder.device}, dim={encoder.embed_dim}")

    t_all = time.perf_counter()
    for i, r in enumerate(todo, 1):
        t0 = time.perf_counter()
        try:
            vf = extract_video_features(r.local_path, encoder, ex["clip_len"], ex["frames_per_clip"],
                                        ex["min_last_clip_frames"], ex["batch_frames"])
        except Exception as e:  # corrupt or unreadable video: report, do not substitute
            failed[r.video_id] = f"{type(e).__name__}: {e}"
            atomic_write_json(failed_p, failed)
            print(f"[{i}/{len(todo)}] FAILED {r.video_id}: {e}")
            continue
        failed.pop(r.video_id, None)
        atomic_write_csv(feat_dir / f"{r.video_id}_clips.csv", vf.clips)
        atomic_write_json(feat_dir / f"{r.video_id}_info.json", {**vf.info, "timing": vf.timing,
                                                                  "encoder": ex["encoder"],
                                                                  "pretrained": ex["pretrained"]})
        atomic_save_npy(feat_dir / f"{r.video_id}.npy", vf.features)   # written last = done marker
        dt = time.perf_counter() - t0
        print(f"[{i}/{len(todo)}] {r.video_id}: {vf.info['num_clips']} clips, "
              f"{vf.info['duration_s']:.0f}s video in {dt:.1f}s")
    atomic_write_json(failed_p, failed)

    meta = build_metadata(manifest, splits, feat_dir)
    atomic_write_csv(Path(paths["metadata"]), meta)
    print(f"metadata.csv: {len(meta)} videos. Failed: {len(failed)}. "
          f"Elapsed {time.perf_counter() - t_all:.0f}s")
    print(meta.groupby(["split", "crime_class"]).size().to_string())
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
