"""Robustness to compression, darkening and downscaling, plus computational cost.

Robustness: each corruption is applied at fixed severities to every sampled frame of every test
video, features are extracted again, and the chosen checkpoint is evaluated with the thresholds
tuned on clean validation data (no retuning).

* jpeg q        re-encode the frame as JPEG with quality q (approximates compression artefacts)
* darken f      multiply pixel values by f
* downscale s   resize by factor s, then back to the original size

Cost (``--cost``): end-to-end time per clip split into decoding, encoder and temporal model, peak
GPU memory, model sizes and hardware. Real-time factor = clip duration / processing time per clip.
Multi-camera figures are estimates from a single-stream measurement and are labelled as such.

Usage:
    python -m evaluation.robustness --run-dir <runs>/selected
    python -m evaluation.robustness --run-dir <runs>/selected --cost --cost-videos 5
"""
from __future__ import annotations

import argparse
import time
from functools import partial
from pathlib import Path

import cv2
import numpy as np
import torch

from data.dataset import load_split
from evaluation.common import fmt
from utils.config import add_config_args, config_from_args
from utils.io import atomic_save_npy, atomic_write_csv, atomic_write_json, atomic_write_text, read_json
from utils.seed import environment_info

KEY_METRICS = ["frame_roc_auc", "video_roc_auc", "video_f1", "macro_f1", "coverage", "false_alarms_per_hour",
               "label_changes_per_60s", "alert_delay_median_s", "miss_rate"]


def jpeg(rgb: np.ndarray, quality: int) -> np.ndarray:
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    return cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def darken(rgb: np.ndarray, factor: float) -> np.ndarray:
    return np.clip(rgb.astype(np.float32) * factor, 0, 255).astype(np.uint8)


def downscale(rgb: np.ndarray, scale: float) -> np.ndarray:
    h, w = rgb.shape[:2]
    small = cv2.resize(rgb, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


CORRUPTIONS = {"jpeg": jpeg, "darken": darken, "downscale": downscale}


def extract_corrupted(cfg, recs, encoder, name: str, sev, out_dir: Path) -> None:
    from data.video_features import extract_video_features

    ex = cfg["extraction"]
    fn = partial(CORRUPTIONS[name], **{"jpeg": {"quality": sev}, "darken": {"factor": sev},
                                       "downscale": {"scale": sev}}[name])
    for i, r in enumerate(recs, 1):
        npy = out_dir / f"{r.video_id}.npy"
        if npy.exists():
            continue
        vf = extract_video_features(r.meta["local_path"], encoder, ex["clip_len"], ex["frames_per_clip"],
                                    ex["min_last_clip_frames"], ex["batch_frames"], corruption=fn)
        if len(vf.features) != len(r.features):
            raise RuntimeError(f"{r.video_id}: clip count changed under corruption")
        atomic_write_csv(out_dir / f"{r.video_id}_clips.csv", vf.clips)
        atomic_save_npy(npy, vf.features)
        print(f"  [{name}={sev}] {i}/{len(recs)} {r.video_id}")


def run_robustness(cfg: dict, run_dir: Path) -> None:
    from data.encoder import ClipEncoder
    from evaluation.evaluate import evaluate
    from inference.predict import predict_records, save_predictions
    from models.baseline import load_checkpoint

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, ck = load_checkpoint(run_dir / "best.pt", device)
    recs = load_split(cfg, "test")
    ex = cfg["extraction"]
    encoder = ClipEncoder(ex["encoder"], ex["pretrained"], precision=ex["precision"])
    base_feat = Path(cfg["paths"]["features"])
    clean = read_json(run_dir / "eval_test" / "results.json")["results"]
    rows = [{"condition": "clean", **{f"{s}_{k}": clean[s]["metrics"].get(k) for s in "ABC" for k in KEY_METRICS}}]
    for name, sevs in cfg["robustness"]["corruptions"].items():
        for sev in sevs:
            cond = f"{name}_{sev}"
            fdir = base_feat.parent / f"{base_feat.name}_robust" / cond
            extract_corrupted(cfg, recs, encoder, name, sev, fdir)
            preds_p = run_dir / "robust" / f"predictions_{cond}.pkl"
            if not preds_p.exists():
                save_predictions(preds_p, predict_records(model, load_split(cfg, "test", fdir), ck["segment_clips"], device))
            res = evaluate(cfg, run_dir, "test", f"robust/{cond}", str(fdir), preds_p, n_boot=0)
            rows.append({"condition": cond, **{f"{s}_{k}": res[s]["metrics"].get(k) for s in "ABC" for k in KEY_METRICS}})
    atomic_write_json(run_dir / "robust" / "summary.json", rows)
    L = ["# Robustness (test split, thresholds from clean validation, no retuning)", ""]
    for s in "ABC":
        L += [f"## System {s}", "", "| Condition | " + " | ".join(KEY_METRICS) + " |",
              "|---" * (len(KEY_METRICS) + 1) + "|"]
        L += [f"| {r['condition']} | " + " | ".join(fmt(r[f'{s}_{k}']) for k in KEY_METRICS) + " |" for r in rows]
        L.append("")
    atomic_write_text(run_dir / "robust" / "summary.md", "\n".join(L))
    print(f"Wrote {run_dir / 'robust' / 'summary.md'}")


def measure_cost(cfg: dict, run_dir: Path, n_videos: int) -> dict:
    from data.encoder import ClipEncoder
    from data.video_features import extract_video_features
    from inference.predict import StreamingPredictor, predict_features
    from models.baseline import load_checkpoint

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ex = cfg["extraction"]
    model, ck = load_checkpoint(run_dir / "best.pt", device)
    encoder = ClipEncoder(ex["encoder"], ex["pretrained"], precision=ex["precision"])
    recs = load_split(cfg, "test")[:n_videos]
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    dec = enc = clips = 0.0
    frames_dummy = [np.zeros((240, 320, 3), np.uint8)] * ex["frames_per_clip"]
    encoder.encode_frames(frames_dummy)       # warm-up
    for r in recs:
        vf = extract_video_features(r.meta["local_path"], encoder, ex["clip_len"], ex["frames_per_clip"],
                                    ex["min_last_clip_frames"], ex["batch_frames"])
        dec += vf.timing["decode_s"]
        enc += vf.timing["encode_s"]
        clips += vf.timing["num_clips"]
    # Live setting: one clip (frames_per_clip frames) per encoder call.
    t0 = time.perf_counter()
    for _ in range(20):
        encoder.encode_frames(frames_dummy)
    if device == "cuda":
        torch.cuda.synchronize()
    enc_live = (time.perf_counter() - t0) / 20
    feats = recs[0].features
    sp = StreamingPredictor(model, ck["segment_clips"], device)
    t0 = time.perf_counter()
    for f in feats:
        sp.step(f)
    temporal_stream = (time.perf_counter() - t0) / len(feats)
    t0 = time.perf_counter()
    predict_features(model, feats, ck["segment_clips"], device)
    temporal_full = (time.perf_counter() - t0) / len(feats)
    fps = float(np.median([r.fps for r in recs]))
    clip_dur = ex["clip_len"] / fps
    per_clip_offline = (dec + enc) / clips + temporal_full
    per_clip_live = dec / clips + enc_live + temporal_stream
    enc_params = encoder.num_parameters()
    out = {
        "hardware": environment_info(),
        "videos_measured": len(recs), "clips_measured": int(clips),
        "decode_ms_per_clip": 1000 * dec / clips,
        "encoder_ms_per_clip_batched": 1000 * enc / clips,
        "encoder_ms_per_clip_live": 1000 * enc_live,
        "temporal_ms_per_clip_streaming": 1000 * temporal_stream,
        "temporal_ms_per_clip_full_sequence": 1000 * temporal_full,
        "end_to_end_ms_per_clip_offline": 1000 * per_clip_offline,
        "end_to_end_ms_per_clip_live": 1000 * per_clip_live,
        "clip_duration_ms": 1000 * clip_dur,
        "real_time_factor_live": clip_dur / per_clip_live,
        "estimated_cameras_per_gpu_live": int(np.floor(clip_dur / per_clip_live)),
        "estimate_note": ("Estimate: assumes cameras are processed one clip at a time on this hardware with no "
                          "batching across cameras and decoding on the same machine. Not measured with multiple streams."),
        "peak_gpu_memory_mb": torch.cuda.max_memory_allocated() / 2**20 if device == "cuda" else "N/A (CPU)",
        "encoder_params": enc_params, "encoder_image_params": encoder.num_image_parameters(),
        "encoder_size_mb_fp16": enc_params * 2 / 2**20,
        "temporal_params": model.num_parameters(),
        "checkpoint_mb": (run_dir / "best.pt").stat().st_size / 2**20,
    }
    atomic_write_json(run_dir / "cost.json", out)
    L = ["# Computational cost", "", f"Hardware: {out['hardware'].get('gpu', 'CPU')}, torch {out['hardware'].get('torch')}", "",
         "| Quantity | Value |", "|---|---|"]
    L += [f"| {k} | {fmt(v)} |" for k, v in out.items() if k not in ("hardware", "estimate_note")]
    L += ["", out["estimate_note"]]
    atomic_write_text(run_dir / "cost.md", "\n".join(L))
    print("\n".join(L))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(ap)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--cost", action="store_true", help="Measure cost instead of robustness")
    ap.add_argument("--cost-videos", type=int, default=5)
    args = ap.parse_args(argv)
    cfg = config_from_args(args)
    if args.cost:
        measure_cost(cfg, Path(args.run_dir), args.cost_videos)
    else:
        run_robustness(cfg, Path(args.run_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
