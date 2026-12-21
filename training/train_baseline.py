"""Train the baseline MIL temporal model.

Config choices (configs/default.yaml) and why:
* AdamW, lr 1e-3, weight decay 1e-4: adaptive steps suit the mix of ranking and classification
  losses; decoupled weight decay adds mild regularisation for a small training set.
* Batch of 16 videos (8 anomalous, 8 normal): the ranking loss needs both bag types in every batch,
  and with roughly 45 training anomalous videos this gives several updates per epoch.
* 60 epochs: enough passes for a model of about 0.3 M parameters on ~90 videos; the best epoch is
  chosen on validation, so later overfitting does not leak into the selected checkpoint.
* GELU activations and sigmoid score head: smooth activations train stably with LayerNorm; the
  sigmoid keeps scores in [0, 1] so the ranking margin of 1 is meaningful.
* Dropout 0.3: the frozen CLIP features are high dimensional relative to the number of videos.

Each epoch logs train/val loss and video-level ROC-AUC and PR-AUC (scores from native-clip causal
inference, video score = max clip score). The checkpoint with the best validation ROC-AUC (ties by
PR-AUC) is kept. Frame-level metrics are not computed here because the training and validation
videos have no temporal annotations.

Usage:
    python -m training.train_baseline --experiment configs/experiments/baseline.yaml --run-name baseline
"""
from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from data.dataset import VideoRecord, load_split
from inference.predict import predict_features
from models.baseline import build_model, save_checkpoint
from training.losses import mil_loss, resample_to_segments
from utils.config import add_config_args, config_from_args, save_config
from utils.io import atomic_write_json
from utils.seed import environment_info, set_seed


def video_level_metrics(model, records: list[VideoRecord], segment_clips: int, device: str, topk: int) -> dict:
    y, s, cls_true, cls_pred = [], [], [], []
    for r in records:
        scores, probs = predict_features(model, r.features, segment_clips, device)
        y.append(r.binary_label)
        s.append(float(scores.max()))
        if r.binary_label == 1:
            top = np.argsort(-scores)[:topk]
            cls_true.append(r.class_idx)
            cls_pred.append(int(probs[top].mean(0).argmax()))
    y, s = np.array(y), np.array(s)
    both = len(set(y)) == 2
    return {"roc_auc": float(roc_auc_score(y, s)) if both else float("nan"),
            "pr_auc": float(average_precision_score(y, s)) if both else float("nan"),
            "cls_acc": float(np.mean(np.array(cls_true) == np.array(cls_pred))) if cls_true else float("nan")}


def make_batches(anom: list, norm: list, half: int, rng: np.random.Generator):
    a = rng.permutation(len(anom))
    n_steps = math.ceil(len(anom) / half)
    n = np.concatenate([rng.permutation(len(norm)) for _ in range(math.ceil(n_steps * half / len(norm)) + 1)])
    for i in range(n_steps):
        ai = a[i * half:(i + 1) * half]
        if len(ai) < half:   # fill the last batch so every batch is balanced
            ai = np.concatenate([ai, a[: half - len(ai)]])
        yield ai, n[i * half:(i + 1) * half]


def stack_segments(records: list[VideoRecord], idx, device: str) -> torch.Tensor:
    return torch.from_numpy(np.stack([records[i].segments_cache for i in idx])).to(device)


def compute_loss(model, anom, norm, ai, ni, cfg_t, device):
    xa = stack_segments(anom, ai, device)
    xn = stack_segments(norm, ni, device)
    out = model(torch.cat([xa, xn]), segment_clips=1)
    sc, lg = out["scores"][..., 0], out["logits"]
    Ba = len(ai)
    labels = torch.tensor([anom[i].class_idx for i in ai], device=device)
    return mil_loss(sc[:Ba], sc[Ba:], lg[:Ba], labels, cfg_t)


def plot_curves(history: list[dict], path: Path, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ep = [h["epoch"] for h in history]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    ax[0].plot(ep, [h["train_loss"] for h in history], label="train")
    ax[0].plot(ep, [h["val_loss"] for h in history], label="val")
    ax[0].set_title("Loss")
    for i, m in enumerate(("roc_auc", "pr_auc"), 1):
        ax[i].plot(ep, [h[f"train_{m}"] for h in history], label="train")
        ax[i].plot(ep, [h[f"val_{m}"] for h in history], label="val")
        ax[i].set_title(f"Video-level {m.upper().replace('_', '-')}")
        ax[i].set_ylim(0, 1.02)
    for a in ax:
        a.set_xlabel("epoch")
        a.legend()
        a.grid(alpha=0.3)
    fig.suptitle(title)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def resolve_segment_clips(cfg_t: dict, train: list[VideoRecord]) -> int:
    v = cfg_t.get("inference_segment_clips", "auto")
    if v == "auto":
        return max(1, int(round(float(np.median([len(r.features) / cfg_t["num_segments"] for r in train])))))
    return int(v)


def train(cfg: dict, run_dir: Path) -> dict:
    set_seed(cfg["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg_t = cfg["train"]
    run_dir.mkdir(parents=True, exist_ok=True)
    save_config(cfg, run_dir / "config.yaml")
    atomic_write_json(run_dir / "environment.json", environment_info())

    train_recs, val_recs = load_split(cfg, "train"), load_split(cfg, "val")
    if not train_recs or not val_recs:
        raise RuntimeError("Empty train or val split. Run data.extract_features first.")
    for r in train_recs + val_recs:
        r.segments_cache = resample_to_segments(r.features, cfg_t["num_segments"])
    split = lambda recs: ([r for r in recs if r.binary_label == 1], [r for r in recs if r.binary_label == 0])
    tr_a, tr_n = split(train_recs)
    va_a, va_n = split(val_recs)
    seg_clips = resolve_segment_clips(cfg_t, train_recs)
    print(f"train: {len(tr_a)} anomalous / {len(tr_n)} normal; val: {len(va_a)} / {len(va_n)}; "
          f"inference segment_clips={seg_clips}; device={device}")

    model = build_model(train_recs[0].features.shape[1], cfg["model"]).to(device)
    if cfg_t["optimizer"] == "adamw":
        opt = torch.optim.AdamW(model.parameters(), lr=cfg_t["lr"], weight_decay=cfg_t["weight_decay"])
    elif cfg_t["optimizer"] == "adam":
        opt = torch.optim.Adam(model.parameters(), lr=cfg_t["lr"], weight_decay=cfg_t["weight_decay"])
    else:
        raise ValueError(cfg_t["optimizer"])
    rng = np.random.default_rng(cfg["seed"])
    half = cfg_t["batch_videos"] // 2
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    history, best, best_key = [], None, (-1.0, -1.0)
    t0 = time.perf_counter()
    for epoch in range(1, cfg_t["epochs"] + 1):
        model.train()
        parts = []
        for ai, ni in make_batches(tr_a, tr_n, half, rng):
            losses = compute_loss(model, tr_a, tr_n, ai, ni, cfg_t, device)
            opt.zero_grad()
            losses["total"].backward()
            if cfg_t.get("grad_clip"):
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg_t["grad_clip"])
            opt.step()
            parts.append({k: float(v.detach()) for k, v in losses.items()})
        model.eval()
        with torch.no_grad():
            vl = compute_loss(model, va_a, va_n, np.arange(len(va_a)), np.arange(len(va_n)), cfg_t, device)
        tr_m = video_level_metrics(model, train_recs, seg_clips, device, cfg_t["topk"])
        va_m = video_level_metrics(model, val_recs, seg_clips, device, cfg_t["topk"])
        h = {"epoch": epoch, "train_loss": float(np.mean([p["total"] for p in parts])),
             "val_loss": float(vl["total"]),
             **{f"train_{k}": float(np.mean([p[k] for p in parts])) for k in ("rank", "sparsity", "smooth", "cls")},
             **{f"val_{k}": float(vl[k]) for k in ("rank", "sparsity", "smooth", "cls")},
             **{f"train_{k}": v for k, v in tr_m.items()}, **{f"val_{k}": v for k, v in va_m.items()},
             "elapsed_s": time.perf_counter() - t0}
        history.append(h)
        key = (np.nan_to_num(va_m["roc_auc"], nan=-1), np.nan_to_num(va_m["pr_auc"], nan=-1))
        improved = key > best_key
        if improved:
            best_key, best = key, h
            save_checkpoint(run_dir / "best.pt", model, {"segment_clips": seg_clips, "epoch": epoch,
                                                        "extraction_tag": cfg["extraction"]["tag"],
                                                        "val_metrics": va_m})
        print(f"ep {epoch:3d} loss {h['train_loss']:.4f}/{h['val_loss']:.4f} "
              f"val ROC {va_m['roc_auc']:.3f} PR {va_m['pr_auc']:.3f} cls {va_m['cls_acc']:.3f}"
              f"{'  *' if improved else ''}")
        atomic_write_json(run_dir / "history.json", history)
    train_time = time.perf_counter() - t0
    save_checkpoint(run_dir / "last.pt", model, {"segment_clips": seg_clips, "epoch": cfg_t["epochs"],
                                                "extraction_tag": cfg["extraction"]["tag"]})
    plot_curves(history, run_dir / "curves.png", run_dir.name)

    summary = {
        "run": run_dir.name,
        "best_epoch": best["epoch"],
        "val_roc_auc": best["val_roc_auc"], "val_pr_auc": best["val_pr_auc"], "val_cls_acc": best["val_cls_acc"],
        "train_time_s": train_time,
        "peak_gpu_memory_mb": torch.cuda.max_memory_allocated() / 2**20 if device == "cuda" else "N/A (CPU)",
        "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
        "temporal_params": model.num_parameters(),
        "checkpoint_bytes": (run_dir / "best.pt").stat().st_size,
        "segment_clips": seg_clips,
        "n_train": len(train_recs), "n_val": len(val_recs),
    }
    atomic_write_json(run_dir / "summary.json", summary)
    print(summary)
    return summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(ap)
    ap.add_argument("--run-name", default="baseline")
    args = ap.parse_args(argv)
    cfg = config_from_args(args)
    train(cfg, Path(cfg["paths"]["runs"]) / args.run_name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
