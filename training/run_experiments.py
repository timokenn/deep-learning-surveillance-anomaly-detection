"""Controlled experiments. Each changes one variable from the baseline; same splits and seed.

  baseline  configs/experiments/baseline.yaml
  E1        configs/experiments/e1_lr1e-4.yaml        learning rate 1e-4
  E2        configs/experiments/e2_no_smoothness.yaml temporal smoothness loss off
  E3        configs/experiments/e3_vitl14.yaml        ViT-L-14 features (optional, --with-e3)

For each run: train, plot curves, predict val and test. The comparison table lists validation
metrics (used for selection), test metrics (reported only, threshold-free: video- and frame-level
ROC/PR-AUC of the raw score), training time and parameter counts including the frozen encoder.
The best run on validation (ROC-AUC, ties by PR-AUC) is copied to ``runs/selected`` and is the
checkpoint shared by Systems A, B and C.

Automatic curve flags (overfitting, underfitting, instability) use fixed rules stated in the table
footnote. They are prompts to look at the curves, not conclusions.

Usage:
    python -m training.run_experiments            # baseline, E1, E2
    python -m training.run_experiments --with-e3  # also E3 (extract ViT-L-14 features first)
    python -m training.run_experiments --only E1  # rerun one
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np

from utils.config import REPO_ROOT, add_config_args, load_config
from utils.io import atomic_write_json, atomic_write_text, read_json

EXPERIMENTS = {
    "baseline": ("configs/experiments/baseline.yaml", "none (reference)"),
    "E1": ("configs/experiments/e1_lr1e-4.yaml", "train.lr 1e-3 -> 1e-4"),
    "E2": ("configs/experiments/e2_no_smoothness.yaml", "train.use_smoothness true -> false"),
    "E3": ("configs/experiments/e3_vitl14.yaml", "extraction.encoder ViT-B-16 -> ViT-L-14"),
}
_ENC_PARAMS: dict = {}


def encoder_params(name: str) -> int:
    if name not in _ENC_PARAMS:
        import open_clip

        m = open_clip.create_model(name, pretrained=None, device="cpu")
        _ENC_PARAMS[name] = sum(p.numel() for p in m.visual.parameters())
        del m
    return _ENC_PARAMS[name]


def curve_flags(history: list[dict]) -> list[str]:
    flags = []
    vl = np.array([h["val_loss"] for h in history])
    tl = np.array([h["train_loss"] for h in history])
    vr = np.array([h["val_roc_auc"] for h in history], dtype=float)
    tr = np.array([h["train_roc_auc"] for h in history], dtype=float)
    best = int(np.nanargmax(vr))
    if len(vl) >= 10 and vl[-1] > 1.2 * vl.min() and tl[-1] < tl[best] and np.nanmax(vr) - vr[-1] > 0.05:
        flags.append("possible overfitting (val loss rose >20% above its minimum while train loss fell; "
                     "final val ROC-AUC >0.05 below best)")
    if np.nanmax(tr) < 0.8:
        flags.append("possible underfitting (train ROC-AUC never reached 0.8)")
    tail = vr[-10:]
    if len(tail) >= 5 and np.nanstd(tail) > 0.05:
        flags.append(f"unstable validation ROC-AUC (std {np.nanstd(tail):.3f} over last 10 epochs)")
    return flags


def test_ranking_metrics(cfg, run_dir: Path) -> dict:
    from data.dataset import load_split, split_has_frame_annotations
    from evaluation.metrics import aggregate, video_measurements
    from inference.predict import load_predictions
    from inference.systems import run_system_a

    recs = load_split(cfg, "test")
    preds = load_predictions(run_dir / "predictions_test.pkl")
    ms = [video_measurements(r, run_system_a(preds[r.video_id]["scores"], preds[r.video_id]["probs"],
                                             r.clips.end_ts.to_numpy(), 1.1)) for r in recs]
    agg = aggregate(ms, split_has_frame_annotations(recs))
    return {k: agg[k] for k in ("video_roc_auc", "video_pr_auc", "frame_roc_auc", "frame_pr_auc")}


def run_one(name: str, base_args, skip_train: bool) -> dict:
    from inference.predict import main as predict_main
    from training.train_baseline import train

    exp_file, change = EXPERIMENTS[name]
    cfg = load_config(base_args.config, base_args.overrides, REPO_ROOT / exp_file)
    run_dir = Path(cfg["paths"]["runs"]) / name
    if not (skip_train and (run_dir / "summary.json").exists()):
        if not Path(cfg["paths"]["metadata"]).exists():
            raise FileNotFoundError(f"{name}: features for {cfg['extraction']['tag']} not extracted "
                                    f"({cfg['paths']['metadata']} missing)")
        train(cfg, run_dir)
    ov = ["--set"] + list(base_args.overrides or [])
    predict_main(["--checkpoint", str(run_dir / "best.pt"), "--splits", "val", "test",
                  "--experiment", str(REPO_ROOT / exp_file)] + (["--config", base_args.config] if base_args.config else []) + ov)
    summ = read_json(run_dir / "summary.json")
    hist = read_json(run_dir / "history.json")
    enc = encoder_params(cfg["extraction"]["encoder"])
    return {"name": name, "change": change, "run_dir": str(run_dir), "encoder": cfg["extraction"]["encoder"],
            "lr": cfg["train"]["lr"], "smoothness": cfg["train"]["use_smoothness"], **summ,
            **{f"test_{k}": v for k, v in test_ranking_metrics(cfg, run_dir).items()},
            "encoder_params": enc, "total_params": enc + summ["temporal_params"], "flags": curve_flags(hist),
            "history": hist}


def comparison(rows: list[dict], out: Path, selected: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from evaluation.common import fmt

    cols = [("Run", "name"), ("Change", "change"), ("Best epoch", "best_epoch"), ("Val ROC-AUC", "val_roc_auc"),
            ("Val PR-AUC", "val_pr_auc"), ("Val class acc", "val_cls_acc"), ("Test video ROC-AUC", "test_video_roc_auc"),
            ("Test video PR-AUC", "test_video_pr_auc"), ("Test frame ROC-AUC", "test_frame_roc_auc"),
            ("Test frame PR-AUC", "test_frame_pr_auc"), ("Train time (s)", "train_time_s"),
            ("Peak GPU MB", "peak_gpu_memory_mb"), ("Temporal params", "temporal_params"),
            ("Encoder params (frozen)", "encoder_params"), ("Total params", "total_params")]
    L = ["# Controlled experiments", "", "Selection uses validation only. Test columns are reported once and were "
         "not used for any choice.", "", "| " + " | ".join(c[0] for c in cols) + " |", "|---" * len(cols) + "|"]
    for r in rows:
        L.append("| " + " | ".join(fmt(r.get(k)) if not isinstance(r.get(k), str) else r[k] for _, k in cols) + " |")
    L += ["", f"**Selected on validation: {selected}.**", "", "## Curve flags", "",
          "Rules: overfitting = val loss >20% above its minimum at the end while train loss fell and final val "
          "ROC-AUC is >0.05 below its best; underfitting = train ROC-AUC never reached 0.8; unstable = std of val "
          "ROC-AUC over the last 10 epochs >0.05. Confirm by looking at the curves.", ""]
    for r in rows:
        L.append(f"{r['name']}: " + ("; ".join(r["flags"]) if r["flags"] else "no flag raised by these rules"))
        L.append("")
    L += [f"![{r['name']}]({Path(r['run_dir']).name}/curves.png)" for r in rows]
    atomic_write_text(out / "experiments.md", "\n".join(L))
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for r in rows:
        ep = [h["epoch"] for h in r["history"]]
        ax[0].plot(ep, [h["val_loss"] for h in r["history"]], label=r["name"])
        ax[1].plot(ep, [h["val_roc_auc"] for h in r["history"]], label=r["name"])
    ax[0].set_title("Validation loss")
    ax[1].set_title("Validation video ROC-AUC")
    for a in ax:
        a.legend()
        a.grid(alpha=0.3)
        a.set_xlabel("epoch")
    fig.tight_layout()
    fig.savefig(out / "experiments_val_curves.png", dpi=120)
    plt.close(fig)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(ap)
    ap.add_argument("--with-e3", action="store_true")
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--skip-trained", action="store_true", help="Reuse finished runs")
    args = ap.parse_args(argv)
    names = args.only or ["baseline", "E1", "E2"] + (["E3"] if args.with_e3 else [])
    rows = [run_one(n, args, args.skip_trained) for n in names]
    cfg = load_config(args.config, args.overrides)
    runs = Path(cfg["paths"]["runs"])
    # Include earlier finished runs in the table so --only does not drop them.
    done = {r["name"] for r in rows}
    for n in EXPERIMENTS:
        if n not in done and (runs / n / "summary.json").exists() and (runs / n / "predictions_test.pkl").exists():
            rows.append(run_one(n, args, True))
    rows.sort(key=lambda r: list(EXPERIMENTS).index(r["name"]))
    best = max(rows, key=lambda r: (np.nan_to_num(r["val_roc_auc"], nan=-1), np.nan_to_num(r["val_pr_auc"], nan=-1)))
    sel = runs / "selected"
    sel.mkdir(parents=True, exist_ok=True)
    for f in ("best.pt", "config.yaml", "summary.json", "history.json", "curves.png", "predictions_val.pkl",
              "predictions_test.pkl", "environment.json"):
        src = Path(best["run_dir"]) / f
        if src.exists():
            shutil.copy2(src, sel / f)
    atomic_write_json(sel / "selected.json", {"selected": best["name"], "rule": "max val ROC-AUC, ties by val PR-AUC",
                                              "candidates": {r["name"]: [r["val_roc_auc"], r["val_pr_auc"]] for r in rows}})
    atomic_write_json(runs / "experiments.json", [{k: v for k, v in r.items() if k != "history"} for r in rows])
    comparison(rows, runs, best["name"])
    print(f"Selected {best['name']} -> {sel}. Table: {runs / 'experiments.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
