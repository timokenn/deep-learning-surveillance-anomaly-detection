"""Compare Systems A, B and C (and C ablations) on the TEST split. Run once, for final reporting.

Thresholds come from evaluation/tune_systems.py (validation). Outputs in ``<run-dir>/eval_test``:
  results.md        Markdown tables (main comparison with bootstrap 95% CIs, confusion matrices,
                    ablation)
  results.json      all metrics and CIs
  per_video.json    per-video measurements, used by evaluation/export_cases.py

Usage:
    python -m evaluation.evaluate --run-dir <run>
"""
from __future__ import annotations

import argparse
from pathlib import Path

from data.dataset import load_split, split_has_frame_annotations
from evaluation.common import MAIN_SYSTEMS, all_variant_names, fmt, fmt_ci, measure, run_on_records
from evaluation.metrics import aggregate, bootstrap
from inference.predict import load_predictions
from utils.config import add_config_args, config_from_args, save_config
from utils.constants import ANOMALY_CLASSES, SCORE_DISCLAIMER
from utils.io import atomic_write_json, atomic_write_text, read_json

MAIN_ROWS = [
    ("Frame-level ROC-AUC", "frame_roc_auc"), ("Frame-level PR-AUC", "frame_pr_auc"),
    ("Video-level ROC-AUC (max score)", "video_roc_auc"), ("Video-level PR-AUC (max score)", "video_pr_auc"),
    ("Video precision", "video_precision"), ("Video recall", "video_recall"), ("Video F1", "video_f1"),
    ("Video accuracy", "video_accuracy"),
    ("Shoplifting F1", "Shoplifting_f1"), ("Shooting F1", "Shooting_f1"), ("Macro-F1 (anomalous videos)", "macro_f1"),
    ("Class coverage", "coverage"), ("Top-1 class accuracy (covered)", "top1_acc_covered"),
    ("Top-1 class accuracy (all anomalous)", "top1_acc_all"),
    ("False alarm episodes / hour (normal)", "false_alarms_per_hour"),
    ("Label changes / 60 s", "label_changes_per_60s"), ("Premature misclassification rate", "premature_rate"),
    ("Median delay to first alert (s)", "alert_delay_median_s"),
    ("Median delay to class verdict (s)", "confirm_delay_median_s"), ("Miss rate", "miss_rate"),
]
COUNT_ROWS = [("Abstentions (alarm, no class)", "abstentions"), ("Missed anomalous videos", "missed_videos"),
              ("Premature misclassifications (count)", "premature_count"),
              ("Wrong class only (count)", "wrong_only_count"), ("Early triggers (before GT onset)", "early_triggers"),
              ("Retractions", "retractions"), ("False alarm episodes", "false_alarm_episodes"),
              ("Normal hours evaluated", "normal_hours"), ("Videos", "n_videos")]


def metric_table(results: dict, names: list[str]) -> list[str]:
    L = ["| Metric | " + " | ".join(names) + " |", "|---" * (len(names) + 1) + "|"]
    for label, k in MAIN_ROWS:
        L.append(f"| {label} | " + " | ".join(fmt_ci(results[n]["metrics"].get(k), results[n]["ci"].get(k))
                                             for n in names) + " |")
    for label, k in COUNT_ROWS:
        L.append(f"| {label} | " + " | ".join(fmt(results[n]["metrics"].get(k)) for n in names) + " |")
    return L


def markdown(results: dict, names: list[str], abl_names: list[str], frame_ok: bool, split: str) -> str:
    L = [f"# Systems A, B, C on the {split} split", "", f"_{SCORE_DISCLAIMER}_", "",
         "Thresholds were set on the validation split. 95% CIs: percentile bootstrap, resampling videos.", ""]
    if not frame_ok:
        L += ["Temporal annotations are incomplete for this split, so frame-level and delay metrics are N/A.", ""]
    L += ["For A and B the first alert and the class verdict happen at the same clip, so their two delay "
          "rows are equal by design. Delays exclude early triggers, which are counted separately.", ""]
    L += ["## Main comparison", ""] + metric_table(results, names)
    L += ["", "## Ablation: System C with one component removed", "",
          "Each variant has its own threshold tuned on validation.", ""] + metric_table(results, abl_names)
    L += ["", "## Video-level confusion matrices (anomaly vs normal)", ""]
    for n in names:
        m = results[n]["metrics"]
        L += [f"**{n}.**", "", "| | Pred normal | Pred anomaly |", "|---|---|---|",
              f"| True normal | {m['video_tn']} | {m['video_fp']} |",
              f"| True anomaly | {m['video_fn']} | {m['video_tp']} |", ""]
    L += ["## Class confusion matrices (anomalous videos; abstentions and misses separate)", ""]
    cols = ANOMALY_CLASSES + ["Abstain", "Missed"]
    for n in names:
        cm = results[n]["metrics"]["class_confusion"]
        L += [f"**{n}.**", "", "| True \\ Pred | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
        for t in ANOMALY_CLASSES:
            L.append(f"| {t} | " + " | ".join(str(cm[t][c]) for c in cols) + " |")
        L.append("")
    return "\n".join(L)


def evaluate(cfg: dict, run_dir: Path, split: str = "test", out_name: str = "eval_test",
             feature_dir: str | None = None, preds_path: Path | None = None, n_boot: int | None = None) -> dict:
    recs = load_split(cfg, split, feature_dir)
    preds = load_predictions(preds_path or run_dir / f"predictions_{split}.pkl")
    tuned = read_json(run_dir / "systems_tuned.json")
    frame_ok = split_has_frame_annotations(recs)
    n_boot = cfg["evaluation"]["bootstrap_samples"] if n_boot is None else n_boot
    out_dir = run_dir / out_name
    names = all_variant_names(tuned)
    results, per_video = {}, {}
    for name in names:
        ms = measure(recs, run_on_records(recs, preds, name, tuned["systems"][name]))
        agg = aggregate(ms, frame_ok)
        ci = bootstrap(ms, frame_ok, n_boot, cfg["evaluation"]["ci"], cfg["seed"]) if n_boot else {}
        results[name] = {"params": tuned["systems"][name], "metrics": agg, "ci": ci}
        per_video[name] = [{k: v for k, v in m.items() if not k.startswith("clip_")} for m in ms]
        print(f"{name:20s} videoF1={fmt(agg['video_f1'])} frameAUC={fmt(agg['frame_roc_auc'])} "
              f"FA/h={fmt(agg['false_alarms_per_hour'])} macroF1={fmt(agg['macro_f1'])}")
    main_names = [n for n in MAIN_SYSTEMS if n in results]
    abl_names = ["C"] + [n for n in names if n not in MAIN_SYSTEMS]
    md = markdown(results, main_names, abl_names, frame_ok, split)
    atomic_write_text(out_dir / "results.md", md)
    atomic_write_json(out_dir / "results.json", {"split": split, "frame_level_available": frame_ok,
                                                 "results": results})
    atomic_write_json(out_dir / "per_video.json", per_video)
    save_config(cfg, out_dir / "config.yaml")
    print(f"Wrote {out_dir / 'results.md'}")
    return results


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(ap)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--bootstrap", type=int, default=None, help="Override number of bootstrap samples")
    args = ap.parse_args(argv)
    evaluate(config_from_args(args), Path(args.run_dir), n_boot=args.bootstrap)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
