"""Tune the alarm threshold of each system on the VALIDATION split only.

For each system (A, B, C and the C ablations) the alarm threshold is chosen from a grid of score
quantiles. For C variants the confirm offset is searched too (``systems.tune_grid.confirm_offsets``).
Selection rule, in order: highest validation video-level F1, then highest top-1 class accuracy over
all anomalous validation videos (abstentions count as wrong), then the higher threshold (fewer
alarms). All other parameters are fixed by the config. The validation split has no temporal
annotations, so only video-level quantities are used here.

Also writes sensitivity presets for the demo (System C), each with the false alarm rate measured on
validation normal videos.

Usage:
    python -m inference.predict --checkpoint <run>/best.pt --splits val test
    python -m evaluation.tune_systems --run-dir <run>
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from data.dataset import load_split
from evaluation.common import ablations, default_c_params, measure, run_on_records
from evaluation.metrics import binary_counts
from inference.predict import load_predictions
from utils.config import add_config_args, config_from_args, save_config
from utils.io import atomic_write_json


def candidate_thresholds(preds: dict, n: int) -> np.ndarray:
    s = np.concatenate([p["scores"] for p in preds.values()])
    return np.unique(np.quantile(s, np.linspace(0.0, 1.0, n)))


def sweep(records, preds, name: str, base: dict, thresholds: np.ndarray, key: str,
          offsets: list[float] | None = None) -> list[dict]:
    rows = []
    normal_h = sum(r.duration_s for r in records if r.binary_label == 0) / 3600
    y = np.array([r.binary_label for r in records])
    n_anom = max(1, int(y.sum()))
    for off in offsets or [None]:
        for t in thresholds:
            params = {**base, key: float(t)}
            if off is not None:
                params["confirm_offset"] = float(off)
            ms = measure(records, run_on_records(records, preds, name, params))
            p = np.array([m["alarm"] for m in ms])
            c = binary_counts(y, p)
            fa = sum(m["n_episodes"] for m in ms if m["y"] == 0)
            acc = sum(m.get("class_pred") == m["crime_class"] for m in ms if m["y"] == 1) / n_anom
            rows.append({"threshold": float(t), "confirm_offset": off, **c, "top1_acc_all": acc,
                         "false_alarms_per_hour": fa / normal_h if normal_h else float("nan")})
    return rows


def _rank(r: dict):
    return (r["f1"], r["top1_acc_all"], r["threshold"])


def pick_best_f1(rows: list[dict]) -> dict:
    return max(rows, key=_rank)


def _params_from_row(base: dict, key: str, row: dict) -> dict:
    out = {**base, key: row["threshold"]}
    if row.get("confirm_offset") is not None:
        out["confirm_offset"] = row["confirm_offset"]
    return out


def pick_recall(rows: list[dict], target: float) -> dict:
    """Highest threshold whose validation recall reaches ``target`` (fewest alarms at that recall)."""
    ok = [r for r in rows if np.isfinite(r["recall"]) and r["recall"] >= target]
    return max(ok, key=lambda r: (r["threshold"], r["top1_acc_all"])) if ok else min(rows, key=lambda r: r["threshold"])


def tune(cfg: dict, run_dir: Path) -> dict:
    val = load_split(cfg, "val")
    preds = load_predictions(run_dir / "predictions_val.pkl")
    th = candidate_thresholds(preds, cfg["systems"]["tune_grid"]["thresholds"])
    sc = cfg["systems"]
    bases = {
        "A": ({}, "threshold"),
        "B": ({k: v for k, v in sc["B"].items() if k != "threshold"}, "threshold"),
        "C": (default_c_params(sc["C"]), "suspicion_threshold"),
    }
    for name, params in ablations(default_c_params(sc["C"])).items():
        bases[name] = (params, "suspicion_threshold")

    tuned = {"split_used": "val", "n_val_videos": len(val), "systems": {}, "val_choice": {}, "sweeps": {}}
    offsets = sc["tune_grid"].get("confirm_offsets")
    for name, (base, key) in bases.items():
        rows = sweep(val, preds, name, base, th, key, offsets if name.startswith("C") else None)
        best = pick_best_f1(rows)
        tuned["systems"][name] = _params_from_row(base, key, best)
        tuned["val_choice"][name] = best
        tuned["sweeps"][name] = rows
        print(f"{name:20s} threshold={best['threshold']:.4f} offset={best['confirm_offset']} val F1={best['f1']:.3f} "
              f"cls acc={best['top1_acc_all']:.3f} "
              f"P={best['precision']:.3f} R={best['recall']:.3f} FA/h={best['false_alarms_per_hour']:.2f}")

    # Presets vary only the suspicion threshold; the confirm offset stays at the tuned value.
    off_c = tuned["systems"]["C"]["confirm_offset"]
    rows_c = [r for r in tuned["sweeps"]["C"] if r["confirm_offset"] == off_c]
    presets = {}
    for pname, spec in sc["sensitivity_presets"].items():
        r = pick_best_f1(rows_c) if spec.get("target") == "best_f1" else pick_recall(rows_c, spec["target_val_recall"])
        presets[pname] = {"suspicion_threshold": r["threshold"], "confirm_offset": off_c, "val_recall": r["recall"],
                          "val_precision": r["precision"], "val_false_alarms_per_hour": r["false_alarms_per_hour"],
                          "label": "measured on validation normal videos"}
    tuned["presets_C"] = presets
    atomic_write_json(run_dir / "systems_tuned.json", tuned)
    save_config(cfg, run_dir / "tune_config.yaml")
    print("Presets:", {k: round(v["suspicion_threshold"], 4) for k, v in presets.items()})
    return tuned


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(ap)
    ap.add_argument("--run-dir", required=True)
    args = ap.parse_args(argv)
    tune(config_from_args(args), Path(args.run_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
