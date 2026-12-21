"""Helpers shared by tuning, evaluation, case export and robustness."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from evaluation.metrics import video_measurements
from inference.systems import ablation_variants, run_system

MAIN_SYSTEMS = ["A", "B", "C"]


def system_params(tuned: dict, name: str) -> dict:
    return tuned["systems"][name]


def run_on_records(records, preds: dict, name: str, params: dict) -> list:
    outs = []
    for r in records:
        p = preds[r.video_id]
        outs.append(run_system(name, p["scores"], p["probs"], r.clips.end_ts.to_numpy(), params))
    return outs


def measure(records, outs) -> list[dict]:
    return [video_measurements(r, o) for r, o in zip(records, outs)]


def all_variant_names(tuned: dict) -> list[str]:
    return MAIN_SYSTEMS + [k for k in tuned["systems"] if k not in MAIN_SYSTEMS]


def fmt(v, digits: int = 3) -> str:
    if v is None:
        return "TBD"
    if isinstance(v, str):
        return v
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if not np.isfinite(v):
        return "N/A"
    return f"{v:.{digits}f}"


def fmt_ci(v, ci) -> str:
    s = fmt(v)
    if ci and isinstance(v, (int, float)) and np.isfinite(v):
        s += f" [{ci[0]:.3f}, {ci[1]:.3f}]"
    return s


def default_c_params(cfg_c: dict) -> dict:
    return {k: v for k, v in cfg_c.items() if k != "suspicion_threshold"}


def ablations(c_params: dict) -> dict:
    return ablation_variants(c_params)


def selected_dir(cfg: dict) -> Path:
    return Path(cfg["paths"]["runs"]) / "selected"
