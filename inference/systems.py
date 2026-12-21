"""Systems A, B and C. All three take the same per-clip scores and class probabilities from the
same trained checkpoint and differ only in post-processing.

* A: raw baseline. A clip is an alarm if its raw score >= threshold. The class shown is argmax p_t.
* B: causal moving average of scores and class probabilities plus hysteresis: an alarm starts after
  ``min_persist_clips`` clips at or above the threshold and ends when the average falls below
  ``threshold - exit_margin``.
* C: staged detector (inference/state_machine.py) with EMA, entropy gating and hysteresis.

Each system returns a ``SystemOutput`` with per-clip arrays and a video summary, so metrics treat
all three the same way. Timing rule: a clip's output is available at its end time ``ts`` and is
held until the next clip ends.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from inference.state_machine import StateMachineConfig, run_state_machine
from utils.constants import ANOMALY_CLASSES, STATE_CONFIRMED_PREFIX, STATE_NORMAL


@dataclass
class SystemOutput:
    name: str
    ts: np.ndarray            # (T,) clip end times in seconds
    score: np.ndarray         # (T,) score used by the system (raw, moving average or EMA)
    active: np.ndarray        # (T,) bool, any alarm state
    confirmed: np.ndarray     # (T,) bool, a class is shown
    cls: np.ndarray           # (T,) int, class shown or -1
    labels: list[str]         # (T,) displayed label
    video: dict = field(default_factory=dict)
    events: list = field(default_factory=list)
    extra: dict = field(default_factory=dict)


def causal_mean(x: np.ndarray, window: int) -> np.ndarray:
    if window <= 1:
        return np.asarray(x, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    c = np.concatenate([np.zeros((1,) + x.shape[1:]), np.cumsum(x, axis=0)])
    t = np.arange(1, len(x) + 1)
    lo = np.maximum(0, t - window)
    cnt = (t - lo).reshape((-1,) + (1,) * (x.ndim - 1))
    return (c[t] - c[lo]) / cnt


def _episodes(active: np.ndarray) -> list[tuple[int, int]]:
    """Inclusive (start, end) clip indices of each run of True."""
    eps, start = [], None
    for i, a in enumerate(active):
        if a and start is None:
            start = i
        elif not a and start is not None:
            eps.append((start, i - 1))
            start = None
    if start is not None:
        eps.append((start, len(active) - 1))
    return eps


def _summary_from_arrays(score, raw, active, cls, ts, probs) -> dict:
    eps = _episodes(active)
    verdict_class = None
    if active.any():
        verdict_class = ANOMALY_CLASSES[int(np.asarray(probs)[active].mean(0).argmax())]
    first = int(np.argmax(active)) if active.any() else None
    return {
        "alarm": bool(active.any()),
        "onset_ts": float(ts[first]) if first is not None else None,
        "verdict_ts": float(ts[first]) if first is not None else None,
        "peak_ts": float(ts[int(np.argmax(raw))]) if len(raw) else None,
        "peak_score": float(np.max(raw)) if len(raw) else None,
        "first_verdict_class": ANOMALY_CLASSES[int(cls[first])] if first is not None else None,
        "final_verdict_class": verdict_class,
        "n_episodes": len(eps),
        "n_retractions": 0,
        "max_score": float(np.max(score)) if len(score) else float("nan"),
    }


def run_system_a(scores, probs, ts, threshold: float) -> SystemOutput:
    scores, probs, ts = np.asarray(scores), np.asarray(probs), np.asarray(ts)
    active = scores >= threshold
    cls = np.where(active, probs.argmax(1), -1)
    labels = [f"{STATE_CONFIRMED_PREFIX}{ANOMALY_CLASSES[c]}" if c >= 0 else STATE_NORMAL for c in cls]
    return SystemOutput("A", ts, scores, active, active.copy(), cls, labels,
                        _summary_from_arrays(scores, scores, active, cls, ts, probs))


def run_system_b(scores, probs, ts, threshold: float, window_clips: int = 5, exit_margin: float = 0.1,
                 min_persist_clips: int = 2) -> SystemOutput:
    scores, probs, ts = np.asarray(scores), np.asarray(probs), np.asarray(ts)
    ma = causal_mean(scores, window_clips)
    pma = causal_mean(probs, window_clips)
    active = np.zeros(len(scores), dtype=bool)
    on, run = False, 0
    for t, v in enumerate(ma):
        run = run + 1 if v >= threshold else 0
        if not on and run >= max(1, min_persist_clips):
            on = True
        elif on and v < threshold - exit_margin:
            on = False
        active[t] = on
    cls = np.where(active, pma.argmax(1), -1)
    labels = [f"{STATE_CONFIRMED_PREFIX}{ANOMALY_CLASSES[c]}" if c >= 0 else STATE_NORMAL for c in cls]
    return SystemOutput("B", ts, ma, active, active.copy(), cls, labels,
                        _summary_from_arrays(ma, scores, active, cls, ts, pma))


def run_system_c(scores, probs, ts, sm_cfg: StateMachineConfig) -> SystemOutput:
    steps, summ = run_state_machine(np.asarray(scores), np.asarray(probs), np.asarray(ts), sm_cfg)
    labels = [s.state for s in steps]
    active = np.array([lab != STATE_NORMAL for lab in labels], dtype=bool)
    confirmed = np.array([s.cls >= 0 for s in steps], dtype=bool)
    cls = np.array([s.cls for s in steps], dtype=int)
    ema = np.array([s.ema for s in steps])
    summ.update({"alarm": bool(active.any()), "max_score": float(ema.max()) if len(ema) else float("nan")})
    return SystemOutput("C", np.asarray(ts), ema, active, confirmed, cls, labels, summ, summ["events"],
                        {"entropy": np.array([s.entropy for s in steps])})


def build_sm_config(c_cfg: dict, threshold: float | None = None) -> StateMachineConfig:
    d = dict(c_cfg)
    if threshold is not None:
        d["suspicion_threshold"] = threshold
    return StateMachineConfig.from_dict(d)


def run_system(name: str, scores, probs, ts, params: dict) -> SystemOutput:
    if name == "A":
        return run_system_a(scores, probs, ts, params["threshold"])
    if name == "B":
        return run_system_b(scores, probs, ts, params["threshold"], params["window_clips"],
                            params["exit_margin"], params["min_persist_clips"])
    if name.startswith("C"):
        return run_system_c(scores, probs, ts, StateMachineConfig.from_dict(params))
    raise ValueError(name)


def ablation_variants(c_params: dict) -> dict[str, dict]:
    """System C with one component removed at a time."""
    no_smooth = {**c_params, "ema_alpha": 1.0, "class_ema_alpha": 1.0}
    no_hyst = {**c_params, "exit_margin": 0.0, "min_persist_clips": 1, "cooldown_clips": 0}
    no_entropy = {**c_params, "max_entropy": 1.0}
    return {"C-no-smoothing": no_smooth, "C-no-hysteresis": no_hyst, "C-no-entropy-gate": no_entropy}
