"""Metric definitions shared by tuning, evaluation, case export and robustness.

Timing rule: a clip's output becomes available at its end time and is held until the next clip
ends (no interpolation). Frame-level AUC assigns each clip's score to that clip's own frames.

Per-video measurements are computed once (``video_measurements``) and aggregated
(``aggregate``), so bootstrap resampling by video is cheap.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from data.clips import clip_label_counts
from inference.systems import SystemOutput, _episodes
from utils.constants import ANOMALY_CLASSES

NA = "N/A"


def held_state_at(ts: np.ndarray, flags: np.ndarray, t: float) -> bool:
    """State shown at time t: the most recent clip with end time <= t (False before the first)."""
    i = np.searchsorted(ts, t, side="right") - 1
    return bool(flags[i]) if i >= 0 else False


def first_time_in_segments(ts: np.ndarray, flags: np.ndarray, segs: list[tuple[float, float]]) -> float | None:
    """Earliest time inside any GT segment at which ``flags`` is shown (held-state rule)."""
    best = None
    for a, b in segs:
        if held_state_at(ts, flags, a):
            t = a
        else:
            idx = np.flatnonzero((ts >= a) & (ts <= b) & flags)
            t = float(ts[idx[0]]) if len(idx) else None
        if t is not None and (best is None or t < best):
            best = t
    return best


def count_label_changes(labels: list[str]) -> int:
    return int(sum(a != b for a, b in zip(labels[:-1], labels[1:])))


def video_measurements(rec, out: SystemOutput) -> dict:
    """Everything needed for the metrics of one video and one system."""
    m = {"video_id": rec.video_id, "y": rec.binary_label, "crime_class": rec.crime_class,
         "duration_s": rec.duration_s, "alarm": bool(out.active.any()), "max_score": float(np.max(out.score)),
         "n_episodes": len(_episodes(out.active)), "label_changes": count_label_changes(out.labels),
         "n_retractions": int(out.video.get("n_retractions", 0))}
    # Class decision for anomalous videos.
    if rec.binary_label == 1:
        verdict = out.video.get("final_verdict_class")
        m["class_pred"] = verdict if verdict else ("Abstain" if m["alarm"] else "Missed")
        shown = [ANOMALY_CLASSES[c] for c in out.cls if c >= 0]
        first_correct = next((i for i, c in enumerate(out.cls) if c >= 0 and ANOMALY_CLASSES[c] == rec.crime_class), None)
        first_wrong = next((i for i, c in enumerate(out.cls) if c >= 0 and ANOMALY_CLASSES[c] != rec.crime_class), None)
        m["any_class_shown"] = bool(shown)
        m["premature"] = first_wrong is not None and first_correct is not None and first_wrong < first_correct
        m["wrong_only"] = first_wrong is not None and first_correct is None
        if verdict:
            k = ANOMALY_CLASSES.index(verdict)
            mask = out.cls == k
            m["verdict_score"] = float(np.mean(out.score[mask])) if mask.any() else float(np.max(out.score))
    # Frame-level AUC inputs.
    if rec.has_temporal_annotation:
        pos, neg = clip_label_counts(rec.clips, rec.frame_gt())
        m["clip_scores"], m["clip_pos"], m["clip_neg"] = out.score.astype(np.float64), pos, neg
    # Delays (anomalous videos with temporal annotations only).
    if rec.binary_label == 1 and rec.segments:
        segs = rec.segments_s()
        onset = segs[0][0]
        ts = out.ts
        m["gt_onset_s"] = onset
        m["early_trigger"] = bool(np.any(out.active[ts < onset]))
        t_alert = first_time_in_segments(ts, out.active, segs)
        t_conf = first_time_in_segments(ts, out.confirmed, segs)
        m["alert_delay_s"] = None if t_alert is None else t_alert - onset
        m["confirm_delay_s"] = None if t_conf is None else t_conf - onset
        m["missed"] = t_alert is None
    return m


# ------------------------------------------------------------------ aggregation
def _safe(fn, *a, **k):
    try:
        return float(fn(*a, **k))
    except ValueError:
        return float("nan")


def binary_counts(y: np.ndarray, p: np.ndarray) -> dict:
    tp = int(((y == 1) & p).sum())
    fp = int(((y == 0) & p).sum())
    fn = int(((y == 1) & ~p).sum())
    tn = int(((y == 0) & ~p).sum())
    prec = tp / (tp + fp) if tp + fp else float("nan")
    rec = tp / (tp + fn) if tp + fn else float("nan")
    f1 = 2 * prec * rec / (prec + rec) if (tp and prec + rec) else 0.0
    return {"precision": prec, "recall": rec, "f1": f1, "accuracy": (tp + tn) / max(1, len(y)),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def frame_auc(ms: list[dict]) -> dict:
    ann = [m for m in ms if "clip_scores" in m]
    if not ann or not any(m["y"] == 1 for m in ann):
        return {"frame_roc_auc": NA, "frame_pr_auc": NA}
    s = np.concatenate([m["clip_scores"] for m in ann])
    pos = np.concatenate([m["clip_pos"] for m in ann]).astype(np.float64)
    neg = np.concatenate([m["clip_neg"] for m in ann]).astype(np.float64)
    scores = np.concatenate([s, s])
    y = np.concatenate([np.ones_like(s), np.zeros_like(s)])
    w = np.concatenate([pos, neg])
    keep = w > 0
    return {"frame_roc_auc": _safe(roc_auc_score, y[keep], scores[keep], sample_weight=w[keep]),
            "frame_pr_auc": _safe(average_precision_score, y[keep], scores[keep], sample_weight=w[keep])}


def class_metrics(ms: list[dict]) -> dict:
    anom = [m for m in ms if m["y"] == 1]
    cols = ANOMALY_CLASSES + ["Abstain", "Missed"]
    cm = {t: {c: 0 for c in cols} for t in ANOMALY_CLASSES}
    for m in anom:
        cm[m["crime_class"]][m["class_pred"]] += 1
    out = {"class_confusion": cm}
    f1s = []
    for k in ANOMALY_CLASSES:
        tp = cm[k][k]
        pred_k = sum(cm[t][k] for t in ANOMALY_CLASSES)
        true_k = sum(cm[k].values())
        p = tp / pred_k if pred_k else float("nan")
        r = tp / true_k if true_k else float("nan")
        f = 2 * p * r / (p + r) if tp else 0.0
        out[f"{k}_precision"], out[f"{k}_recall"], out[f"{k}_f1"] = p, r, f
        f1s.append(f)
    out["macro_f1"] = float(np.mean(f1s))
    covered = [m for m in anom if m["class_pred"] in ANOMALY_CLASSES]
    out["coverage"] = len(covered) / len(anom) if anom else float("nan")
    out["top1_acc_covered"] = (np.mean([m["class_pred"] == m["crime_class"] for m in covered])
                               if covered else float("nan"))
    out["top1_acc_all"] = (sum(m["class_pred"] == m["crime_class"] for m in anom) / len(anom)) if anom else float("nan")
    out["abstentions"] = sum(m["class_pred"] == "Abstain" for m in anom)
    out["missed_videos"] = sum(m["class_pred"] == "Missed" for m in anom)
    shown = [m for m in anom if m["any_class_shown"]]
    out["premature_rate"] = np.mean([m["premature"] for m in shown]) if shown else float("nan")
    out["premature_count"] = sum(m["premature"] for m in shown)
    out["wrong_only_count"] = sum(m["wrong_only"] for m in shown)
    out["n_class_shown"] = len(shown)
    return out


def delay_metrics(ms: list[dict], frame_level_available: bool) -> dict:
    keys = ["alert_delay_median_s", "alert_delay_mean_s", "confirm_delay_median_s", "confirm_delay_mean_s",
            "miss_rate", "confirm_miss_rate", "early_triggers", "n_delay_videos"]
    if not frame_level_available:
        return {k: NA for k in keys}
    d = [m for m in ms if "gt_onset_s" in m]
    if not d:
        return {k: NA for k in keys}
    # Delays exclude early triggers (alarm already on before the annotated onset); reported separately.
    al = [m["alert_delay_s"] for m in d if m["alert_delay_s"] is not None and not m["early_trigger"]]
    co = [m["confirm_delay_s"] for m in d if m["confirm_delay_s"] is not None and not m["early_trigger"]]
    nan = float("nan")
    return {"alert_delay_median_s": float(np.median(al)) if al else nan,
            "alert_delay_mean_s": float(np.mean(al)) if al else nan,
            "confirm_delay_median_s": float(np.median(co)) if co else nan,
            "confirm_delay_mean_s": float(np.mean(co)) if co else nan,
            "miss_rate": float(np.mean([m["missed"] for m in d])),
            "confirm_miss_rate": float(np.mean([m["confirm_delay_s"] is None for m in d])),
            "early_triggers": int(sum(m["early_trigger"] for m in d)),
            "n_delay_videos": len(d)}


def aggregate(ms: list[dict], frame_level_available: bool) -> dict:
    y = np.array([m["y"] for m in ms])
    p = np.array([m["alarm"] for m in ms], dtype=bool)
    out = {f"video_{k}": v for k, v in binary_counts(y, p).items()}
    out["video_roc_auc"] = _safe(roc_auc_score, y, [m["max_score"] for m in ms])
    out["video_pr_auc"] = _safe(average_precision_score, y, [m["max_score"] for m in ms])
    out.update(frame_auc(ms) if frame_level_available else {"frame_roc_auc": NA, "frame_pr_auc": NA})
    out.update(class_metrics(ms))
    normal = [m for m in ms if m["y"] == 0]
    hours = sum(m["duration_s"] for m in normal) / 3600
    out["normal_hours"] = hours
    out["false_alarm_episodes"] = int(sum(m["n_episodes"] for m in normal))
    out["false_alarms_per_hour"] = out["false_alarm_episodes"] / hours if hours else float("nan")
    minutes = sum(m["duration_s"] for m in ms) / 60
    out["label_changes_per_60s"] = sum(m["label_changes"] for m in ms) / minutes if minutes else float("nan")
    n_min = sum(m["duration_s"] for m in normal) / 60
    out["label_changes_per_60s_normal"] = sum(m["label_changes"] for m in normal) / n_min if n_min else float("nan")
    out["retractions"] = int(sum(m["n_retractions"] for m in ms))
    out.update(delay_metrics(ms, frame_level_available))
    out["n_videos"] = len(ms)
    return out


SCALAR_KEYS = ["frame_roc_auc", "frame_pr_auc", "video_roc_auc", "video_pr_auc", "video_precision",
               "video_recall", "video_f1", "video_accuracy", "macro_f1", "Shoplifting_f1", "Shooting_f1",
               "coverage", "top1_acc_covered", "top1_acc_all", "false_alarms_per_hour", "label_changes_per_60s",
               "premature_rate", "alert_delay_median_s", "confirm_delay_median_s", "miss_rate"]


def bootstrap(ms: list[dict], frame_level_available: bool, n: int = 1000, ci: float = 0.95,
              seed: int = 0, keys: list[str] = SCALAR_KEYS) -> dict[str, tuple[float, float]]:
    """Percentile CIs, resampling videos with replacement."""
    rng = np.random.default_rng(seed)
    samples = {k: [] for k in keys}
    for _ in range(n):
        idx = rng.integers(0, len(ms), len(ms))
        agg = aggregate([ms[i] for i in idx], frame_level_available)
        for k in keys:
            v = agg.get(k)
            if isinstance(v, (int, float)) and np.isfinite(v):
                samples[k].append(v)
    lo, hi = (1 - ci) / 2 * 100, (1 + ci) / 2 * 100
    return {k: (float(np.percentile(v, lo)), float(np.percentile(v, hi))) if len(v) >= n // 2 else None
            for k, v in samples.items()}
