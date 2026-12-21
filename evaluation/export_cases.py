"""Select 6 test cases by fixed rules, analyse errors over the whole test set, export timelines.

Case rules (System C unless stated; a video already chosen is skipped and the next candidate taken):
1. correct_with_suspicion: correct final verdict, Early Suspicion before the verdict, confirmation
   delay closest to the median of such videos.
2. baseline_false_alarms: normal video with the most System A false alarm episodes.
3. staged_false_alarms: normal video with the most System C false alarm episodes.
4. confident_wrong_class: wrong final class verdict with the highest mean score while confirmed.
5. longest_delay: detected anomaly (not an early trigger) with the longest delay to first alert.
6. missed_anomaly: missed anomalous video with the lowest maximum EMA score.
Ties are broken by video_id. If no video satisfies a rule, the case is reported as not found.

Outputs in ``<run-dir>/cases``: cases.json, per-second timelines (<case>_<video>.json), comparison
plots (.png), error_table.csv, error_patterns.md and outcome_frequencies.md.
Suggested causes are hypotheses based on measured video statistics until someone checks the footage.

Usage:
    python -m evaluation.export_cases --run-dir <run>
"""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from data.dataset import load_split
from evaluation.common import MAIN_SYSTEMS, measure, run_on_records
from evaluation.timeline import per_second, plot_comparison
from inference.predict import load_predictions
from utils.config import add_config_args, config_from_args
from utils.io import atomic_write_csv, atomic_write_json, atomic_write_text, read_json


def _pick(cands: list, key, used: set, reverse: bool = True):
    cands = sorted(cands, key=lambda m: m["video_id"])
    cands = sorted(cands, key=key, reverse=reverse)
    for m in cands:
        if m["video_id"] not in used:
            return m
    return None


def select_cases(ms: dict[str, list[dict]], outs_c: dict) -> dict:
    A = {m["video_id"]: m for m in ms["A"]}
    C = ms["C"]
    used, cases = set(), {}

    def add(name, m, rule):
        cases[name] = {"video_id": m["video_id"] if m else None, "rule": rule}
        if m:
            used.add(m["video_id"])

    good = [m for m in C if m["y"] == 1 and m.get("class_pred") == m["crime_class"] and m.get("confirm_delay_s") is not None
            and not m.get("early_trigger") and outs_c[m["video_id"]].video.get("onset_ts") is not None
            and outs_c[m["video_id"]].video["onset_ts"] < (outs_c[m["video_id"]].video.get("verdict_ts") or -1)]
    med = float(np.median([m["confirm_delay_s"] for m in good])) if good else None
    add("1_correct_with_suspicion", _pick(good, lambda m: -abs(m["confirm_delay_s"] - med), used) if good else None,
        f"correct verdict after suspicion, delay closest to median ({med})")
    normals_a = [A[m["video_id"]] for m in C if m["y"] == 0 and A[m["video_id"]]["n_episodes"] > 0]
    add("2_baseline_false_alarms", _pick(normals_a, lambda m: m["n_episodes"], used), "most System A false alarms")
    normals_c = [m for m in C if m["y"] == 0 and m["n_episodes"] > 0]
    add("3_staged_false_alarms", _pick(normals_c, lambda m: m["n_episodes"], used), "most System C false alarms")
    wrong = [m for m in C if m["y"] == 1 and m.get("class_pred") not in (m["crime_class"], "Abstain", "Missed")]
    add("4_confident_wrong_class", _pick(wrong, lambda m: m.get("verdict_score", 0.0), used),
        "highest-scoring wrong class verdict")
    late = [m for m in C if m.get("alert_delay_s") is not None and not m.get("early_trigger")]
    add("5_longest_delay", _pick(late, lambda m: m["alert_delay_s"], used), "longest delay to first alert")
    missed = [m for m in C if m.get("missed")]
    add("6_missed_anomaly", _pick(missed, lambda m: m["max_score"], used, reverse=False), "missed, lowest max score")
    return cases


def prediction_label(m: dict) -> str:
    if m["y"] == 1:
        return m["class_pred"]
    return "Alarm" if m["alarm"] else "Normal"


def error_table(recs, ms: dict[str, list[dict]]) -> pd.DataFrame:
    meta = pd.DataFrame([r.meta for r in recs]).set_index("video_id")
    q_b = meta.brightness_mean.quantile(0.25)
    q_s = meta.sharpness_mean.quantile(0.25)
    rows = []
    for i, r in enumerate(recs):
        row = {"video_id": r.video_id, "true_label": r.crime_class}
        for n in MAIN_SYSTEMS:
            m = ms[n][i]
            pred = prediction_label(m)
            row[f"pred_{n}"] = pred
            row[f"correct_{n}"] = pred == (r.crime_class if r.binary_label else "Normal")
        md = meta.loc[r.video_id]
        flags = []
        if md.brightness_mean <= q_b:
            flags.append("low light (bottom 25% brightness)")
        if md.sharpness_mean <= q_s:
            flags.append("blur or low detail (bottom 25% sharpness)")
        if md.height < 240:
            flags.append("low resolution")
        row.update({"brightness_mean": md.brightness_mean, "sharpness_mean": md.sharpness_mean,
                    "resolution": f"{int(md.width)}x{int(md.height)}", "fps": md.fps, "duration_s": md.duration_s,
                    "measured_flags": "; ".join(flags),
                    "hypothesised_cause": ("Hypothesis: " + "; ".join(flags)) if flags and not row["correct_C"] else "",
                    "observed_condition": "TBD (check footage: occlusion, crowding, camera angle, quality)"})
        rows.append(row)
    return pd.DataFrame(rows)


def patterns_md(df: pd.DataFrame) -> str:
    L = ["# Error patterns on the test split", "",
         "Causes below are hypotheses from measured statistics until the footage is checked. "
         "Occlusion and crowding cannot be measured automatically and stay TBD.", ""]
    for n in MAIN_SYSTEMS:
        err = df[~df[f"correct_{n}"]]
        pairs = Counter(zip(err.true_label, err[f"pred_{n}"]))
        L += [f"## System {n}", "", f"Errors: {len(err)} of {len(df)} videos.", "",
              "| True | Predicted | Count |", "|---|---|---|"]
        L += [f"| {t} | {p} | {c} |" for (t, p), c in pairs.most_common()]
        L += [""]
        for flag in ("low light", "blur", "low resolution"):
            has = df.measured_flags.str.contains(flag)
            if has.any():
                e1 = 1 - df.loc[has, f"correct_{n}"].mean()
                e0 = 1 - df.loc[~has, f"correct_{n}"].mean() if (~has).any() else float("nan")
                L.append(f"Error rate with '{flag}': {e1:.3f} (n={int(has.sum())}); without: {e0:.3f} "
                         f"(n={int((~has).sum())}).")
        L.append("")
    return "\n".join(L)


def outcomes_md(ms: dict[str, list[dict]]) -> str:
    A, C = ms["A"], ms["C"]
    anom = [(a, c) for a, c in zip(A, C) if a["y"] == 1]
    ok = lambda m: m.get("class_pred") == m["crime_class"]
    cnt = Counter()
    for a, c in anom:
        cnt[("both correct" if ok(a) and ok(c) else "C correct, A wrong" if ok(c) else
             "A correct, C wrong or abstained (baseline better)" if ok(a) else "both wrong or no verdict")] += 1
    norm = [(a, c) for a, c in zip(A, C) if a["y"] == 0]
    nc = Counter()
    for a, c in norm:
        nc[("C fewer false alarms" if c["n_episodes"] < a["n_episodes"] else
            "A fewer false alarms (baseline better)" if a["n_episodes"] < c["n_episodes"] else "same count")] += 1
    L = ["# Outcome frequencies (System A vs System C, test split)", "",
         f"## Anomalous videos (class verdict), n={len(anom)}", "", "| Outcome | Count | Share |", "|---|---|---|"]
    L += [f"| {k} | {v} | {v / max(1, len(anom)):.3f} |" for k, v in cnt.most_common()]
    L += ["", f"## Normal videos (false alarm episodes), n={len(norm)}", "", "| Outcome | Count | Share |",
          "|---|---|---|"]
    L += [f"| {k} | {v} | {v / max(1, len(norm)):.3f} |" for k, v in nc.most_common()]
    return "\n".join(L)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(ap)
    ap.add_argument("--run-dir", required=True)
    args = ap.parse_args(argv)
    cfg = config_from_args(args)
    run_dir = Path(args.run_dir)
    out_dir = run_dir / "cases"
    recs = load_split(cfg, "test")
    preds = load_predictions(run_dir / "predictions_test.pkl")
    tuned = read_json(run_dir / "systems_tuned.json")
    outs = {n: run_on_records(recs, preds, n, tuned["systems"][n]) for n in MAIN_SYSTEMS}
    ms = {n: measure(recs, outs[n]) for n in MAIN_SYSTEMS}
    by_id = {r.video_id: i for i, r in enumerate(recs)}
    cases = select_cases(ms, {r.video_id: o for r, o in zip(recs, outs["C"])})

    thr = {"A": tuned["systems"]["A"]["threshold"], "B": tuned["systems"]["B"]["threshold"],
           "C": tuned["systems"]["C"]["suspicion_threshold"]}
    for name, case in cases.items():
        vid = case["video_id"]
        if vid is None:
            print(f"{name}: no video satisfies the rule")
            continue
        i = by_id[vid]
        r = recs[i]
        o = {n: outs[n][i] for n in MAIN_SYSTEMS}
        case.update({"true_label": r.crime_class, "duration_s": r.duration_s,
                     **{f"pred_{n}": prediction_label(ms[n][i]) for n in MAIN_SYSTEMS},
                     "C_summary": {k: v for k, v in o["C"].video.items() if k != "events"},
                     "C_events": o["C"].events})
        atomic_write_json(out_dir / f"{name}_{vid}.json", {
            "video_id": vid, "true_label": r.crime_class, "gt_segments_s": r.segments_s(),
            "timing_rule": "value at second t = output of the latest clip ending at or before t",
            "per_second": {n: per_second(o[n], r.duration_s) for n in MAIN_SYSTEMS}})
        plot_comparison(o, thr, r.segments_s(), out_dir / f"{name}_{vid}.png",
                        f"{name}: {vid} (true: {r.crime_class})", r.duration_s)
        print(f"{name}: {vid}")
    atomic_write_json(out_dir / "cases.json", cases)
    df = error_table(recs, ms)
    atomic_write_csv(out_dir / "error_table.csv", df)
    atomic_write_text(out_dir / "error_patterns.md", patterns_md(df))
    atomic_write_text(out_dir / "outcome_frequencies.md", outcomes_md(ms))
    print(f"Wrote {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
