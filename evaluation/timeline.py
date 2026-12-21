"""Per-second timelines and comparison plots (held-state rule, no interpolation)."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from inference.systems import SystemOutput
from utils.constants import STATE_CONFIRMED_PREFIX, STATE_NORMAL, STATE_SUSPICION, STATE_UNCERTAIN

STATE_COLORS = {STATE_NORMAL: "#2e7d32", STATE_SUSPICION: "#f9a825", STATE_UNCERTAIN: "#9e9e9e",
                "Confirmed": "#c62828"}


def state_color(label: str) -> str:
    if label.startswith(STATE_CONFIRMED_PREFIX) or label.startswith("Anomaly"):
        return STATE_COLORS["Confirmed"]
    return STATE_COLORS.get(label, "#2e7d32")


def per_second(out: SystemOutput, duration_s: float) -> list[dict]:
    """State shown at each whole second: output of the latest clip ending at or before t."""
    rows = []
    for t in range(int(np.floor(duration_s)) + 1):
        i = int(np.searchsorted(out.ts, t, side="right") - 1)
        if i < 0:
            rows.append({"t": t, "score": None, "label": None, "note": "no clip finished yet"})
        else:
            rows.append({"t": t, "score": float(out.score[i]), "label": out.labels[i], "clip_idx": i})
    return rows


def plot_comparison(outs: dict[str, SystemOutput], thresholds: dict[str, float], gt_segments_s, path: Path,
                    title: str, duration_s: float) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = list(outs)
    fig, axes = plt.subplots(len(names), 1, figsize=(12, 2.3 * len(names)), sharex=True)
    axes = np.atleast_1d(axes)
    for ax, n in zip(axes, names):
        o = outs[n]
        ts = np.concatenate([[0.0], o.ts])
        for i, lab in enumerate(o.labels):        # state shown from this clip's end to the next
            end = o.ts[i + 1] if i + 1 < len(o.ts) else duration_s
            ax.axvspan(o.ts[i], end, ymin=0, ymax=0.08, color=state_color(lab), lw=0)
        ax.step(ts, np.concatenate([[np.nan], o.score]), where="post", color="#1565c0", lw=1.2, label="score")
        if n in thresholds:
            ax.axhline(thresholds[n], color="k", ls="--", lw=0.8, label="threshold")
        for a, b in gt_segments_s or []:
            ax.axvspan(a, b, color="#ef9a9a", alpha=0.3, lw=0)
        for e in o.events or []:
            if e["type"] in ("onset", "verdict", "retracted"):
                ax.axvline(e["ts"], color={"onset": "#f9a825", "verdict": "#c62828", "retracted": "#6a1b9a"}[e["type"]],
                           lw=1, ls=":")
        ax.set_ylim(-0.02, 1.02)
        ax.set_ylabel(f"System {n}")
        ax.grid(alpha=0.2)
    axes[0].legend(loc="upper right", fontsize=8)
    axes[-1].set_xlabel("time (s); shaded red = annotated anomaly; bottom strip = state shown")
    fig.suptitle(title)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
