"""Causal hysteresis state machine for the staged "Suspicion -> Verdict" timeline (System C).

Inputs per clip (available at the clip's end time ``ts``): anomaly score s_t and class
probabilities p_t over the anomaly classes. The machine keeps

* ``ema``       exponential moving average of the score: ema_t = a * s_t + (1 - a) * ema_{t-1}
* ``class_ema`` EMA of p_t inside the current episode (reset when the episode ends)
* ``entropy``   normalised entropy of class_ema, H / log(C), in [0, 1]

Thresholds: suspicion threshold T_s, confirm threshold T_c >= T_s, exit level T_s - exit_margin.
"Class gate" at a clip: ema >= T_c and entropy <= max_entropy, voting for argmax(class_ema).

State transition table (checked in this order, one transition per clip)

| From              | Condition                                                         | To                 | Event      |
|-------------------|-------------------------------------------------------------------|--------------------|------------|
| Normal            | ema >= T_s and cooldown finished                                  | Early Suspicion    | onset      |
| any non-Normal    | ema < T_s - exit_margin                                           | Normal             | exit       |
| Early Suspicion   | class gate passed for the same class k on min_persist clips in a row | Confirmed: k     | verdict    |
| Early Suspicion   | ema >= T_c for min_persist clips in a row but class gate not passed | Uncertain Anomaly | uncertain  |
| Uncertain Anomaly | class gate passed for class k on min_persist clips in a row       | Confirmed: k       | verdict    |
| Uncertain Anomaly | ema < T_c - exit_margin                                           | Early Suspicion    | deescalate |
| Confirmed: k      | every recheck_interval clips: of those clips with ema >= T_c, fewer | Uncertain Anomaly | retracted  |
|                   | than half had argmax(class_ema) == k and entropy <= max_entropy   |                    |            |
| otherwise         |                                                                   | unchanged          |            |

After ``exit`` the machine waits ``cooldown_clips`` clips before a new onset. A verdict can only
change class through Uncertain Anomaly (retract, then confirm again). Only clips that still have
high anomaly evidence (ema >= T_c) vote in a recheck, so a verdict is not withdrawn just because the
event is fading; if no clip votes, the verdict stands. A retraction logs its own
timestamp; the original ``verdict_ts`` is kept. ``peak_ts`` is the time of the highest raw score
seen so far.

The scores are model outputs, not calibrated probabilities, and the states are not legal judgments.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

from utils.constants import (ANOMALY_CLASSES, STATE_CONFIRMED_PREFIX, STATE_NORMAL, STATE_SUSPICION,
                             STATE_UNCERTAIN)


@dataclass
class StateMachineConfig:
    suspicion_threshold: float = 0.5
    confirm_offset: float = 0.1
    max_entropy: float = 0.6
    min_persist_clips: int = 3
    exit_margin: float = 0.1
    recheck_interval: int = 4
    cooldown_clips: int = 4
    ema_alpha: float = 0.3
    class_ema_alpha: float = 0.3

    @property
    def confirm_threshold(self) -> float:
        return self.suspicion_threshold + self.confirm_offset

    @classmethod
    def from_dict(cls, d: dict) -> "StateMachineConfig":
        keys = cls.__dataclass_fields__.keys()
        return cls(**{k: v for k, v in d.items() if k in keys})

    def to_dict(self) -> dict:
        return asdict(self)


def normalised_entropy(p: np.ndarray) -> float:
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-12, 1.0)
    p = p / p.sum()
    return float(-(p * np.log(p)).sum() / np.log(len(p))) if len(p) > 1 else 0.0


@dataclass
class StepOutput:
    clip_idx: int
    ts: float
    score: float
    ema: float
    entropy: float
    class_probs: list
    state: str
    cls: int                    # class index shown, -1 if none
    events: list = field(default_factory=list)


class StagedStateMachine:
    def __init__(self, cfg: StateMachineConfig, classes: list[str] = ANOMALY_CLASSES):
        self.cfg, self.classes = cfg, classes
        self.reset()

    def reset(self) -> None:
        self.t = -1
        self.state = STATE_NORMAL
        self.cls = -1
        self.ema = None
        self.class_ema = None
        self.cooldown_left = 0
        self.gate_class, self.gate_count = -1, 0
        self.high_count = 0
        self.since_check = 0
        self.support: list[bool] = []
        self.onset_ts = self.verdict_ts = self.peak_ts = None
        self.peak_score = -np.inf
        self.events: list[dict] = []
        self.verdicts: list[dict] = []   # every verdict, with retraction info

    # ------------------------------------------------------------------ helpers
    def _event(self, kind: str, ts: float, **kw) -> dict:
        e = {"type": kind, "ts": float(ts), "clip_idx": self.t, **kw}
        self.events.append(e)
        return e

    def _label(self) -> str:
        if self.state == "confirmed":
            return STATE_CONFIRMED_PREFIX + self.classes[self.cls]
        return self.state

    def _to_normal(self, ts: float, out: list) -> None:
        out.append(self._event("exit", ts, from_state=self._label()))
        self.state, self.cls = STATE_NORMAL, -1
        self.cooldown_left = self.cfg.cooldown_clips
        self.class_ema = None
        self.gate_class, self.gate_count, self.high_count = -1, 0, 0

    def _confirm(self, k: int, ts: float, out: list) -> None:
        self.state, self.cls = "confirmed", k
        self.since_check, self.support = 0, []
        if self.verdict_ts is None:
            self.verdict_ts = float(ts)
        v = {"class": self.classes[k], "class_idx": k, "ts": float(ts), "retracted_ts": None}
        self.verdicts.append(v)
        out.append(self._event("verdict", ts, cls=self.classes[k], first_verdict_ts=self.verdict_ts))

    # ------------------------------------------------------------------ main step
    def step(self, score: float, probs: np.ndarray, ts: float) -> StepOutput:
        c = self.cfg
        self.t += 1
        out: list[dict] = []
        score = float(score)
        self.ema = score if self.ema is None else c.ema_alpha * score + (1 - c.ema_alpha) * self.ema
        if score > self.peak_score:
            self.peak_score, self.peak_ts = score, float(ts)
        probs = np.asarray(probs, dtype=np.float64)
        exit_level = c.suspicion_threshold - c.exit_margin
        entropy = float("nan")

        if self.state == STATE_NORMAL:
            if self.cooldown_left > 0:
                self.cooldown_left -= 1
            elif self.ema >= c.suspicion_threshold:
                self.state = STATE_SUSPICION
                self.class_ema = probs.copy()
                if self.onset_ts is None:
                    self.onset_ts = float(ts)
                out.append(self._event("onset", ts, first_onset_ts=self.onset_ts))
        else:
            self.class_ema = c.class_ema_alpha * probs + (1 - c.class_ema_alpha) * self.class_ema
        if self.class_ema is not None:
            entropy = normalised_entropy(self.class_ema)

        if self.state != STATE_NORMAL and not out:
            k = int(np.argmax(self.class_ema))
            high = self.ema >= c.confirm_threshold
            gate = high and entropy <= c.max_entropy
            if gate:
                self.gate_count = self.gate_count + 1 if k == self.gate_class else 1
                self.gate_class = k
            else:
                self.gate_class, self.gate_count = -1, 0
            self.high_count = self.high_count + 1 if high else 0

            if self.ema < exit_level:
                self._to_normal(ts, out)
            elif self.state == STATE_SUSPICION:
                if self.gate_count >= c.min_persist_clips:
                    self._confirm(self.gate_class, ts, out)
                elif self.high_count >= c.min_persist_clips:
                    self.state = STATE_UNCERTAIN
                    out.append(self._event("uncertain", ts, entropy=entropy))
            elif self.state == STATE_UNCERTAIN:
                if self.gate_count >= c.min_persist_clips:
                    self._confirm(self.gate_class, ts, out)
                elif self.ema < c.confirm_threshold - c.exit_margin:
                    self.state = STATE_SUSPICION
                    out.append(self._event("deescalate", ts))
            elif self.state == "confirmed":
                if high:
                    self.support.append(k == self.cls and entropy <= c.max_entropy)
                self.since_check += 1
                if self.since_check >= max(1, c.recheck_interval):
                    frac = float(np.mean(self.support)) if self.support else 1.0
                    if frac < 0.5:
                        old = self.classes[self.cls]
                        self.verdicts[-1]["retracted_ts"] = float(ts)
                        out.append(self._event("retracted", ts, cls=old, support=frac,
                                               original_verdict_ts=self.verdicts[-1]["ts"]))
                        self.state, self.cls = STATE_UNCERTAIN, -1
                        self.gate_class, self.gate_count = -1, 0
                    self.since_check, self.support = 0, []

        return StepOutput(clip_idx=self.t, ts=float(ts), score=score, ema=float(self.ema), entropy=entropy,
                          class_probs=probs.tolist(), state=self._label(),
                          cls=self.cls if self.state == "confirmed" else -1, events=out)

    def summary(self) -> dict:
        standing = [v for v in self.verdicts if v["retracted_ts"] is None]
        return {
            "onset_ts": self.onset_ts,
            "verdict_ts": self.verdict_ts,
            "peak_ts": self.peak_ts,
            "peak_score": None if not np.isfinite(self.peak_score) else float(self.peak_score),
            "first_verdict_class": self.verdicts[0]["class"] if self.verdicts else None,
            "final_verdict_class": standing[-1]["class"] if standing else None,
            "verdicts": self.verdicts,
            "n_retractions": sum(v["retracted_ts"] is not None for v in self.verdicts),
            "n_episodes": sum(e["type"] == "onset" for e in self.events),
            "events": self.events,
        }


def run_state_machine(scores: np.ndarray, probs: np.ndarray, ts: np.ndarray, cfg: StateMachineConfig,
                      classes: list[str] = ANOMALY_CLASSES) -> tuple[list[StepOutput], dict]:
    sm = StagedStateMachine(cfg, classes)
    steps = [sm.step(s, p, t) for s, p, t in zip(scores, probs, ts)]
    return steps, sm.summary()
