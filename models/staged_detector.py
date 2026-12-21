"""Staged detector (System C) and the counterfactual contrast description.

The staged detector reuses the trained baseline checkpoint unchanged. It adds:

1. A paired prompt bank (configs/prompts.yaml): for each anomaly class, 3 anomaly prompts and 3
   visually similar normal prompts.
2. The hysteresis state machine (inference/state_machine.py).
3. A contrast description for each confirmed window: the mean clip embedding of the window is
   compared with the class's anomaly and normal prompts by cosine similarity. The output is the
   closest anomaly description, the closest normal alternative and the similarity gap.

The contrast card is a text match against CLIP embeddings. It does not explain why the temporal
model reached its decision, and the similarities are not probabilities.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from inference.predict import predict_features
from inference.systems import SystemOutput, run_system
from utils.constants import ANOMALY_CLASSES

TEXT_MATCH_NOTE = ("Text matches between the video and fixed descriptions (CLIP similarity). "
                   "They are not the reasons for the model's decision.")


@dataclass
class PromptBank:
    texts: list[str]
    classes: list[str]
    kinds: list[str]          # "anomaly" or "normal"
    emb: np.ndarray           # (N, D) L2-normalised text embeddings
    encoder_tag: str = ""

    @staticmethod
    def load_prompts(path: str | Path) -> list[tuple[str, str, str]]:
        with open(path) as f:
            d = yaml.safe_load(f)
        rows = []
        for cls in ANOMALY_CLASSES:
            entry = d["classes"][cls]
            if len(entry["anomaly"]) != 3 or len(entry["normal"]) != 3:
                raise ValueError(f"{cls}: need exactly 3 anomaly and 3 normal prompts")
            rows += [(t, cls, "anomaly") for t in entry["anomaly"]]
            rows += [(t, cls, "normal") for t in entry["normal"]]
        extra = set(d["classes"]) - set(ANOMALY_CLASSES)
        if extra:
            raise ValueError(f"Prompt file has classes outside {ANOMALY_CLASSES}: {sorted(extra)}")
        return rows

    @classmethod
    def build(cls, prompt_path: str | Path, encoder, cache_path: str | Path | None = None,
              encoder_tag: str = "") -> "PromptBank":
        rows = cls.load_prompts(prompt_path)
        texts = [r[0] for r in rows]
        if cache_path and Path(cache_path).exists():
            z = np.load(cache_path, allow_pickle=False)
            if list(z["texts"]) == texts and str(z["encoder_tag"]) == encoder_tag:
                return cls(texts, [r[1] for r in rows], [r[2] for r in rows], z["emb"], encoder_tag)
        emb = encoder.encode_text(texts)
        if cache_path:
            Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
            np.savez(cache_path, texts=np.array(texts), emb=emb, encoder_tag=np.array(encoder_tag))
        return cls(texts, [r[1] for r in rows], [r[2] for r in rows], emb, encoder_tag)

    @classmethod
    def from_cache(cls, prompt_path: str | Path, cache_path: str | Path) -> "PromptBank":
        rows = cls.load_prompts(prompt_path)
        z = np.load(cache_path, allow_pickle=False)
        if list(z["texts"]) != [r[0] for r in rows]:
            raise ValueError("Prompt cache does not match the prompt file; rebuild it with an encoder.")
        return cls([r[0] for r in rows], [r[1] for r in rows], [r[2] for r in rows], z["emb"], str(z["encoder_tag"]))


def contrast(window_features: np.ndarray, bank: PromptBank, verdict_class: str | None) -> dict:
    """Closest anomaly and closest normal prompt for a window of clip embeddings."""
    v = np.asarray(window_features, dtype=np.float64).mean(0)
    v = v / (np.linalg.norm(v) + 1e-12)
    sims = bank.emb.astype(np.float64) @ v
    classes = np.array(bank.classes)
    kinds = np.array(bank.kinds)
    scope = (classes == verdict_class) if verdict_class else np.ones(len(sims), dtype=bool)

    def best(mask):
        i = int(np.flatnonzero(mask)[np.argmax(sims[mask])])
        return {"text": bank.texts[i], "class": bank.classes[i], "similarity": float(sims[i])}

    a = best(scope & (kinds == "anomaly"))
    n = best(scope & (kinds == "normal"))
    any_a = best(kinds == "anomaly")
    return {"closest_anomaly": a, "closest_normal": n, "similarity_gap": a["similarity"] - n["similarity"],
            "closest_anomaly_any_class": any_a, "note": TEXT_MATCH_NOTE}


def confirmed_windows(out: SystemOutput) -> list[tuple[int, int, int]]:
    """(start, end inclusive, class) for each run of the same confirmed class."""
    wins, start = [], None
    for i, c in enumerate(list(out.cls) + [-1]):
        if start is not None and c != out.cls[start]:
            wins.append((start, i - 1, int(out.cls[start])))
            start = None
        if start is None and c >= 0:
            start = i
    return wins


class StagedDetector:
    """Runs the checkpoint once and post-processes the scores into Systems A, B and C."""

    def __init__(self, model, segment_clips: int, tuned: dict, bank: PromptBank | None = None,
                 device: str = "cpu"):
        self.model, self.segment_clips, self.tuned, self.bank, self.device = (model, segment_clips, tuned,
                                                                              bank, device)

    def predict(self, features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return predict_features(self.model, features, self.segment_clips, self.device)

    def run(self, features: np.ndarray, ts: np.ndarray, scores=None, probs=None,
            c_params: dict | None = None) -> dict:
        if scores is None:
            scores, probs = self.predict(features)
        outs = {name: run_system(name, scores, probs, ts, self.tuned[name]) for name in ("A", "B")}
        outs["C"] = run_system("C", scores, probs, ts, c_params or self.tuned["C"])
        cards = []
        if self.bank is not None:
            for s, e, k in confirmed_windows(outs["C"]):
                card = contrast(features[s:e + 1], self.bank, ANOMALY_CLASSES[k])
                cards.append({"start_ts": float(ts[s]), "end_ts": float(ts[e]), "class": ANOMALY_CLASSES[k],
                              "mean_score": float(np.mean(scores[s:e + 1])), **card})
        return {"scores": scores, "probs": probs, "systems": outs, "contrast": cards}
