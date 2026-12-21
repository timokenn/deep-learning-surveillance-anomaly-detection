"""Unit tests for clip rules, causality, the state machine, metrics and dataset parsing."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.metrics import roc_auc_score

from data.clips import clip_boundaries, clip_label_counts, clips_table, frame_labels, sample_offsets
from data.ucf_index import parse_annotations, parse_split_file, pick_text_file, resolve_kaggle_path, select_subset
from evaluation.metrics import first_time_in_segments, frame_auc, held_state_at
from inference.predict import StreamingPredictor, predict_features
from inference.state_machine import StateMachineConfig, run_state_machine
from inference.systems import causal_mean, run_system_b
from models.baseline import BaselineMIL
from models.staged_detector import PromptBank
from training.losses import resample_to_segments
from utils.config import REPO_ROOT, load_config


# ----------------------------------------------------------------------------- clips
def test_clip_boundaries_cover_all_frames():
    b = clip_boundaries(50, 16)
    assert b == [(0, 16), (16, 32), (32, 48), (48, 50)]
    assert clip_boundaries(48, 16)[-1] == (32, 48)
    assert clip_boundaries(50, 16, min_last_clip_frames=3) == [(0, 16), (16, 32), (32, 48)]


def test_sample_offsets():
    assert sample_offsets(16, 4) == [2, 6, 10, 14]
    assert sample_offsets(2, 4) == [0, 0, 1, 1]


def test_clip_label_counts():
    clips = clips_table(clip_boundaries(40, 16), 30.0)
    y = frame_labels(40, [(10, 20)])
    pos, neg = clip_label_counts(clips, y)
    assert pos.tolist() == [6, 5, 0] and (pos + neg).tolist() == [16, 16, 8]


# ----------------------------------------------------------------------------- causality
@pytest.mark.parametrize("seg", [1, 3])
def test_model_is_causal(seg):
    torch.manual_seed(0)
    m = BaselineMIL(input_dim=8, hidden_dim=16, attn_heads=2, attn_window=4, dropout=0.0).eval()
    x = torch.randn(1, 40, 8)
    y = m(x, segment_clips=seg)
    x2 = x.clone()
    x2[:, 25:] += 5 * torch.randn_like(x2[:, 25:])
    y2 = m(x2, segment_clips=seg)
    assert torch.allclose(y["scores"][:, :25], y2["scores"][:, :25], atol=1e-6)
    assert not torch.allclose(y["scores"][:, 25:], y2["scores"][:, 25:])


def test_chunked_and_streaming_match_full_pass():
    torch.manual_seed(0)
    m = BaselineMIL(input_dim=8, hidden_dim=16, attn_heads=2, attn_window=4, dropout=0.0).eval()
    f = np.random.default_rng(0).normal(size=(120, 8)).astype(np.float32)
    s_full, p_full = predict_features(m, f, 3, chunk=None)
    s_chunk, p_chunk = predict_features(m, f, 3, chunk=17)
    np.testing.assert_allclose(s_full, s_chunk, atol=1e-5)
    np.testing.assert_allclose(p_full, p_chunk, atol=1e-5)
    sp = StreamingPredictor(m, 3)
    s_stream = np.array([sp.step(v)[0] for v in f])
    np.testing.assert_allclose(s_full, s_stream, atol=1e-5)


def test_causal_mean_and_resample():
    x = np.arange(6, dtype=float)
    np.testing.assert_allclose(causal_mean(x, 3), [0, 0.5, 1, 2, 3, 4])
    seg = resample_to_segments(np.arange(64, dtype=np.float32).reshape(64, 1), 32)
    assert seg.shape == (32, 1) and seg[0, 0] == 0.5
    assert resample_to_segments(np.ones((5, 2), np.float32), 32).shape == (32, 2)


# ----------------------------------------------------------------------------- state machine
def _run(scores, probs, **kw):
    cfg = StateMachineConfig(**{"suspicion_threshold": 0.5, "confirm_offset": 0.1, "ema_alpha": 1.0,
                                "class_ema_alpha": 1.0, "min_persist_clips": 2, "exit_margin": 0.1,
                                "recheck_interval": 2, "cooldown_clips": 2, "max_entropy": 0.6, **kw})
    ts = np.arange(1, len(scores) + 1, dtype=float)
    return run_state_machine(np.array(scores), np.array(probs), ts, cfg)


def test_state_sequence_and_timestamps():
    sure = [0.95, 0.05]
    scores = [0.1, 0.55, 0.7, 0.7, 0.7, 0.3, 0.1]
    steps, summ = _run(scores, [sure] * len(scores))
    states = [s.state for s in steps]
    assert states == ["Normal", "Early Suspicion", "Early Suspicion", "Confirmed: Shoplifting",
                      "Confirmed: Shoplifting", "Normal", "Normal"]
    assert summ["onset_ts"] == 2.0 and summ["verdict_ts"] == 4.0 and summ["final_verdict_class"] == "Shoplifting"


def test_uncertain_when_classes_ambiguous():
    steps, summ = _run([0.7] * 5, [[0.5, 0.5]] * 5)
    assert steps[-1].state == "Uncertain Anomaly" and summ["verdict_ts"] is None


def test_retraction_keeps_original_verdict_ts():
    a, b = [0.95, 0.05], [0.05, 0.95]
    steps, summ = _run([0.7] * 10, [a, a, a, b, b, b, b, b, b, b])
    types = [e["type"] for e in summ["events"]]
    assert "retracted" in types
    # onset at t=1, two gated clips (t=2, 3) -> confirmed at t=3; kept after the retraction
    assert summ["verdict_ts"] == 3.0
    assert summ["first_verdict_class"] == "Shoplifting"
    assert summ["final_verdict_class"] == "Shooting"  # revised after retraction
    retr = next(e for e in summ["events"] if e["type"] == "retracted")
    assert retr["original_verdict_ts"] == 3.0


def test_cooldown_blocks_immediate_reentry():
    steps, _ = _run([0.6, 0.3, 0.6, 0.6, 0.6], [[0.9, 0.1]] * 5)
    assert [s.state for s in steps][:4] == ["Early Suspicion", "Normal", "Normal", "Normal"]
    assert steps[4].state == "Early Suspicion"


def test_system_b_hysteresis():
    out = run_system_b([0.1, 0.6, 0.6, 0.45, 0.35, 0.1], [[0.9, 0.1]] * 6, np.arange(6.0), 0.5, 1, 0.1, 2)
    assert out.active.tolist() == [False, False, True, True, False, False]


# ----------------------------------------------------------------------------- metrics
def test_weighted_clip_auc_equals_frame_auc():
    rng = np.random.default_rng(0)
    clips = clips_table(clip_boundaries(200, 16), 30.0)
    y = frame_labels(200, [(40, 90)])
    s = rng.random(len(clips))
    pos, neg = clip_label_counts(clips, y)
    got = frame_auc([{"y": 1, "clip_scores": s, "clip_pos": pos, "clip_neg": neg}])["frame_roc_auc"]
    frame_scores = np.repeat(s, clips.n_frames.to_numpy())
    assert got == pytest.approx(roc_auc_score(y, frame_scores))


def test_held_state_and_delay():
    ts = np.array([0.5, 1.0, 1.5, 2.0])
    flags = np.array([False, False, True, True])
    assert held_state_at(ts, flags, 1.2) is False and held_state_at(ts, flags, 1.6) is True
    assert held_state_at(ts, flags, 0.1) is False
    assert first_time_in_segments(ts, flags, [(1.1, 3.0)]) == 1.5
    assert first_time_in_segments(ts, flags, [(1.7, 3.0)]) == 1.7     # already on at onset
    assert first_time_in_segments(ts, np.zeros(4, bool), [(0, 3)]) is None


# ----------------------------------------------------------------------------- dataset parsing
LISTING = {
    "Anomaly_Train.txt": 100,
    "UCF_Crimes-Train-Test-Split/Anomaly_Detection_splits/Anomaly_Train.txt": 0,
    "Anomaly-Videos-Part-3/Anomaly-Videos-Part-3/Shooting/Shooting002_x264.mp4": 10,
    "Anomaly-Videos-Part-4/Anomaly-Videos-Part-4/Shoplifting/Shoplifting001_x264.mp4": 10,
    "Training-Normal-Videos-Part-1/Training-Normal-Videos-Part-1/Normal_Videos001_x264.mp4": 10,
    "Testing_Normal_Videos/Testing_Normal_Videos_Anomaly/Normal_Videos_015_x264.mp4": 10,
    "Normal_Videos_for_Event_Recognition/Normal_Videos_for_Event_Recognition/Normal_Videos_015_x264.mp4": 10,
}


def test_split_parsing_and_resolution():
    train = parse_split_file("Shoplifting/Shoplifting001_x264.mp4\nTraining_Normal_Videos_Anomaly/Normal_Videos001_x264.mp4\n"
                             "Abuse/Abuse001_x264.mp4\n", "train")
    test = parse_split_file("Shooting/Shooting002_x264.mp4\nTesting_Normal_Videos_Anomaly/Normal_Videos_015_x264.mp4\n", "test")
    assert [e.crime_class for e in train] == ["Shoplifting", "Normal", "Abuse"]
    sel = select_subset(train, test, {"max_train_per_anomaly_class": 30, "num_train_normal": 60,
                                      "num_test_normal": 30}, 42)
    assert {e.crime_class for e in sel} == {"Shoplifting", "Shooting", "Normal"}     # Abuse excluded
    tn = next(e for e in sel if e.split == "test" and e.crime_class == "Normal")
    assert resolve_kaggle_path(tn, LISTING).startswith("Testing_Normal_Videos/")
    assert pick_text_file("Anomaly_Train.txt", LISTING) == "Anomaly_Train.txt"       # skips the 0-byte copy


def test_annotation_parsing():
    df = parse_annotations("Shoplifting007_x264.mp4  Shoplifting  550  760  4630  4920\n"
                           "Normal_Videos_003_x264.mp4  Normal  -1  -1  -1  -1\n")
    assert len(df) == 2 and df.start_frame.tolist() == [550, 4630]
    assert "Normal_Videos_003_x264" in df.attrs["videos"]


# ----------------------------------------------------------------------------- config and prompts
def test_config_interpolation_and_overrides():
    cfg = load_config(overrides=["paths.root=/tmp/x", "train.lr=1e-4"])
    assert cfg["paths"]["raw"] == "/tmp/x/raw" and cfg["train"]["lr"] == 1e-4
    assert cfg["paths"]["features"].endswith("ViT-B-16_openai_f4")
    e3 = load_config(experiment=REPO_ROOT / "configs/experiments/e3_vitl14.yaml")
    assert e3["paths"]["features"].endswith("ViT-L-14_openai_f4")


def test_prompt_bank_is_paired():
    rows = PromptBank.load_prompts(REPO_ROOT / "configs/prompts.yaml")
    df = pd.DataFrame(rows, columns=["text", "class", "kind"])
    assert df.groupby(["class", "kind"]).size().tolist() == [3, 3, 3, 3]
    low = " ".join(df.text).lower()
    assert "accident" not in low and "explosion" not in low
