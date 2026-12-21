# Architecture and data formats

## Repository layout

| Folder | Contents |
|---|---|
| `configs/` | `default.yaml` (every setting, including paths), `prompts.yaml` (paired prompt bank), `experiments/` (one-variable overrides: baseline, E1, E2, E3) |
| `utils/` | Shared class list (`constants.py`), config loader with `${...}` interpolation and `--set` overrides, atomic writes, seeding |
| `data/` | Kaggle subset download and verification, clip rules, OpenCLIP encoder wrapper, feature extraction, train/val split, data analysis, dataset loader |
| `models/` | `baseline.py` (causal MIL temporal model), `staged_detector.py` (prompt bank, contrast card, wrapper that runs Systems A, B and C) |
| `training/` | MIL losses, `train_baseline.py`, `run_experiments.py` |
| `inference/` | `predict.py` (full-sequence, chunked and streaming causal inference), `state_machine.py` (System C), `systems.py` (A, B, C and ablations) |
| `evaluation/` | Metric definitions, threshold tuning on validation, test evaluation, case exporter, timelines, robustness and cost |
| `demo/` | Gradio split-screen app |
| `tests/` | Unit tests and a synthetic data generator (synthetic data is never used for reported results) |

## Pipeline and data passed between modules

```
download_subset ──> raw/ (Kaggle layout), manifest.csv, annotations.csv, verification_report.json
extract_features ─> splits.csv, features/<tag>/{<id>.npy, <id>_clips.csv, <id>_info.json, metadata.csv}
analyze_data ─────> analysis/{summary.md, counts.csv, duplicates.csv, *.png}
run_experiments ──> runs/<name>/{best.pt, history.json, curves.png, summary.json, predictions_*.pkl}
                    runs/experiments.md, runs/selected/ (copy of the best run on validation)
tune_systems ─────> runs/selected/systems_tuned.json (thresholds and demo presets from validation)
evaluate ─────────> runs/selected/eval_test/{results.md, results.json, per_video.json}
export_cases ─────> runs/selected/cases/
robustness ───────> runs/selected/robust/, runs/selected/cost.{json,md}
demo.app ─────────> reads best.pt, systems_tuned.json, config.yaml
```

### File formats

**manifest.csv** (one row per selected video): `video_id, official_split (train|test), crime_class (Normal|Shoplifting|Shooting), binary_label, entry (line in the split file), kaggle_path, local_path, size_bytes, has_temporal_annotation`.

**annotations.csv** (one row per annotated segment, selected test videos only): `video_id, crime_class, segment (0|1), start_frame, end_frame`. Frames are inclusive, as in the original file.

**splits.csv**: `video_id, split (train|val|test), seed, val_fraction`. It is made once and reused. The validation split is stratified by class and taken from the official training list only.

**features/\<tag\>/\<video_id\>.npy**: float32 `(T, D)`. Row t is the mean of the L2-normalised OpenCLIP image embeddings of `frames_per_clip` frames sampled uniformly in clip t. The `.npy` is written last and atomically, so its presence marks the video as done.

**\<video_id\>_clips.csv**: `clip_idx, start_frame, end_frame (exclusive), n_frames, start_ts, end_ts` in seconds.

**metadata.csv**: `video_id, split, binary_label, crime_class, fps, num_frames, duration_s, num_clips, width, height, fps_fallback, brightness_mean, sharpness_mean, official_split, has_temporal_annotation, feature_file, clips_file, local_path`.

**Checkpoint (`best.pt`)**: `state_dict, hparams, classes (must equal ANOMALY_CLASSES), segment_clips, epoch, extraction_tag, val_metrics`.

**predictions_\<split\>.pkl**: `{video_id: {"scores": (T,), "probs": (T, C)}}`. These are causal per-clip outputs of one checkpoint and are shared by Systems A, B and C.

**systems_tuned.json**: `systems.{A,B,C,C-no-*}` parameters, `val_choice` and full `sweeps` (validation only), `presets_C.{high,medium,low}` with validation recall and false alarms per hour.

## Clip and timing rules

Clips are non-overlapping 16-frame windows from frame 0. The final clip keeps the remaining 1 to 15 frames, so every frame belongs to a clip. Its frames are sampled from those available, repeating frames if there are fewer than 4. A clip's output becomes available at `end_ts` and is held until the next clip ends. Timelines and delays use this held state with no interpolation. Frame-level AUC gives each clip's score to its own frames, computed exactly as a clip-level AUC weighted by positive and negative frame counts. A unit test checks this against the per-frame computation.

## Training versus inference time scale

Training resamples each video to 32 segments, while inference runs on native clips. The model therefore takes a `segment_clips` argument `s`:

* training uses `s = 1` over segments;
* inference first replaces clip t by the causal mean of clips `t-s+1..t`, then runs the causal convolution and attention with dilation `s`;
* `s` is the median of `num_clips / 32` over training videos. It is stored in the checkpoint.

At inference the output at clip t therefore equals the model applied to a sequence of segment-sized windows ending at clip t, which matches what it saw in training. Attention has a fixed look-back window and a learned bias per offset, with no absolute positions, so any video length works. Unit tests check causality, and that chunked and streaming inference give the same output as a single pass.

## Systems

* **A (raw baseline)**: alarm when the raw score is at or above a threshold. The class shown is the argmax of the class probabilities.
* **B (smoothed + hysteresis)**: causal moving average (5 clips) of scores and probabilities. An alarm starts after 2 clips at or above the threshold and ends below `threshold - 0.1`.
* **C (staged)**: EMA score, class EMA, normalised entropy gate and the state machine documented in `inference/state_machine.py`, with states `Normal`, `Early Suspicion`, `Uncertain Anomaly` and `Confirmed: <Class>`, plus onset, verdict and retraction events.
* **Ablations of C**: no smoothing (EMA weights 1), no hysteresis (no exit margin, persistence 1, no cooldown), no entropy gate (max entropy 1).

Thresholds for every system are tuned on validation (video-level F1, then class accuracy, then the higher threshold). For C variants, the confirm offset is also searched.

## Departures from Sultani et al. (2018) worth stating in the report

* The sparsity and smoothness terms use means over segments with weights 0.01 and 0.1, rather than sums with weight 8e-5. Means keep the terms on a scale comparable to the ranking loss, so E2 (smoothness off) tests something measurable.
* The ranking loss uses the mean of the top-k (k=4) segments instead of the single maximum, and compares every anomalous video with every normal video in the batch.
* The added class head is trained with cross-entropy on the top-k segments of anomalous videos.
