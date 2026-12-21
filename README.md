# User-centric video crime detection: staged Suspicion → Verdict timeline

COMP6826001 Deep Learning final project. This is a weakly supervised video anomaly detector on a subset of UCF-Crime (anomaly classes **Shoplifting** and **Shooting**, plus Normal). It has two user-facing features:

1. **Two-stage timeline.** The detector raises `Early Suspicion` from the anomaly score and commits to `Confirmed: <Class>` only once temporal confidence is stable. Otherwise it shows `Uncertain Anomaly`. Verdicts can be retracted, and retractions are logged.
2. **Counterfactual contrast card.** CLIP similarity against paired anomaly prompts and normal look-alike prompts shows the closest matching description and the closest benign alternative. These are text matches, not explanations of the classifier.

Anomaly and class outputs are model scores, not calibrated probabilities, and never legal judgments.

## Quick start

Run everything in Google Colab by following **[TRAINING.md](TRAINING.md)**, which lists every cell in order.

## Design in one paragraph

Frozen OpenCLIP (`ViT-B-16`, OpenAI weights) embeds 4 frames from each non-overlapping 16-frame clip, and the embeddings are mean-pooled per clip. A small causal temporal model (causal 1D convolution plus causally masked, dilated self-attention) is trained with top-k MIL ranking, sparsity, smoothness and video-level class losses on 32 resampled segments. Dilation and a causal segment mean make the same weights run clip by clip at inference (see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)). One checkpoint feeds three systems: **A** raw scores, **B** moving average with hysteresis, and **C** the staged state machine with entropy gating. Thresholds are tuned on a validation split taken from the training set, and the test set is used once.

## Repository

```
configs/      default.yaml, prompts.yaml, experiments/{baseline,e1_lr1e-4,e2_no_smoothness,e3_vitl14}.yaml
data/         download_subset, extract_features, analyze_data, clips, encoder, splits, dataset
models/       baseline (causal MIL), staged_detector (prompt bank, contrast card)
training/     losses, train_baseline, run_experiments
inference/    predict (causal, chunked, streaming), state_machine (System C), systems (A, B, C, ablations)
evaluation/   metrics, tune_systems, evaluate, export_cases, timeline, robustness (+ cost)
demo/         app.py (Gradio, dark mode, split screen)
docs/         ARCHITECTURE.md (module interfaces, file formats, timing rules)
tests/        unit tests, synthetic data generator
```

Local checks: `pip install -r requirements.txt && python -m pytest -q tests`.

## Dataset and citation

The Kaggle mirror is [`minmints/ufc-crime-full-dataset`](https://www.kaggle.com/datasets/minmints/ufc-crime-full-dataset). It provides the official split files, the temporal annotations for test videos and `Testing_Normal_Videos`. The project uses up to 30 training videos per anomaly class (the official list has 29 Shoplifting and 27 Shooting), a seeded sample of 60 normal training videos, all official test videos of the two classes, and a seeded sample of 30 normal test videos. Results are not comparable with full-dataset papers.

> W. Sultani, C. Chen and M. Shah, "Real-world Anomaly Detection in Surveillance Videos," CVPR 2018.

## AI usage

See [AI_USAGE_LOG.md](AI_USAGE_LOG.md).
