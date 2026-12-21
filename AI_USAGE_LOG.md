# AI Usage Log

One entry per AI-assisted task. Verification fields stay `TBD` until the student fills them in.

| # | Date | Tool | Purpose | Project component | How the output was verified | Errors found | Final decision |
|---|---|---|---|---|---|---|---|
| 1 | TBD | Kiro (Claude model, agentic coding assistant) | Generate the repository from the prompt playbook (Prompts 1.1 to 4.1): download and verification, feature extraction, data analysis, baseline MIL model and training, staged state machine and contrast card, experiment runner, evaluation, case export, robustness and cost, Gradio demo, Colab training guide | All code folders, `configs/`, `docs/`, `TRAINING.md` | Assistant side: 18 unit tests (causality, clip rules, state transitions, frame-AUC equivalence, split parsing); end-to-end runs on synthetic features; a dry run of the Kaggle subset selection; downloading and decoding 18 real sample videos; a headless-browser check of the demo with a stub encoder. Student verification: TBD | Found and fixed during development: Kaggle serves larger files as zip archives under the `.mp4` name (the unpack step now detects zips by content); YAML read `1e-4` overrides as strings; the demo colored baseline anomalies green; retractions fired while an event faded (now only high-score clips vote). Student review: TBD | TBD |
