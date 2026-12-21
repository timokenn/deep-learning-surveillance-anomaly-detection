# Training guide: every Colab cell, in order

This guide runs the whole project on Google Colab with a T4 GPU, from download to demo. Each block below is one Colab cell. Run them top to bottom.

**Before you start.**

1. **Runtime:** Runtime → Change runtime type → **T4 GPU**.
2. **Colab Secrets** (key icon in the left sidebar). Add these and enable notebook access for each:
   * `KAGGLE_USERNAME` and `KAGGLE_KEY`, from kaggle.com → Settings → API → Create New Token (the values are in the downloaded `kaggle.json`).
   * `GITHUB_TOKEN`, only if the repository is private: a GitHub fine-grained token with read access to this repo.
3. **Drive space:** the subset is about 8.4 GB of video plus well under 1 GB of features. Cell 6 checks free space before downloading.

**After a disconnect,** rerun cells 1 to 4 (mount, clone, install, paths), then continue from the cell that was interrupted. Download, extraction and robustness skip finished files, so nothing is lost.

All outputs go to `/content/drive/MyDrive/ucf_crime_subset/`. Nothing in this guide reports a result. Fill your report only from the files these cells produce.

---

## Part A. Setup

### Cell 1: Mount Google Drive

```python
from google.colab import drive
drive.mount('/content/drive')
```

### Cell 2: Clone or update the repository

```python
import os, subprocess
REPO = "timokenn/deep-learning-surveillance-anomaly-detection"
DIR = "/content/deep-learning-surveillance-anomaly-detection"

if not os.path.exists(DIR):
    url = f"https://github.com/{REPO}.git"
    try:
        from google.colab import userdata
        tok = userdata.get("GITHUB_TOKEN")          # only needed for a private repo
        url = f"https://x-access-token:{tok}@github.com/{REPO}.git"
    except Exception:
        pass
    subprocess.run(["git", "clone", "-q", url, DIR], check=True)
    # remove the token from the saved remote URL
    subprocess.run(["git", "-C", DIR, "remote", "set-url", "origin", f"https://github.com/{REPO}.git"], check=True)
else:
    print(subprocess.run(["git", "-C", DIR, "pull", "-q"], capture_output=True, text=True).stderr or "updated")

%cd /content/deep-learning-surveillance-anomaly-detection
!git log --oneline -1
```

If you are on a branch other than `main` (for example before the pull request is merged), add `!git checkout <branch>` at the end of this cell.

### Cell 3: Install pinned dependencies and check the GPU

```python
!pip install -q torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu126
!pip install -q -r requirements.txt
import torch, open_clip, sklearn, cv2, gradio
print("torch", torch.__version__, "| CUDA", torch.version.cuda, "| GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NONE")
print("open_clip", open_clip.__version__, "| sklearn", sklearn.__version__, "| cv2", cv2.__version__, "| gradio", gradio.__version__)
assert torch.cuda.is_available(), "No GPU: set Runtime -> Change runtime type -> T4 GPU"
```

If pip says a restart is needed (Colab sometimes asks after replacing torch), use Runtime → Restart session, then rerun cells 1 to 4.

### Cell 4: Paths used by later cells

```python
ROOT = "/content/drive/MyDrive/ucf_crime_subset"   # same as paths.root in configs/default.yaml
RUNS = f"{ROOT}/runs"
SEL = f"{RUNS}/selected"            # created in cell 12; the checkpoint shared by Systems A, B and C
SEL_CFG = f"{SEL}/config.yaml"
os.environ["MPLCONFIGDIR"] = "/content/mpl"
os.makedirs(ROOT, exist_ok=True)
print(ROOT)
```

To use another Drive folder, change `ROOT` and append `--set paths.root={ROOT}` to cells 5 to 11. Later cells read the saved `SEL_CFG`, which already contains the path.

### Cell 5: Unit tests (sanity check, about 10 seconds)

```python
!python -m pytest -q tests
```

---

## Part B. Data

### Cell 6: Dry run, which selects the subset and reports sizes without downloading videos

```python
!python -m data.download_subset --dry-run
```

Expected selection, read from the official split files of this Kaggle mirror: train has 29 Shoplifting, 27 Shooting and 60 Normal (a seeded sample of 800). Test has 21 Shoplifting, 23 Shooting and 30 Normal (a seeded sample of 150). The official training list has fewer than 30 videos per anomaly class, so "up to 30" takes all of them. Report the counts the script prints.

### Cell 7: Download the subset, then verify it

```python
!python -m data.download_subset
```

This cell downloads only the selected files with `kaggle datasets download -f`, falling back to the same Kaggle REST endpoint if needed, and skips files that already exist. At the end it verifies that the split files, temporal annotations and `Testing_Normal_Videos` exist and that sample videos decode. The cell ends with `Verification: OK` or a list of problems. If problems are listed, stop and fix them. The code never substitutes missing data.

### Cell 8: Show the verification report

```python
import json
rep = json.load(open(f"{ROOT}/verification_report.json"))
print("OK:", rep["ok"]); print(*rep["problems"], sep="\n")
print(json.dumps(rep["checks"], indent=1)); print(rep["selected_counts"])
```

### Cell 9: Extract ViT-B-16 features (the longest data step; resumable)

```python
!python -m data.extract_features
```

This writes one `.npy` per video plus clip timestamps to `ROOT/features/ViT-B-16_openai_f4/`, and builds `splits.csv` (stratified train/val from the official training list) and `metadata.csv`. If Colab disconnects, rerun cells 1 to 4 and then this cell. Finished videos are skipped.

### Cell 10 (optional, for E3): Extract ViT-L-14 features

Run this cell only if you have Colab time for E3. It takes several times longer than cell 9.

```python
!python -m data.extract_features --experiment configs/experiments/e3_vitl14.yaml
```

### Cell 11: Data analysis

```python
!python -m data.analyze_data
from IPython.display import Markdown, Image, display
display(Markdown(open(f"{ROOT}/analysis/summary.md").read().split("## Plots")[0]))
for f in ["class_distribution.png", "durations.png", "resolution_fps.png", "quality.png"]:
    display(Image(f"{ROOT}/analysis/{f}"))
```

This reports source and license (as Kaggle states it), counts, class distribution per split, durations, resolution and fps, missing or corrupt files, and duplicates. Duplicates are checked three ways: the same filename in several Kaggle folders, identical files, and near-identical CLIP embeddings.

---

## Part C. Training and controlled experiments

### Cell 12: Baseline, E1 (lr 1e-4) and E2 (no smoothness loss), then select on validation

```python
!python -m training.run_experiments
```

Each run trains for 60 epochs and logs train/val loss and video-level ROC-AUC and PR-AUC every epoch. It then plots `runs/<name>/curves.png` and predicts val and test. The run with the best validation ROC-AUC (ties broken by PR-AUC) is copied to `runs/selected/`. Test metrics appear in the table but are never used for the choice.

To train only the baseline first: `!python -m training.train_baseline --experiment configs/experiments/baseline.yaml --run-name baseline`.

### Cell 13 (optional): Add E3 after cell 10 finished

```python
!python -m training.run_experiments --with-e3 --skip-trained
```

`--skip-trained` reuses the baseline, E1 and E2 runs and trains only E3. Selection is then redone over all four runs.

### Cell 14: Look at the comparison table and curves

```python
display(Markdown(open(f"{RUNS}/experiments.md").read().split("![")[0]))
display(Image(f"{RUNS}/experiments_val_curves.png"))
for n in ["baseline", "E1", "E2", "E3"]:
    p = f"{RUNS}/{n}/curves.png"
    if os.path.exists(p): print(n); display(Image(p))
print(open(f"{SEL}/selected.json").read())
```

The curve flags printed in the table follow fixed rules. Confirm each one by looking at the curves before you write about overfitting or instability.

---

## Part D. Systems A, B, C and evaluation

From here on every command uses the selected run's saved config (`SEL_CFG`), so E3 features are picked up automatically if E3 won.

### Cell 15: Tune thresholds on validation only

```python
!python -m evaluation.tune_systems --config {SEL_CFG} --run-dir {SEL}
```

This sets the alarm threshold for A, B, C and the three C ablations (plus the confirm offset for C) on validation, and writes the demo sensitivity presets together with their validation false alarm rates.

### Cell 16: Final test evaluation (run once, for reporting)

```python
!python -m evaluation.evaluate --config {SEL_CFG} --run-dir {SEL}
display(Markdown(open(f"{SEL}/eval_test/results.md").read()))
```

The output covers frame-level ROC-AUC and PR-AUC; video-level precision, recall, F1, accuracy and confusion matrices; per-class P/R/F1 and macro-F1 with abstentions shown separately; top-1 accuracy with coverage; false alarm episodes per hour (with hours evaluated); label changes per 60 s; premature misclassification; delays to first alert and to verdict, with miss rate and early triggers; bootstrap 95% CIs by video; and the ablation table.

### Cell 17: Case exporter and error analysis

```python
!python -m evaluation.export_cases --config {SEL_CFG} --run-dir {SEL}
import glob
print(open(f"{SEL}/cases/cases.json").read()[:3000])
for p in sorted(glob.glob(f"{SEL}/cases/*.png")): print(os.path.basename(p)); display(Image(p))
display(Markdown(open(f"{SEL}/cases/outcome_frequencies.md").read()))
display(Markdown(open(f"{SEL}/cases/error_patterns.md").read()))
```

The `observed_condition` column of `cases/error_table.csv` says `TBD`. Fill it in after watching the footage. Suggested causes are hypotheses until then.

### Cell 18: Robustness (re-extracts test features 9 times; long)

```python
!python -m evaluation.robustness --config {SEL_CFG} --run-dir {SEL}
display(Markdown(open(f"{SEL}/robust/summary.md").read()))
```

To shorten it, keep fewer severities, for example `--set "robustness.corruptions={jpeg: [20], darken: [0.4], downscale: [0.25]}"`. Thresholds are not retuned.

### Cell 19: Computational cost

```python
!python -m evaluation.robustness --config {SEL_CFG} --run-dir {SEL} --cost --cost-videos 5
display(Markdown(open(f"{SEL}/cost.md").read()))
```

This measures decoding, encoder and temporal-model time per clip, peak GPU memory, model sizes, the real-time factor and the hardware used. The multi-camera figure is an estimate and is labelled as one.

---

## Part E. Demo

### Cell 20: Launch the Gradio app (public link)

```python
!python -m demo.app --config {SEL_CFG} --share
```

Open the `https://….gradio.live` link it prints. Upload an `.mp4` (the required path), or pick a precomputed test video. The first upload also loads the CLIP encoder and encodes the prompt bank, so it takes longer. Stop the cell to shut the app down.

---

## Part F. Collect what the report needs

### Cell 21: List the result files

```python
for p in [f"{ROOT}/analysis/summary.md", f"{RUNS}/experiments.md", f"{SEL}/selected.json",
          f"{SEL}/systems_tuned.json", f"{SEL}/eval_test/results.md", f"{SEL}/cases/cases.json",
          f"{SEL}/cases/error_table.csv", f"{SEL}/robust/summary.md", f"{SEL}/cost.md"]:
    print(("OK   " if os.path.exists(p) else "MISSING ") + p)
```

Every run directory also holds `config.yaml` and `environment.json`, so each result has its config saved next to it. Add your verification notes to `AI_USAGE_LOG.md`.

---

## Command reference

| Step | Command |
|---|---|
| Download + verify | `python -m data.download_subset [--dry-run] [--verify-only]` |
| Features | `python -m data.extract_features [--experiment configs/experiments/e3_vitl14.yaml] [--limit N]` |
| Data analysis | `python -m data.analyze_data [--skip-hash]` |
| One training run | `python -m training.train_baseline --experiment <yaml> --run-name <name>` |
| Experiments | `python -m training.run_experiments [--with-e3] [--only E1] [--skip-trained]` |
| Predictions | `python -m inference.predict --checkpoint <run>/best.pt --splits val test` |
| Tune on val | `python -m evaluation.tune_systems --config <cfg> --run-dir <run>` |
| Test evaluation | `python -m evaluation.evaluate --config <cfg> --run-dir <run> [--bootstrap N]` |
| Cases | `python -m evaluation.export_cases --config <cfg> --run-dir <run>` |
| Robustness / cost | `python -m evaluation.robustness --config <cfg> --run-dir <run> [--cost]` |
| Demo | `python -m demo.app --config <cfg> --share` |

Any setting can be overridden with `--set key=value`, for example `--set train.epochs=30 seed=7`.
