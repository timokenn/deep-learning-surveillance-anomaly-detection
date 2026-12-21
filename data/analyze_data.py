"""Dataset analysis: source and license, counts, class distribution, durations, resolution, fps,
corrupt or missing files and duplicates. Writes tables, plots and a summary that uses only measured
values (plus the dataset citation).

Outputs in ``paths.analysis``: summary.md, counts.csv, per_video.csv, duplicates.csv and plots.

Usage:
    python -m data.analyze_data
"""
from __future__ import annotations

import argparse
import hashlib
import posixpath
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from utils.config import add_config_args, config_from_args
from utils.constants import DATASET_CITATION
from utils.io import atomic_write_csv, atomic_write_text, read_json


def kaggle_license(ref: str) -> dict:
    try:
        d = requests.get(f"https://www.kaggle.com/api/v1/datasets/view/{ref}", timeout=30).json()
        return {"license": d.get("licenseName"), "title": d.get("title"), "last_updated": d.get("lastUpdated"),
                "total_bytes": d.get("totalBytes")}
    except Exception as e:  # offline: report, do not guess
        return {"license": f"could not be retrieved ({type(e).__name__})"}


def partial_hash(path: Path, chunk: int = 1 << 20) -> str:
    """md5 of size + first and last MiB. Cheap on Drive; equal hashes are checked as exact duplicates."""
    h = hashlib.md5()
    size = path.stat().st_size
    h.update(str(size).encode())
    with open(path, "rb") as f:
        h.update(f.read(chunk))
        if size > chunk:
            f.seek(max(0, size - chunk))
            h.update(f.read(chunk))
    return h.hexdigest()


def near_duplicates(meta: pd.DataFrame, feat_dir: Path, thr: float) -> pd.DataFrame:
    ids, vecs = [], []
    for v in meta.video_id:
        p = feat_dir / f"{v}.npy"
        if p.exists():
            x = np.load(p).mean(0)
            ids.append(v)
            vecs.append(x / (np.linalg.norm(x) + 1e-12))
    if len(vecs) < 2:
        return pd.DataFrame(columns=["video_a", "video_b", "cosine"])
    V = np.stack(vecs)
    S = V @ V.T
    i, j = np.where(np.triu(S, 1) >= thr)
    return pd.DataFrame({"video_a": [ids[a] for a in i], "video_b": [ids[b] for b in j], "cosine": S[i, j]})


def plots(meta: pd.DataFrame, out: Path) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    files = []
    ct = meta.groupby(["split", "crime_class"]).size().unstack(fill_value=0)
    ax = ct.plot(kind="bar", figsize=(7, 4))
    ax.set_ylabel("videos")
    ax.set_title("Videos per class and split")
    plt.tight_layout()
    plt.savefig(out / "class_distribution.png", dpi=120)
    plt.close()
    files.append("class_distribution.png")
    fig, ax = plt.subplots(figsize=(7, 4))
    for c, g in meta.groupby("crime_class"):
        ax.hist(g.duration_s / 60, bins=30, alpha=0.5, label=c)
    ax.set_xlabel("duration (min)")
    ax.set_ylabel("videos")
    ax.legend()
    ax.set_title("Duration by class")
    plt.tight_layout()
    plt.savefig(out / "durations.png", dpi=120)
    plt.close()
    files.append("durations.png")
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    (meta.width.astype(int).astype(str) + "x" + meta.height.astype(int).astype(str)).value_counts().plot(kind="bar", ax=ax[0])
    ax[0].set_title("Resolution")
    meta.fps.round(2).value_counts().plot(kind="bar", ax=ax[1])
    ax[1].set_title("FPS")
    plt.tight_layout()
    plt.savefig(out / "resolution_fps.png", dpi=120)
    plt.close()
    files.append("resolution_fps.png")
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for c, g in meta.groupby("crime_class"):
        ax[0].hist(g.brightness_mean, bins=20, alpha=0.5, label=c)
        ax[1].hist(np.log10(g.sharpness_mean.clip(lower=1e-3)), bins=20, alpha=0.5, label=c)
    ax[0].set_title("Mean brightness (sampled frames)")
    ax[1].set_title("log10 Laplacian variance (sharpness)")
    ax[0].legend()
    plt.tight_layout()
    plt.savefig(out / "quality.png", dpi=120)
    plt.close()
    files.append("quality.png")
    return files


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(ap)
    ap.add_argument("--near-dup-threshold", type=float, default=0.99)
    ap.add_argument("--skip-hash", action="store_true")
    args = ap.parse_args(argv)
    cfg = config_from_args(args)
    paths = cfg["paths"]
    out = Path(paths["analysis"])
    out.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(paths["manifest"])
    meta = pd.read_csv(paths["metadata"])
    feat_dir = Path(paths["features"])
    lic = kaggle_license(cfg["dataset"]["kaggle_ref"])

    counts = meta.groupby(["split", "crime_class"]).agg(videos=("video_id", "count"), clips=("num_clips", "sum"),
                                                        hours=("duration_s", lambda s: s.sum() / 3600),
                                                        median_duration_s=("duration_s", "median"),
                                                        min_duration_s=("duration_s", "min"),
                                                        max_duration_s=("duration_s", "max")).reset_index()
    atomic_write_csv(out / "counts.csv", counts)
    atomic_write_csv(out / "per_video.csv", meta)

    missing = sorted(set(manifest.video_id) - set(meta.video_id))
    failed_p = feat_dir / "failed.json"
    failed = read_json(failed_p) if failed_p.exists() else {}
    ver_p = Path(paths["root"]) / "verification_report.json"
    ver = read_json(ver_p) if ver_p.exists() else None
    fps_fb = int(meta.fps_fallback.sum())

    # Duplicates: (1) same filename in several Kaggle folders, (2) identical files among the subset,
    # (3) near-identical mean CLIP embeddings.
    dup_rows = []
    lst_p = Path(paths["raw"]) / "kaggle_file_list.csv"
    if lst_p.exists():
        lst = pd.read_csv(lst_p)
        lst["base"] = lst.path.map(posixpath.basename)
        sel = set(manifest.kaggle_path.dropna().map(posixpath.basename))
        for b, g in lst[lst.base.isin(sel)].groupby("base"):
            if len(g) > 1:
                dup_rows.append({"type": "same filename in several Kaggle folders", "items": " | ".join(g.path),
                                 "same_size": g.size_bytes.nunique() == 1})
    if not args.skip_hash:
        hashes = {}
        for r in manifest.itertuples():
            if isinstance(r.local_path, str) and Path(r.local_path).exists():
                hashes.setdefault(partial_hash(Path(r.local_path)), []).append(r.video_id)
        for h, vids in hashes.items():
            if len(vids) > 1:
                dup_rows.append({"type": "identical size and first/last MiB", "items": " | ".join(vids), "same_size": True})
    nd = near_duplicates(meta, feat_dir, args.near_dup_threshold)
    for r in nd.itertuples():
        dup_rows.append({"type": f"mean CLIP embedding cosine >= {args.near_dup_threshold}",
                         "items": f"{r.video_a} | {r.video_b} ({r.cosine:.4f})", "same_size": None})
    dups = pd.DataFrame(dup_rows, columns=["type", "items", "same_size"])
    atomic_write_csv(out / "duplicates.csv", dups)
    figs = plots(meta, out)

    tr = meta[meta.split.isin(["train", "val"])]
    n_norm = int((tr.binary_label == 0).sum())
    n_anom = int((tr.binary_label == 1).sum())
    L = ["# Data analysis", "",
         "## Source", "",
         f"Kaggle dataset `{cfg['dataset']['kaggle_ref']}` ({lic.get('title')}), a mirror of UCF-Crime. "
         f"License reported by Kaggle: **{lic.get('license')}**. Last updated: {lic.get('last_updated')}.", "",
         f"Original dataset: {DATASET_CITATION}", "",
         "This project uses a subset (Shoplifting, Shooting, Normal), so results are not comparable with "
         "full-dataset papers.", "",
         "## Counts", "", counts.to_markdown(index=False, floatfmt=".2f"), "",
         f"Training + validation: {n_anom} anomalous and {n_norm} normal videos "
         f"(ratio {n_norm / max(1, n_anom):.2f} normal per anomalous).", "",
         "## Resolution and frame rate", "",
         (meta.width.astype(int).astype(str) + "x" + meta.height.astype(int).astype(str)).value_counts().to_frame("videos").to_markdown(), "",
         meta.fps.round(3).value_counts().to_frame("videos").to_markdown(), "",
         f"Videos whose container reported no fps (30 fps assumed and flagged): {fps_fb}.", "",
         "## Quality statistics (sampled frames)", "",
         meta.groupby("crime_class")[["brightness_mean", "sharpness_mean"]].describe().round(1).to_markdown(), "",
         "## Missing, corrupt and duplicate files", "",
         f"Selected in manifest: {len(manifest)}. With features: {len(meta)}. Missing features: {len(missing)} "
         f"{missing[:10]}. Failed to decode: {len(failed)} {list(failed)[:10]}.", "",
         f"Verification report: {'OK' if ver and ver.get('ok') else 'problems found or not run'}"
         + (f" ({'; '.join(ver['problems'][:5])})" if ver and ver.get("problems") else ""), "",
         f"Duplicate findings: {len(dups)} (see duplicates.csv).", "",
         "## Notes for the report", "",
         "Describe imbalance, bias and limitations from the numbers above. Items that need checking by "
         "watching footage (camera viewpoints, lighting, demographics, staged vs real events) are TBD.", "",
         "## Plots", ""] + [f"![{f}]({f})" for f in figs]
    atomic_write_text(out / "summary.md", "\n".join(L))
    print(f"Wrote {out / 'summary.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
