"""Download the UCF-Crime subset (Shoplifting, Shooting, Normal) from Kaggle to Google Drive.

Steps:
1. Read Kaggle credentials from Colab Secrets (KAGGLE_USERNAME, KAGGLE_KEY) or the environment.
2. List every file in the Kaggle dataset and save the list.
3. Download the split files, temporal annotations and readme.
4. Select the subset (see utils/constants.py and configs/default.yaml) and resolve Kaggle paths.
5. Check free Drive space, then download only the selected videos with
   ``kaggle datasets download -f``. Existing files with the right size are skipped.
6. Verify split files, annotations, Testing_Normal_Videos and sample decoding. Anything missing
   is reported and the script exits with an error. Nothing is substituted.

Usage (Colab):
    python -m data.download_subset --set paths.root=/content/drive/MyDrive/ucf_crime_subset
    python -m data.download_subset --verify-only
"""
from __future__ import annotations

import argparse
import os
import posixpath
import shutil
import subprocess
import sys
import urllib.parse
import zipfile
from pathlib import Path

import pandas as pd
import requests

from data.ucf_index import (SplitEntry, parse_annotations, parse_split_file, pick_text_file,
                            resolve_kaggle_path, select_subset)
from utils.config import add_config_args, config_from_args
from utils.constants import ANOMALY_CLASSES, NORMAL_LABEL
from utils.io import atomic_write_csv, atomic_write_json

API = "https://www.kaggle.com/api/v1"


# --------------------------------------------------------------------------- credentials
def load_kaggle_credentials() -> tuple[str, str] | None:
    """Return (username, key) from Colab Secrets or environment. Never printed or logged."""
    user = os.environ.get("KAGGLE_USERNAME")
    key = os.environ.get("KAGGLE_KEY")
    if not (user and key):
        try:
            from google.colab import userdata  # type: ignore

            user = userdata.get("KAGGLE_USERNAME")
            key = userdata.get("KAGGLE_KEY")
        except Exception:
            pass
    if user and key:
        os.environ["KAGGLE_USERNAME"] = user
        os.environ["KAGGLE_KEY"] = key
        return user, key
    return None


# --------------------------------------------------------------------------- listing
def list_dataset_files(ref: str, auth) -> dict[str, int]:
    files: dict[str, int] = {}
    token = None
    while True:
        params = {"pageSize": 1000}
        if token:
            params["pageToken"] = token
        r = requests.get(f"{API}/datasets/list/{ref}", params=params, auth=auth, timeout=60)
        r.raise_for_status()
        d = r.json()
        for f in d.get("datasetFiles", []):
            files[f["name"]] = int(f.get("totalBytes") or 0)
        token = d.get("nextPageTokenNullable") or d.get("nextPageToken")
        if not token:
            return files


# --------------------------------------------------------------------------- download
def _download_cli(ref: str, kaggle_path: str, out_dir: Path) -> Path | None:
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = ["kaggle", "datasets", "download", ref, "-f", kaggle_path, "-p", str(out_dir), "-q", "-o"]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        print(f"  kaggle CLI failed for {kaggle_path}: {res.stderr.strip()[:300]}")
        return None
    base = posixpath.basename(kaggle_path)
    for cand in (out_dir / base, out_dir / (base + ".zip")):
        if cand.exists():
            return cand
    return None


def _download_http(ref: str, kaggle_path: str, out_dir: Path, auth) -> Path | None:
    """Fallback: the same REST endpoint the CLI uses."""
    out_dir.mkdir(parents=True, exist_ok=True)
    url = f"{API}/datasets/download/{ref}/{urllib.parse.quote(kaggle_path, safe='')}"
    dest = out_dir / posixpath.basename(kaggle_path)
    with requests.get(url, auth=auth, stream=True, timeout=120) as r:
        if r.status_code != 200:
            print(f"  HTTP download failed for {kaggle_path}: status {r.status_code}")
            return None
        with open(dest, "wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 20):
                f.write(chunk)
    return dest


def _unpack(path: Path, expected_name: str) -> Path:
    """Kaggle serves larger single files as a zip archive, sometimes under the original name
    (observed: ``Shooting001_x264.mp4`` arrives as application/zip). Detect by content, not suffix."""
    if expected_name.lower().endswith(".zip") or not zipfile.is_zipfile(path):
        return path
    archive = path.with_name(path.name + ".download.zip")
    os.replace(path, archive)
    target = path.parent / expected_name
    with zipfile.ZipFile(archive) as z:
        member = next((m for m in z.namelist() if posixpath.basename(m) == expected_name), None)
        if member is None:
            raise RuntimeError(f"{archive} does not contain {expected_name}")
        with z.open(member) as src, open(target, "wb") as dst:
            shutil.copyfileobj(src, dst)
    archive.unlink()
    return target


def download_file(ref: str, kaggle_path: str, size: int, raw_dir: Path, scratch: Path, auth) -> str:
    """Download one file to raw_dir/kaggle_path. Returns 'skipped', 'downloaded' or 'failed'."""
    dest = raw_dir / kaggle_path
    if dest.exists() and (size == 0 or dest.stat().st_size == size):
        return "skipped"
    got = _download_cli(ref, kaggle_path, scratch) if shutil.which("kaggle") else None
    if got is None:
        got = _download_http(ref, kaggle_path, scratch, auth)
    if got is None:
        return "failed"
    got = _unpack(got, posixpath.basename(kaggle_path))
    if size and got.stat().st_size != size:
        print(f"  size mismatch for {kaggle_path}: got {got.stat().st_size}, expected {size}")
        got.unlink()
        return "failed"
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name("." + dest.name + ".partial")
    shutil.move(str(got), tmp)       # may be a cross-device copy onto Drive
    os.replace(tmp, dest)            # atomic rename on the destination filesystem
    return "downloaded"


# --------------------------------------------------------------------------- verification
def try_decode(path: Path, n_frames: int = 32) -> tuple[bool, str]:
    import cv2

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return False, "cannot open"
    ok_count = 0
    for _ in range(n_frames):
        ok, frame = cap.read()
        if not ok:
            break
        ok_count += 1
    cap.release()
    if ok_count == 0:
        return False, "no frames decoded"
    return True, f"decoded {ok_count} frames"


def verify(cfg: dict, manifest: pd.DataFrame, listing: dict[str, int], text_paths: dict[str, str | None]) -> dict:
    raw = Path(cfg["paths"]["raw"])
    ds = cfg["dataset"]
    report: dict = {"ok": True, "problems": [], "checks": {}}

    def problem(msg: str):
        report["ok"] = False
        report["problems"].append(msg)

    for key in ("train_split_file", "test_split_file", "annotation_file"):
        name = ds[key]
        kp = text_paths.get(name)
        local = raw / kp if kp else None
        exists = bool(local and local.exists() and local.stat().st_size > 0)
        report["checks"][name] = "present" if exists else "MISSING"
        if not exists:
            problem(f"{name} is missing or empty")

    has_test_normal = any(p.startswith("Testing_Normal_Videos/") for p in listing)
    report["checks"]["Testing_Normal_Videos in Kaggle listing"] = has_test_normal
    if not has_test_normal:
        problem("Testing_Normal_Videos folder not found in the Kaggle dataset")

    unresolved = manifest[manifest["kaggle_path"].isna()]
    for _, r in unresolved.iterrows():
        problem(f"{r['entry']} ({r['official_split']}) not found in the Kaggle dataset")

    present = manifest[manifest["kaggle_path"].notna()].copy()
    present["exists"] = [(raw / p).exists() for p in present["kaggle_path"]]
    for _, r in present[~present["exists"]].iterrows():
        problem(f"{r['kaggle_path']} was not downloaded")
    report["checks"]["videos_present"] = int(present["exists"].sum())
    report["checks"]["videos_expected"] = int(len(manifest))

    # Every selected anomalous test video needs temporal annotations.
    ann_path = Path(cfg["paths"]["annotations"])
    if ann_path.exists():
        ann = pd.read_csv(ann_path)
        test_anom = manifest[(manifest.official_split == "test") & (manifest.binary_label == 1)]
        missing_ann = sorted(set(test_anom.video_id) - set(ann.video_id))
        report["checks"]["test_anomaly_videos_with_annotations"] = int(len(test_anom) - len(missing_ann))
        for v in missing_ann:
            problem(f"No temporal annotation for test video {v}")

    decode = []
    for cls in [NORMAL_LABEL] + ANOMALY_CLASSES:
        rows = present[(present.crime_class == cls) & present.exists].head(ds["sample_decode_videos"])
        for _, r in rows.iterrows():
            ok, msg = try_decode(raw / r["kaggle_path"])
            decode.append({"video_id": r["video_id"], "ok": ok, "detail": msg})
            if not ok:
                problem(f"Sample video {r['video_id']} failed to decode: {msg}")
    report["sample_decode"] = decode
    counts = manifest.groupby(["official_split", "crime_class"]).size().reset_index(name="n")
    report["selected_counts"] = counts.to_dict(orient="records")
    return report


# --------------------------------------------------------------------------- main
def build_manifest(selected: list[SplitEntry], listing: dict[str, int], raw: Path,
                   ann_videos: set[str]) -> pd.DataFrame:
    rows = []
    for e in selected:
        kp = resolve_kaggle_path(e, listing)
        rows.append({
            "video_id": e.video_id,
            "official_split": e.split,
            "crime_class": e.crime_class,
            "binary_label": int(e.crime_class != NORMAL_LABEL),
            "entry": e.entry,
            "kaggle_path": kp,
            "local_path": str(raw / kp) if kp else None,
            "size_bytes": listing.get(kp, 0) if kp else 0,
            "has_temporal_annotation": e.split == "test" and e.video_id in ann_videos,
        })
    return pd.DataFrame(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(ap)
    ap.add_argument("--verify-only", action="store_true", help="Skip downloads, only verify")
    ap.add_argument("--dry-run", action="store_true", help="Fetch split/annotation files, select the subset and "
                                                          "report sizes; download no videos")
    args = ap.parse_args(argv)
    cfg = config_from_args(args)
    ds, paths = cfg["dataset"], cfg["paths"]
    raw, scratch = Path(paths["raw"]), Path(paths["scratch"])
    raw.mkdir(parents=True, exist_ok=True)

    creds = load_kaggle_credentials()
    auth = creds if creds else None
    if creds is None and not args.verify_only:
        print("WARNING: no Kaggle credentials found (Colab Secrets KAGGLE_USERNAME / KAGGLE_KEY). "
              "Listing may work anonymously; downloads may fail.")

    listing = list_dataset_files(ds["kaggle_ref"], auth)
    atomic_write_csv(raw / "kaggle_file_list.csv",
                     pd.DataFrame(sorted(listing.items()), columns=["path", "size_bytes"]))
    print(f"Kaggle dataset lists {len(listing)} files")

    text_paths = {name: pick_text_file(name, listing) for name in
                  (ds["train_split_file"], ds["test_split_file"], ds["annotation_file"], ds["readme_file"])}
    for name, kp in text_paths.items():
        if kp is None:
            print(f"MISSING in Kaggle listing: {name}")
        elif not args.verify_only:   # text files are small, so --dry-run fetches them too
            download_file(ds["kaggle_ref"], kp, listing[kp], raw, scratch, auth)

    def read_text(name):
        kp = text_paths.get(name)
        p = raw / kp if kp else None
        return p.read_text() if p and p.exists() else None

    train_txt, test_txt, ann_txt = (read_text(ds["train_split_file"]), read_text(ds["test_split_file"]),
                                    read_text(ds["annotation_file"]))
    if train_txt is None or test_txt is None:
        print("Cannot select the subset: official split files are missing. Nothing was substituted.")
        return 2
    train, test = parse_split_file(train_txt, "train"), parse_split_file(test_txt, "test")
    selected = select_subset(train, test, ds, cfg["seed"])

    ann = parse_annotations(ann_txt) if ann_txt else None
    ann_videos = set(ann.attrs["videos"]) if ann is not None else set()
    manifest = build_manifest(selected, listing, raw, ann_videos)
    if ann is not None:
        sel_test = set(manifest.loc[manifest.official_split == "test", "video_id"])
        atomic_write_csv(Path(paths["annotations"]), ann[ann.video_id.isin(sel_test)].reset_index(drop=True))
    atomic_write_csv(Path(paths["manifest"]), manifest)

    print(manifest.groupby(["official_split", "crime_class"]).agg(n=("video_id", "count"),
                                                                    GB=("size_bytes", lambda s: s.sum() / 1e9)))

    if not args.verify_only:
        todo = manifest[manifest.kaggle_path.notna()]
        todo = todo[[not (raw / p).exists() or (raw / p).stat().st_size != s
                     for p, s in zip(todo.kaggle_path, todo.size_bytes)]]
        need_gb = todo.size_bytes.sum() / 1e9
        free_gb = shutil.disk_usage(raw).free / 1e9
        print(f"To download: {len(todo)} files, {need_gb:.2f} GB. Free space at {raw}: {free_gb:.1f} GB")
        if args.dry_run:
            return 0
        margin = ds["free_space_margin_gb"]
        if need_gb > 0 and free_gb < need_gb + margin:
            print(f"Not enough free space: need {need_gb:.2f} GB + {margin} GB margin, "
                  f"have {free_gb:.1f} GB. Aborting.")
            return 3
        status = {"skipped": 0, "downloaded": 0, "failed": 0}
        for i, r in enumerate(todo.itertuples(), 1):
            st = download_file(ds["kaggle_ref"], r.kaggle_path, r.size_bytes, raw, scratch, auth)
            status[st] += 1
            print(f"[{i}/{len(todo)}] {st}: {r.kaggle_path}")
        print(status)

    report = verify(cfg, manifest, listing, text_paths)
    atomic_write_json(raw.parent / "verification_report.json", report)
    print("Verification:", "OK" if report["ok"] else "PROBLEMS FOUND")
    for p in report["problems"]:
        print("  -", p)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
