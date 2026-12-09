"""
prepare_coswara.py  -  Download, extract, filter, validate, and convert
https://github.com/iiscleap/Coswara-Data into speech-disease training data.

Creates:
    data/raw/coswara/<patient_id>/<task_type>.wav
    data/meta.csv   (appended safely at the bottom; existing rows preserved)

Examples:
    python src/prepare_coswara.py --max-dates 3          # fast test on 3 date folders
    python src/prepare_coswara.py                        # full dataset (resumable)
    python src/prepare_coswara.py --tasks cough-heavy cough-shallow breathing-deep
    python src/prepare_coswara.py --label-mode covid_only --min-quality 2
    python src/prepare_coswara.py --source-dir path/to/local/Coswara-Data

Next steps after conversion:
    python src/extract.py
    python src/train1.py
    python src/train2.py covid19
"""
import argparse
import csv
import io
import json
import os
import re
import shutil
import stat
import subprocess
import tarfile
import time
import wave
from collections import Counter
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_REPO_URL = "https://github.com/iiscleap/Coswara-Data.git"
META_COLS = ["path", "patient_id", "dataset", "task_type", "disease", "category"]
ALL_TASKS = (
    "breathing-deep",
    "breathing-shallow",
    "cough-heavy",
    "cough-shallow",
    "counting-fast",
    "counting-normal",
    "vowel-a",
    "vowel-e",
    "vowel-o",
)
COVID_STATUSES = {"positive_mild", "positive_moderate", "positive_asymp"}
SYMPTOM_COLS = ("cold", "cough", "fever", "bd", "st", "ftg", "mp", "loss_of_smell", "diarrhoea")
RESP_COMORB_COLS = ("pneumonia", "cld", "asthma", "others_resp")
DATE_DIR_RE = re.compile(r"^\d{8}$")


# --------------------------------------------------------------------------- labels & annotations
def parse_bool(val) -> bool:
    """Normalize heterogeneous Coswara CSV booleans ('True', True, 'y', NaN)."""
    if val is None or pd.isna(val):
        return False
    if isinstance(val, bool):
        return val
    return str(val).strip().lower() in {"true", "1", "y", "yes"}


def classify_participant(
    row: dict,
    label_mode: str = "multi",
    strict_single_disease: bool = True,
    keep_symptomatic_healthy: bool = False,
) -> tuple[str | None, str]:
    """
    Map a Coswara participant metadata row to (disease, category) or (None, skip_reason).

    - COVID-19 active cases: covid_status in {positive_mild, positive_moderate, positive_asymp}
    - Non-COVID respiratory conditions: pneumonia, cld, asthma, other_respiratory
    - Healthy controls: covid_status == 'healthy' with no respiratory comorbidities
      (and no acute symptoms unless keep_symptomatic_healthy=True)
    """
    cs = str(row.get("covid_status", "")).strip()
    is_covid = cs in COVID_STATUSES
    has_pneum = parse_bool(row.get("pneumonia"))
    has_cld = parse_bool(row.get("cld"))
    has_asthma = parse_bool(row.get("asthma"))
    has_other_r = parse_bool(row.get("others_resp"))
    has_sym = any(parse_bool(row.get(c)) for c in SYMPTOM_COLS)

    named = []
    if is_covid:
        named.append("covid19")
    if has_pneum:
        named.append("pneumonia")
    if has_cld:
        named.append("cld")
    if has_asthma:
        named.append("asthma")

    if label_mode == "covid_only":
        if is_covid:
            if strict_single_disease and (has_pneum or has_cld or has_asthma or has_other_r):
                return None, "excluded_multi_disease"
            return "covid19", "respiratory"
        if cs == "healthy" and not (has_pneum or has_cld or has_asthma or has_other_r):
            if not keep_symptomatic_healthy and has_sym:
                return None, "excluded_symptomatic_healthy"
            return "healthy", "healthy"
        return None, f"excluded_{cs or 'unknown'}"

    if strict_single_disease and len(named) > 1:
        return None, "excluded_multi_disease"
    if named:
        return named[0], "respiratory"
    if has_other_r or cs == "resp_illness_not_identified":
        return "other_respiratory", "respiratory"
    if cs == "healthy":
        if not keep_symptomatic_healthy and has_sym:
            return None, "excluded_symptomatic_healthy"
        return "healthy", "healthy"
    return None, f"excluded_{cs or 'unknown'}"


def load_quality_annotations(annotations_dir: Path) -> dict[tuple[str, str], int]:
    """Load Coswara annotations/*_labels.csv into {(patient_id, task_type): quality_0_1_2}."""
    qmap: dict[tuple[str, str], int] = {}
    if not annotations_dir.is_dir():
        return qmap
    for csv_path in sorted(annotations_dir.glob("*_labels.csv")):
        df = pd.read_csv(csv_path)
        df.columns = [c.strip() for c in df.columns]
        if "FILENAME" not in df.columns or "QUALITY" not in df.columns:
            continue
        for fname, qual in zip(df["FILENAME"], df["QUALITY"]):
            if pd.isna(fname) or pd.isna(qual):
                continue
            s = str(fname).strip()
            if "_" not in s:
                continue
            pid, task = s.rsplit("_", 1)
            try:
                qmap[(pid, task)] = int(qual)
            except (TypeError, ValueError):
                continue
    return qmap


def build_participant_table(
    meta_csvs: list[Path],
    label_mode: str,
    strict_single_disease: bool,
    keep_symptomatic_healthy: bool,
) -> tuple[dict[str, tuple[str, str]], Counter]:
    """Parse combined_data.csv (and optional per-date CSV fallbacks) into valid participant labels."""
    frames = [pd.read_csv(p) for p in meta_csvs if p.is_file()]
    if not frames:
        raise FileNotFoundError("No Coswara metadata CSV found (expected combined_data.csv).")
    df = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["id"], keep="first")

    labels: dict[str, tuple[str, str]] = {}
    stats: Counter = Counter()
    for rec in df.to_dict(orient="records"):
        pid = str(rec.get("id", "")).strip()
        if not pid:
            continue
        disease, cat_or_reason = classify_participant(
            rec,
            label_mode=label_mode,
            strict_single_disease=strict_single_disease,
            keep_symptomatic_healthy=keep_symptomatic_healthy,
        )
        if disease is None:
            stats[cat_or_reason] += 1
        else:
            labels[pid] = (disease, cat_or_reason)
            stats[f"kept_{disease}"] += 1
    return labels, stats


# --------------------------------------------------------------------------- audio streaming & checks
class MultiPartReader(io.RawIOBase):
    """Stream split .tar.gz.aa/.ab/... chunks sequentially without copying to a temp archive."""

    def __init__(self, paths: list[Path]):
        self._paths = [Path(p) for p in paths]
        self._idx = 0
        self._fh = None

    def readable(self) -> bool:
        return True

    def readinto(self, b) -> int:
        while True:
            if self._fh is None:
                if self._idx >= len(self._paths):
                    return 0
                self._fh = open(self._paths[self._idx], "rb")
                self._idx += 1
            n = self._fh.readinto(b)
            if n:
                return n
            self._fh.close()
            self._fh = None

    def close(self) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None
        super().close()


def validate_wav(path: Path, min_sec: float = 0.1) -> tuple[bool, str]:
    """Verify non-empty, valid WAV duration >= min_sec, and non-silent signal."""
    if not path.is_file() or path.stat().st_size <= 44:
        return False, "empty_or_missing"
    try:
        with wave.open(str(path), "rb") as w:
            sr = w.getframerate()
            nframes = w.getnframes()
            sw = w.getsampwidth()
            if sr <= 0 or nframes <= 0:
                return False, "zero_frames"
            dur = nframes / sr
            if dur < min_sec:
                return False, "too_short"
            raw = w.readframes(min(nframes, sr * 30))
            if not raw:
                return False, "empty_frames"
            if sw == 1:
                arr = np.frombuffer(raw, dtype=np.uint8)
                if np.all(arr == arr[0]):
                    return False, "silent"
            elif sw == 2:
                arr = np.frombuffer(raw, dtype="<i2")
                if len(arr) == 0 or np.all(arr == arr[0]):
                    return False, "silent"
            elif sw == 3:
                trim = len(raw) - (len(raw) % 3)
                arr = np.frombuffer(raw[:trim], dtype=np.uint8).reshape(-1, 3)
                if len(arr) == 0 or np.all(arr == arr[0]):
                    return False, "silent"
            elif sw == 4:
                arr = np.frombuffer(raw, dtype="<i4")
                if len(arr) == 0 or np.all(arr == arr[0]):
                    return False, "silent"
        return True, "ok"
    except wave.Error:
        with open(path, "rb") as f:
            hdr = f.read(12)
        if hdr[:4] == b"RIFF" and hdr[8:12] == b"WAVE":
            try:
                import soundfile as sf

                info = sf.info(str(path))
                if info.duration < min_sec:
                    return False, "too_short"
                return True, "ok"
            except ImportError:
                return True, "ok"
            except Exception:
                return False, "corrupt_wav"
        return False, "invalid_wav_header"
    except Exception:
        return False, "corrupt_wav"


def _parse_wav_member(member_name: str) -> tuple[str, str] | None:
    """Safely extract (patient_id, task_type) from a tar member path."""
    p = PurePosixPath(member_name)
    if p.is_absolute() or ".." in p.parts or len(p.parts) < 2:
        return None
    fname = p.parts[-1]
    if not fname.lower().endswith(".wav"):
        return None
    return p.parts[-2], fname[:-4]


def _should_keep_clip(
    pid: str,
    task: str,
    labels: dict[str, tuple[str, str]],
    allowed_tasks: set[str],
    quality_map: dict[tuple[str, str], int],
    min_quality: int,
    stats: Counter,
) -> tuple[str, str] | None:
    """Check participant label, task filter, and annotation quality gate."""
    if task not in allowed_tasks:
        stats["skip_task_filter"] += 1
        return None
    label = labels.get(pid)
    if label is None:
        stats["skip_unlabeled_or_excluded_patient"] += 1
        return None
    if min_quality > 0 and quality_map:
        q = quality_map.get((pid, task))
        if q is None or q < min_quality:
            stats["skip_low_quality"] += 1
            return None
    return label


def extract_archive_parts(
    parts: list[Path],
    out_dir: Path,
    labels: dict[str, tuple[str, str]],
    allowed_tasks: set[str],
    quality_map: dict[tuple[str, str], int],
    min_quality: int,
    min_sec: float,
    stats: Counter,
) -> list[tuple[Path, str, str, str, str]]:
    """Stream split .tar.gz.* archive parts, validate WAVs, and save accepted clips."""
    records = []
    reader = io.BufferedReader(MultiPartReader(parts), buffer_size=1024 * 1024)
    try:
        with tarfile.open(fileobj=reader, mode="r|gz") as tf:
            for member in tf:
                if not member.isfile():
                    continue
                parsed = _parse_wav_member(member.name)
                if parsed is None:
                    continue
                pid, task = parsed
                label = _should_keep_clip(pid, task, labels, allowed_tasks, quality_map, min_quality, stats)
                if label is None:
                    continue
                disease, category = label
                dst = out_dir / pid / f"{task}.wav"
                dst.parent.mkdir(parents=True, exist_ok=True)
                if not dst.exists():
                    src_f = tf.extractfile(member)
                    if src_f is None:
                        stats["skip_extract_fail"] += 1
                        continue
                    tmp = dst.with_suffix(".wav.tmp")
                    try:
                        with open(tmp, "wb") as out_f:
                            shutil.copyfileobj(src_f, out_f, length=256 * 1024)
                        tmp.replace(dst)
                    finally:
                        if tmp.exists():
                            tmp.unlink(missing_ok=True)
                ok, reason = validate_wav(dst, min_sec=min_sec)
                if not ok:
                    dst.unlink(missing_ok=True)
                    stats[f"skip_audio_{reason}"] += 1
                    continue
                stats["accepted_clips"] += 1
                records.append((dst, pid, task, disease, category))
    finally:
        reader.close()
    return records


def collect_extracted_wavs(
    source_dir: Path,
    out_dir: Path,
    labels: dict[str, tuple[str, str]],
    allowed_tasks: set[str],
    quality_map: dict[tuple[str, str], int],
    min_quality: int,
    min_sec: float,
    stats: Counter,
) -> list[tuple[Path, str, str, str, str]]:
    """Collect already-extracted .wav files from a local Coswara directory."""
    records = []
    search_root = source_dir / "Extracted_data" if (source_dir / "Extracted_data").is_dir() else source_dir
    for wav_path in sorted(search_root.rglob("*.wav")):
        pid = wav_path.parent.name
        task = wav_path.stem
        label = _should_keep_clip(pid, task, labels, allowed_tasks, quality_map, min_quality, stats)
        if label is None:
            continue
        dst = out_dir / pid / f"{task}.wav"
        if wav_path.resolve() != dst.resolve():
            dst.parent.mkdir(parents=True, exist_ok=True)
            if not dst.exists():
                shutil.copy2(wav_path, dst)
        ok, reason = validate_wav(dst, min_sec=min_sec)
        if not ok:
            dst.unlink(missing_ok=True)
            stats[f"skip_audio_{reason}"] += 1
            continue
        disease, category = label
        stats["accepted_clips"] += 1
        records.append((dst, pid, task, disease, category))
    return records


# --------------------------------------------------------------------------- git sparse clone
def _run_git(args: list[str], cwd: Path | None = None) -> str:
    res = subprocess.run(
        ["git", *args],
        cwd=str(cwd) if cwd else None,
        text=True,
        capture_output=True,
    )
    if res.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed:\n{res.stderr.strip()}")
    return res.stdout


def ensure_sparse_repo(repo_dir: Path, repo_url: str) -> list[str]:
    """Initialize/update treeless sparse Coswara clone and fetch metadata + annotations."""
    if not (repo_dir / ".git").is_dir():
        repo_dir.parent.mkdir(parents=True, exist_ok=True)
        print(f"Cloning Coswara metadata from {repo_url} (treeless sparse checkout)...")
        _run_git(["clone", "--depth", "1", "--filter=blob:none", "--no-checkout", repo_url, str(repo_dir)])

    _run_git(["sparse-checkout", "init", "--no-cone"], cwd=repo_dir)
    _run_git(
        ["sparse-checkout", "set", "/combined_data.csv", "/csv_labels_legend.json", "/annotations"],
        cwd=repo_dir,
    )
    _run_git(["checkout", "-f", "HEAD"], cwd=repo_dir)

    tree_out = _run_git(["ls-tree", "--name-only", "HEAD"], cwd=repo_dir)
    return sorted(name.strip() for name in tree_out.splitlines() if DATE_DIR_RE.match(name.strip()))


def fetch_date_folder(repo_dir: Path, date_str: str, retries: int = 8) -> list[Path]:
    """Fetch a single YYYYMMDD date folder's split archives into the sparse working tree."""
    for attempt in range(1, retries + 1):
        try:
            _run_git(
                ["-c", "http.version=HTTP/1.1", "sparse-checkout", "set",
                 "/combined_data.csv", "/csv_labels_legend.json", "/annotations", f"/{date_str}"],
                cwd=repo_dir,
            )
            _run_git(["-c", "http.version=HTTP/1.1", "checkout", "-f", "HEAD"], cwd=repo_dir)
            return sorted((repo_dir / date_str).glob("*.tar.gz.*"))
        except RuntimeError as e:
            if attempt >= retries:
                raise
            wait_s = min(60, 10 * attempt)
            print(f"  [retry {attempt}/{retries - 1}] git fetch failed for {date_str}, retrying in {wait_s}s: {e}")
            time.sleep(wait_s)
    return []


def release_date_folder(repo_dir: Path) -> None:
    """Drop downloaded date archives from the working tree after extraction."""
    _run_git(
        ["sparse-checkout", "set", "/combined_data.csv", "/csv_labels_legend.json", "/annotations"],
        cwd=repo_dir,
    )
    _run_git(["checkout", "-f", "HEAD"], cwd=repo_dir)


# --------------------------------------------------------------------------- meta.csv writer
def _rel_path(p: Path) -> str:
    try:
        return p.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return Path(os.path.relpath(p.resolve(), ROOT.resolve())).as_posix()


def append_meta_csv(
    meta_path: Path,
    records: list[tuple[Path, str, str, str, str]],
    dataset_name: str,
    overwrite: bool = False,
) -> tuple[int, int]:
    """
    Append new rows to data/meta.csv at the bottom without reordering existing rows.
    Returns (added_count, total_count).
    """
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    existing_rows: list[dict[str, str]] = []
    seen_paths: set[str] = set()

    if meta_path.is_file() and not overwrite:
        with open(meta_path, "r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames != META_COLS:
                raise ValueError(f"Expected columns {META_COLS} in {meta_path}, found {reader.fieldnames}")
            for row in reader:
                existing_rows.append(row)
                seen_paths.add(row["path"])

    new_rows: list[dict[str, str]] = []
    for wav_path, pid, task, disease, category in records:
        rel = _rel_path(wav_path)
        if rel in seen_paths:
            continue
        seen_paths.add(rel)
        new_rows.append({
            "path": rel,
            "patient_id": pid,
            "dataset": dataset_name,
            "task_type": task,
            "disease": disease,
            "category": category,
        })

    all_rows = existing_rows + new_rows
    tmp = meta_path.with_suffix(".csv.tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=META_COLS)
        writer.writeheader()
        writer.writerows(all_rows)
    tmp.replace(meta_path)
    return len(new_rows), len(all_rows)


# --------------------------------------------------------------------------- orchestration
def _rmtree_force(path: Path) -> None:
    """Remove directory tree including read-only .git pack files on Windows."""
    def _on_err(func, p, _exc):
        os.chmod(p, stat.S_IWRITE)
        func(p)

    if path.exists():
        shutil.rmtree(path, onerror=_on_err)


def _load_state(state_path: Path, config_key: dict) -> set[str]:
    if not state_path.is_file():
        return set()
    try:
        data = json.loads(state_path.read_text(encoding="utf-8"))
        if data.get("config") != config_key:
            return set()
        return set(data.get("completed_dates", []))
    except Exception:
        return set()


def _save_state(state_path: Path, completed: set[str], config_key: dict) -> None:
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(
        json.dumps({"config": config_key, "completed_dates": sorted(completed)}, indent=2),
        encoding="utf-8",
    )


def _select_dates(all_dates: list[str], req_dates: list[str] | None, max_dates: int | None) -> list[str]:
    if req_dates:
        missing = sorted(set(req_dates) - set(all_dates))
        if missing:
            raise ValueError(f"Requested date folders not found: {missing}")
        selected = [d for d in all_dates if d in set(req_dates)]
    else:
        selected = list(all_dates)
    if max_dates is not None:
        selected = selected[:max_dates]
    return selected


def run_pipeline(args) -> None:
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    meta_path = Path(args.meta)
    if not meta_path.is_absolute():
        meta_path = ROOT / meta_path

    allowed_tasks = set(args.tasks or ALL_TASKS)
    unknown_tasks = allowed_tasks - set(ALL_TASKS)
    if unknown_tasks:
        raise ValueError(f"Unknown task types {sorted(unknown_tasks)}. Valid: {ALL_TASKS}")

    out_dir.mkdir(parents=True, exist_ok=True)
    state_path = out_dir / ".coswara_state.json"
    config_key = {
        "tasks": sorted(allowed_tasks),
        "min_quality": args.min_quality,
        "min_sec": args.min_sec,
        "label_mode": args.label_mode,
        "allow_multi_disease": args.allow_multi_disease,
        "keep_symptomatic_healthy": args.keep_symptomatic_healthy,
    }
    completed_dates = set() if args.reextract else _load_state(state_path, config_key)

    source_is_remote = args.source_dir is None
    if source_is_remote:
        repo_dir = Path(args.cache_dir)
        if not repo_dir.is_absolute():
            repo_dir = ROOT / repo_dir
        available_dates = ensure_sparse_repo(repo_dir, args.repo_url)
    else:
        repo_dir = Path(args.source_dir).resolve()
        if not repo_dir.is_dir():
            raise FileNotFoundError(f"--source-dir does not exist: {repo_dir}")
        available_dates = sorted(p.name for p in repo_dir.iterdir() if p.is_dir() and DATE_DIR_RE.match(p.name))

    quality_map = load_quality_annotations(repo_dir / "annotations")
    extra_csvs = [repo_dir / "combined_data.csv"] + sorted(repo_dir.glob("202*/202*.csv"))
    labels, label_stats = build_participant_table(
        extra_csvs,
        label_mode=args.label_mode,
        strict_single_disease=not args.allow_multi_disease,
        keep_symptomatic_healthy=args.keep_symptomatic_healthy,
    )
    print(f"Participant labels ready ({args.label_mode}): "
          + ", ".join(f"{k.removeprefix('kept_')}={v}" for k, v in sorted(label_stats.items()) if k.startswith("kept_")))

    clip_stats: Counter = Counter()
    all_records: list[tuple[Path, str, str, str, str]] = []

    has_extracted_dir = (repo_dir / "Extracted_data").is_dir()
    has_tar_archives = any(any((repo_dir / d).glob("*.tar.gz.*")) for d in available_dates)

    overwrite_pending = args.overwrite_meta
    if not source_is_remote and (has_extracted_dir or not has_tar_archives):
        print(f"Scanning already-extracted audio in {repo_dir}...")
        all_records = collect_extracted_wavs(
            repo_dir, out_dir, labels, allowed_tasks, quality_map, args.min_quality, args.min_sec, clip_stats
        )
        added, total = append_meta_csv(meta_path, all_records, args.dataset, overwrite=overwrite_pending)
        overwrite_pending = False
        print(f"Wrote +{added} rows to {_rel_path(meta_path)} (total={total})")
    else:
        selected_dates = _select_dates(available_dates, args.dates, args.max_dates)
        print(f"Processing {len(selected_dates)} Coswara date folder(s)...")
        had_skipped_completed = False
        for idx, date_str in enumerate(selected_dates, 1):
            if date_str in completed_dates:
                print(f"[{idx}/{len(selected_dates)}] {date_str} already extracted; skipping download.")
                had_skipped_completed = True
                continue

            print(f"[{idx}/{len(selected_dates)}] {date_str} ...")
            if source_is_remote:
                parts = fetch_date_folder(repo_dir, date_str)
            else:
                parts = sorted((repo_dir / date_str).glob("*.tar.gz.*"))

            if parts:
                recs = extract_archive_parts(
                    parts, out_dir, labels, allowed_tasks, quality_map, args.min_quality, args.min_sec, clip_stats
                )
                all_records.extend(recs)
                added, total = append_meta_csv(meta_path, recs, args.dataset, overwrite=overwrite_pending)
                overwrite_pending = False
                print(f"  +{added} rows to {_rel_path(meta_path)} (total={total})")
            completed_dates.add(date_str)
            _save_state(state_path, completed_dates, config_key)
            if source_is_remote and not args.keep_archives:
                release_date_folder(repo_dir)

        if overwrite_pending or had_skipped_completed or (len(selected_dates) > 0 and not all_records):
            existing_wavs = collect_extracted_wavs(
                out_dir, out_dir, labels, allowed_tasks, quality_map, args.min_quality, args.min_sec, clip_stats
            )
            added, total = append_meta_csv(meta_path, existing_wavs, args.dataset, overwrite=overwrite_pending)
            print(f"Synced existing clips: +{added} rows to {_rel_path(meta_path)} (total={total})")

    if source_is_remote and not args.keep_archives and not args.keep_repo and repo_dir.exists():
        _rmtree_force(repo_dir)

    print("\nConversion summary:")
    print(f"  audio clips accepted : {clip_stats['accepted_clips']}")
    for k, v in sorted(clip_stats.items()):
        if k.startswith("skip_"):
            print(f"  {k:21s}: {v}")
    for k, v in sorted(label_stats.items()):
        if k.startswith("excluded_"):
            print(f"  {k:21s}: {v}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Convert iiscleap/Coswara-Data into speech-disease dataset + meta.csv")
    ap.add_argument("--repo-url", default=DEFAULT_REPO_URL)
    ap.add_argument("--source-dir", default=None, help="Existing local Coswara-Data directory (skip cloning)")
    ap.add_argument("--cache-dir", default="data/raw/_coswara_repo", help="Sparse git cache folder")
    ap.add_argument("--out-dir", default="data/raw/coswara", help="Output directory for validated .wav files")
    ap.add_argument("--meta", default="data/meta.csv", help="Output meta.csv path")
    ap.add_argument("--dataset", default="coswara", help="Value for the `dataset` column in meta.csv")
    ap.add_argument("--dates", nargs="+", default=None, help="Specific YYYYMMDD folders to process")
    ap.add_argument("--max-dates", type=int, default=None, help="Limit number of date folders (e.g. 3 for testing)")
    ap.add_argument("--tasks", nargs="+", default=None, help=f"Subset of tasks from: {', '.join(ALL_TASKS)}")
    ap.add_argument("--min-quality", type=int, default=1, choices=[0, 1, 2], help="Min annotation quality (0=all, 1=good+, 2=excellent)")
    ap.add_argument("--min-sec", type=float, default=0.1, help="Minimum audio duration in seconds")
    ap.add_argument("--label-mode", default="multi", choices=["multi", "covid_only"])
    ap.add_argument("--allow-multi-disease", action="store_true", help="Keep patients with overlapping named diseases")
    ap.add_argument("--keep-symptomatic-healthy", action="store_true", help="Keep covid_status=healthy rows that have acute symptoms")
    ap.add_argument("--keep-archives", action="store_true", help="Keep downloaded .tar.gz.* chunks in cache_dir")
    ap.add_argument("--keep-repo", action="store_true", help="Keep sparse git cache folder after completion")
    ap.add_argument("--reextract", action="store_true", help="Ignore .coswara_state.json and reprocess dates")
    ap.add_argument("--overwrite-meta", action="store_true", help="Rebuild meta.csv from scratch instead of appending")
    run_pipeline(ap.parse_args())


if __name__ == "__main__":
    main()
