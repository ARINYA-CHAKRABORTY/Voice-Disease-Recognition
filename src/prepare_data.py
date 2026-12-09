"""
prepare_data.py  -  Download, validate, and convert MDVR-KCL (Zenodo 2867216)
and TORGO (Kaggle pranaykoppula/torgo-audio) into ONE output folder and data/meta.csv.

Output layout:
    data/raw/combined/
        healthy/<patient_id>/*.wav
        parkinsons/<patient_id>/*.wav
        dysarthria/<patient_id>/*.wav
    data/meta.csv   (columns: path,patient_id,dataset,task_type,disease,category)

Usage:
    python src/prepare_data.py
    python src/prepare_data.py --torgo-max-per-patient 60
    python src/prepare_data.py --mdvr-source path/to/mdvr.zip --torgo-source path/to/torgo.zip
"""
import argparse
import csv
import hashlib
import os
import random
import re
import shutil
import subprocess
import urllib.request
import wave
import zipfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
META_COLS = ["path", "patient_id", "dataset", "task_type", "disease", "category"]

MDVR_URL = "https://zenodo.org/api/records/2867216/files/26_29_09_2017_KCL.zip/content"
MDVR_MD5 = "98c51bdd2b092b93f8bb038dea4505fa"
TORGO_SLUG = "pranaykoppula/torgo-audio"
TORGO_URL = f"https://www.kaggle.com/api/v1/datasets/download/{TORGO_SLUG}"

MDVR_TASK_MAP = {"readtext": "read_text", "spontaneousdialogue": "spontaneous_dialogue"}
MDVR_FILE_RE = re.compile(r"^(ID\d+)_?(hc|pd)(?:_|$)", re.IGNORECASE)

TORGO_GROUPS = {
    "f_con": ("healthy", "healthy"),
    "m_con": ("healthy", "healthy"),
    "f_dys": ("dysarthria", "neuro"),
    "m_dys": ("dysarthria", "neuro"),
}
TORGO_MICS = {"arraymic": "array_mic", "headmic": "head_mic"}
TORGO_DIR_RE = re.compile(r"^(?:wav_)?(arrayMic|headMic)_([FM]C?\d+?)(?:(S\d+))?$", re.IGNORECASE)
TORGO_SPK_RE = re.compile(r"^([FM]C?\d+)$", re.IGNORECASE)
TORGO_SES_RE = re.compile(r"^(S\d+)$", re.IGNORECASE)


def validate_wav(path: Path, min_sec: float = 0.1) -> tuple[bool, str]:
    """Verify non-empty, valid WAV duration >= min_sec, and non-silent signal."""
    if not path.is_file() or path.stat().st_size <= 44:
        return False, "empty_or_missing"
    try:
        with wave.open(str(path), "rb") as w:
            sr, nframes, sw = w.getframerate(), w.getnframes(), w.getsampwidth()
            if sr <= 0 or nframes <= 0:
                return False, "zero_frames"
            if (nframes / sr) < min_sec:
                return False, "too_short"
            raw = w.readframes(min(nframes, sr * 30))
            if not raw:
                return False, "empty_frames"
            if sw in (1, 2, 4):
                dt = {1: np.uint8, 2: "<i2", 4: "<i4"}[sw]
                arr = np.frombuffer(raw, dtype=dt)
                if len(arr) == 0 or np.all(arr == arr[0]):
                    return False, "silent"
            elif sw == 3:
                arr = np.frombuffer(raw[: len(raw) - (len(raw) % 3)], dtype=np.uint8).reshape(-1, 3)
                if len(arr) == 0 or np.all(arr == arr[0]):
                    return False, "silent"
        return True, "ok"
    except wave.Error:
        with open(path, "rb") as f:
            hdr = f.read(12)
        return (hdr[:4] == b"RIFF" and hdr[8:12] == b"WAVE"), "invalid_wav_header"
    except Exception:
        return False, "corrupt_wav"


def _file_md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _download(url: str, dst: Path, expected_md5: str | None = None, ua: str = "speech-disease/1.0") -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_file() and dst.stat().st_size > 0:
        if expected_md5 is None or _file_md5(dst) == expected_md5:
            return dst
        dst.unlink(missing_ok=True)

    part = dst.with_suffix(dst.suffix + ".part")
    curl_bin = shutil.which("curl.exe") or shutil.which("curl")
    if curl_bin:
        res = subprocess.run([curl_bin, "-L", "-A", ua, "--fail", "-C", "-", "-o", str(part), url])
        if res.returncode != 0:
            raise RuntimeError(f"Download failed ({res.returncode}) for {url}")
    else:
        req = urllib.request.Request(url, headers={"User-Agent": ua})
        with urllib.request.urlopen(req, timeout=60) as r, open(part, "wb") as out_f:
            shutil.copyfileobj(r, out_f, length=1024 * 1024)

    if expected_md5 and _file_md5(part) != expected_md5:
        part.unlink(missing_ok=True)
        raise RuntimeError(f"MD5 mismatch for {dst.name}")
    part.replace(dst)
    return dst


def _parse_mdvr(parts: tuple[str, ...]):
    if not parts or ".." in parts or not parts[-1].lower().endswith(".wav"):
        return None
    m = MDVR_FILE_RE.match(Path(parts[-1]).stem)
    if not m:
        return None
    pid = m.group(1).upper()
    disease, category = ("parkinsons", "neuro") if m.group(2).lower() == "pd" else ("healthy", "healthy")
    task = next(
        (MDVR_TASK_MAP[p.strip().lower().replace("_", "").replace("-", "")]
         for p in reversed(parts[:-1])
         if p.strip().lower().replace("_", "").replace("-", "") in MDVR_TASK_MAP),
        None,
    )
    return (pid, task, disease, category, f"{task}.wav") if task else None


def _parse_torgo(parts: tuple[str, ...]):
    if not parts or ".." in parts or not parts[-1].lower().endswith(".wav"):
        return None
    g_idx = next((i for i, p in enumerate(parts[:-1]) if p.strip().lower() in TORGO_GROUPS), None)
    if g_idx is None:
        return None
    disease, category = TORGO_GROUPS[parts[g_idx].strip().lower()]

    pid = mic = None
    session = ""
    for sp in parts[g_idx + 1 : -1]:
        s = sp.strip()
        m = TORGO_DIR_RE.match(s)
        if m:
            mic, pid, session = TORGO_MICS[m.group(1).lower()], m.group(2).upper(), (m.group(3) or "").upper()
            break
        if TORGO_SPK_RE.match(s):
            pid = s.upper()
        elif TORGO_SES_RE.match(s):
            session = s.upper()
        elif s.lower().removeprefix("wav_") in TORGO_MICS:
            mic = TORGO_MICS[s.lower().removeprefix("wav_")]

    if not pid or not mic:
        return None
    fname = parts[-1]
    dst_name = fname if Path(fname).stem.lower().startswith("wav_") else f"{session + '_' if session else ''}{mic}_{fname}"
    return pid, mic, disease, category, dst_name


def _save_clip(src_opener, dst: Path, min_sec: float, stats: Counter) -> bool:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists():
        tmp = dst.with_suffix(".wav.tmp")
        try:
            with src_opener() as src_f, open(tmp, "wb") as out_f:
                shutil.copyfileobj(src_f, out_f, length=256 * 1024)
            tmp.replace(dst)
        finally:
            if tmp.exists():
                tmp.unlink(missing_ok=True)
    ok, reason = validate_wav(dst, min_sec=min_sec)
    if not ok:
        dst.unlink(missing_ok=True)
        stats[f"skip_audio_{reason}"] += 1
        return False
    stats["accepted_clips"] += 1
    return True


def _collect_dataset(
    src: Path,
    parser,
    dataset: str,
    out_dir: Path,
    min_sec: float,
    flat: bool,
    max_per_patient: int | None = None,
    seed: int = 0,
) -> tuple[list[tuple[Path, str, str, str, str, str]], Counter]:
    stats: Counter = Counter()
    items = []
    if src.is_file() and src.suffix.lower() == ".zip":
        zip_path = src
    elif src.is_dir() and sorted(src.glob("*.zip")) and not any(src.rglob("*.wav")):
        zip_path = sorted(src.glob("*.zip"))[0]
    else:
        zip_path = None

    if zip_path is not None:
        with zipfile.ZipFile(zip_path) as zf:
            for info in sorted(zf.infolist(), key=lambda x: x.filename):
                if info.is_dir():
                    continue
                p = PurePosixPath(info.filename)
                parsed = None if p.is_absolute() else parser(p.parts)
                if parsed is None:
                    continue
                if info.file_size <= 44:
                    stats["skip_audio_empty_or_missing"] += 1
                    continue
                items.append(("zip", info, *parsed))
            items = _cap_items(items, max_per_patient, seed)
            recs = []
            for _, info, pid, task, disease, category, fname in items:
                dst = (out_dir / pid / fname) if flat else (out_dir / disease / pid / fname)
                if _save_clip(lambda i=info: zf.open(i), dst, min_sec, stats):
                    recs.append((dst, pid, dataset, task, disease, category))
            return recs, stats

    for wav_path in sorted(src.rglob("*.wav")):
        parsed = parser(wav_path.relative_to(src).parts)
        if parsed is not None:
            items.append(("dir", wav_path, *parsed))
    items = _cap_items(items, max_per_patient, seed)
    recs = []
    for _, wav_path, pid, task, disease, category, fname in items:
        dst = (out_dir / pid / fname) if flat else (out_dir / disease / pid / fname)
        if wav_path.resolve() == dst.resolve():
            ok, reason = validate_wav(dst, min_sec=min_sec)
            if ok:
                stats["accepted_clips"] += 1
                recs.append((dst, pid, dataset, task, disease, category))
            else:
                stats[f"skip_audio_{reason}"] += 1
        elif _save_clip(lambda p=wav_path: open(p, "rb"), dst, min_sec, stats):
            recs.append((dst, pid, dataset, task, disease, category))
    return recs, stats


def _cap_items(items: list, max_per_patient: int | None, seed: int) -> list:
    if max_per_patient is None:
        return items
    by_pid = defaultdict(list)
    for it in items:
        by_pid[it[2]].append(it)
    rng = random.Random(seed)
    out = []
    for pid in sorted(by_pid):
        grp = by_pid[pid]
        if len(grp) > max_per_patient:
            idx = sorted(rng.sample(range(len(grp)), max_per_patient))
            grp = [grp[i] for i in idx]
        out.extend(grp)
    return out


def _rel_path(p: Path) -> str:
    try:
        return p.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return Path(os.path.relpath(p.resolve(), ROOT.resolve())).as_posix()


def write_meta(meta_path: Path, records: list[tuple[Path, str, str, str, str, str]], overwrite: bool) -> tuple[int, int]:
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    rows, seen = [], set()
    if meta_path.is_file() and not overwrite:
        with open(meta_path, "r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames != META_COLS:
                raise ValueError(f"Expected {META_COLS} in {meta_path}, found {reader.fieldnames}")
            for r in reader:
                rows.append(r)
                seen.add(r["path"])
    added = 0
    for wav_path, pid, ds, task, disease, category in records:
        rel = _rel_path(wav_path)
        if rel in seen:
            continue
        seen.add(rel)
        rows.append({"path": rel, "patient_id": pid, "dataset": ds, "task_type": task, "disease": disease, "category": category})
        added += 1
    tmp = meta_path.with_suffix(".csv.tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=META_COLS)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(meta_path)
    return added, len(rows)


def _fetch_torgo(cache_dir: Path) -> tuple[Path, bool]:
    try:
        import kagglehub

        print(f"Downloading {TORGO_SLUG} via kagglehub...")
        p = Path(kagglehub.dataset_download(TORGO_SLUG))
        if p.is_dir():
            return p, False
    except Exception as e:
        print(f"kagglehub unavailable ({e}); downloading archive directly...")
    return _download(TORGO_URL, cache_dir / "torgo-audio.zip", ua="kagglehub"), True


def main() -> None:
    ap = argparse.ArgumentParser(description="Convert MDVR-KCL and TORGO into one unified output folder + data/meta.csv")
    ap.add_argument("--out-dir", default="data/raw/combined", help="Single unified output audio folder")
    ap.add_argument("--cache-dir", default="data/raw/_downloads", help="Temporary zip download folder")
    ap.add_argument("--meta", default="data/meta.csv", help="Unified meta.csv output path")
    ap.add_argument("--mdvr-source", default=None, help="Optional local MDVR-KCL zip or folder")
    ap.add_argument("--torgo-source", default=None, help="Optional local TORGO zip or folder")
    ap.add_argument("--torgo-max-per-patient", type=int, default=None, help="Optional cap on TORGO clips per speaker")
    ap.add_argument("--min-sec", type=float, default=0.1, help="Minimum audio duration in seconds")
    ap.add_argument("--flat", action="store_true", help="Put clips under <out-dir>/<patient_id>/ instead of <out-dir>/<disease>/<patient_id>/")
    ap.add_argument("--keep-archives", action="store_true", help="Keep downloaded zip archives")
    ap.add_argument("--overwrite-meta", action="store_true", help="Rebuild meta.csv instead of appending")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out_dir = Path(args.out_dir) if Path(args.out_dir).is_absolute() else ROOT / args.out_dir
    cache_dir = Path(args.cache_dir) if Path(args.cache_dir).is_absolute() else ROOT / args.cache_dir
    meta_path = Path(args.meta) if Path(args.meta).is_absolute() else ROOT / args.meta

    # 1. MDVR-KCL
    mdvr_temp = False
    if args.mdvr_source:
        mdvr_src = Path(args.mdvr_source).resolve()
    else:
        print("Downloading MDVR-KCL (~578 MB) from Zenodo 2867216...")
        mdvr_src = _download(MDVR_URL, cache_dir / "26_29_09_2017_KCL.zip", expected_md5=MDVR_MD5)
        mdvr_temp = True
    mdvr_recs, mdvr_stats = _collect_dataset(mdvr_src, _parse_mdvr, "mdvr_kcl", out_dir, args.min_sec, args.flat)
    if mdvr_temp and not args.keep_archives:
        mdvr_src.unlink(missing_ok=True)
    print(f"MDVR-KCL: accepted={mdvr_stats['accepted_clips']} (skipped={sum(v for k, v in mdvr_stats.items() if k.startswith('skip_'))})")

    # 2. TORGO
    torgo_temp = False
    if args.torgo_source:
        torgo_src = Path(args.torgo_source).resolve()
    else:
        torgo_src, torgo_temp = _fetch_torgo(cache_dir)
    torgo_recs, torgo_stats = _collect_dataset(
        torgo_src, _parse_torgo, "torgo", out_dir, args.min_sec, args.flat, args.torgo_max_per_patient, args.seed
    )
    if torgo_temp and not args.keep_archives:
        torgo_src.unlink(missing_ok=True)
    print(f"TORGO:    accepted={torgo_stats['accepted_clips']} (skipped={sum(v for k, v in torgo_stats.items() if k.startswith('skip_'))})")

    added, total = write_meta(meta_path, mdvr_recs + torgo_recs, overwrite=args.overwrite_meta)
    print(f"\nSaved to {_rel_path(out_dir)}/  |  {_rel_path(meta_path)} (+{added}, total={total})")

    by_bucket = defaultdict(lambda: [set(), 0])
    with open(meta_path, "r", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            k = (r["category"], r["disease"], r["dataset"])
            by_bucket[k][0].add(r["patient_id"])
            by_bucket[k][1] += 1
    for (cat, dis, ds), (pids, cnt) in sorted(by_bucket.items()):
        print(f"  {cat:10s} | {dis:12s} | {ds:10s} | patients={len(pids):3d} | clips={cnt}")


if __name__ == "__main__":
    main()
