"""
prepare_new_datasets.py - Extract, validate, and append the 4 DATASETS.md datasets
(Androids-Corpus, BMD-HS, UCLASS R1+R2, Mendeley Chronic Bronchitis & Emphysema)
into data/raw/new/ and data/meta.csv (preserving existing rows at the top).
"""
import argparse
import csv
import hashlib
import re
import shutil
import zipfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

import pandas as pd

from prepare_data import META_COLS, validate_wav, write_meta

ROOT = Path(__file__).resolve().parent.parent

ANDROIDS_FILE_RE = re.compile(r"^(\d+)_([PC])([MF])(\d+|X)_([^_./]+)", re.IGNORECASE)
UCLASS_FILE_RE = re.compile(r"^([FM])_(\d+)_", re.IGNORECASE)


def _save_stream(opener, dst: Path, min_sec: float, stats: Counter, key: str) -> bool:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists():
        tmp = dst.with_suffix(".wav.tmp")
        try:
            with opener() as src_f, open(tmp, "wb") as out_f:
                shutil.copyfileobj(src_f, out_f, length=256 * 1024)
            tmp.replace(dst)
        finally:
            if tmp.exists():
                tmp.unlink(missing_ok=True)
    ok, reason = validate_wav(dst, min_sec=min_sec)
    if not ok:
        dst.unlink(missing_ok=True)
        stats[f"{key}_skip_{reason}"] += 1
        return False
    stats[f"{key}_accepted"] += 1
    return True


def collect_androids(zip_path: Path, out_dir: Path, min_sec: float, stats: Counter):
    records = []
    with zipfile.ZipFile(zip_path) as zf:
        for info in sorted(zf.infolist(), key=lambda x: x.filename):
            if info.is_dir():
                continue
            p = PurePosixPath(info.filename)
            if p.parts[0] == "__MACOSX" or p.name.startswith("._") or not p.name.lower().endswith(".wav"):
                continue
            m = ANDROIDS_FILE_RE.match(p.stem)
            if not m:
                continue
            nn, grp = m.group(1), m.group(2).upper()
            pid = f"{nn}_{grp}"
            disease, category = ("depression", "neuro") if grp == "P" else ("healthy", "healthy")

            if "Reading-Task" in p.parts:
                task = "reading"
            elif "audio_clip" in p.parts:
                task = "interview_clip"
            elif "Interview-Task" in p.parts:
                task = "interview"
            else:
                continue

            dst = out_dir / "androids" / disease / pid / f"{task}_{p.name}"
            if _save_stream(lambda i=info: zf.open(i), dst, min_sec, stats, "androids"):
                records.append((dst, pid, "androids", task, disease, category))
    return records


def collect_bmd_hs(repo_dir: Path, out_dir: Path, min_sec: float, stats: Counter):
    records = []
    df = pd.read_csv(repo_dir / "train.csv").dropna(subset=["N"])
    train_dir = repo_dir / "train"
    single_map = {
        "AS": "aortic_stenosis",
        "AR": "aortic_regurgitation",
        "MR": "mitral_regurgitation",
        "MS": "mitral_stenosis",
    }
    rec_cols = [f"recording_{i}" for i in range(1, 9)]

    for _, row in df.iterrows():
        pid = str(row["patient_id"]).strip()
        if int(row["N"]) == 1:
            disease, category = "healthy", "healthy"
        else:
            pos = [c for c in ["AS", "AR", "MR", "MS"] if int(row[c]) == 1]
            if not pos:
                continue
            disease = "multi_valvular" if len(pos) > 1 else single_map[pos[0]]
            category = "cardiac"

        for col in rec_cols:
            stem = str(row[col]).strip()
            src = train_dir / f"{stem}.wav"
            if not src.is_file():
                stats["bmd_hs_skip_missing"] += 1
                continue
            parts = stem.split("_")
            task = "_".join(parts[2:]) if len(parts) >= 4 else "pcg"
            dst = out_dir / "bmd_hs" / disease / pid / f"{stem}.wav"
            if _save_stream(lambda s=src: open(s, "rb"), dst, min_sec, stats, "bmd_hs"):
                records.append((dst, pid, "bmd_hs", task, disease, category))
    return records


def collect_uclass(dl_dir: Path, out_dir: Path, min_sec: float, stats: Counter):
    records = []
    seen_md5 = set()
    zips = [
        ("UCLASS_R1_AllAudioWav.zip", "r1_monologue"),
        ("UCLASS_R2_Mono.zip", "r2_monologue"),
        ("UCLASS_R2_Read.zip", "r2_reading"),
        ("UCLASS_R2_Conv.zip", "r2_conversation"),
    ]
    for zname, task in zips:
        zp = dl_dir / zname
        with zipfile.ZipFile(zp) as zf:
            for info in sorted(zf.infolist(), key=lambda x: x.filename):
                if info.is_dir() or not info.filename.lower().endswith(".wav"):
                    continue
                p = PurePosixPath(info.filename)
                m = UCLASS_FILE_RE.match(p.stem)
                if not m:
                    continue
                pid = f"{m.group(1).upper()}_{m.group(2)}"
                raw = zf.read(info)
                md5 = hashlib.md5(raw).hexdigest()
                if md5 in seen_md5:
                    stats["uclass_skip_duplicate"] += 1
                    continue
                seen_md5.add(md5)

                dst = out_dir / "uclass" / "stuttering" / pid / f"{task}_{p.name}"
                dst.parent.mkdir(parents=True, exist_ok=True)
                if not dst.exists():
                    dst.write_bytes(raw)
                ok, reason = validate_wav(dst, min_sec=min_sec)
                if not ok:
                    dst.unlink(missing_ok=True)
                    stats[f"uclass_skip_{reason}"] += 1
                    continue
                stats["uclass_accepted"] += 1
                records.append((dst, pid, "uclass", task, "stuttering", "neuro"))
    return records


def collect_mendeley(dl_dir: Path, out_dir: Path, min_sec: float, stats: Counter):
    records = []
    sources = [
        ("Mendeley_ChronicBronchitis.bin", "chronic_bronchitis"),
        ("Mendeley_Emphysema.bin", "emphysema"),
    ]
    for zname, disease in sources:
        with zipfile.ZipFile(dl_dir / zname) as zf:
            for info in sorted(zf.infolist(), key=lambda x: x.filename):
                if info.is_dir() or not info.filename.lower().endswith(".wav"):
                    continue
                p = PurePosixPath(info.filename)
                pid = p.stem
                dst = out_dir / "mendeley_resp" / disease / pid / p.name
                if _save_stream(lambda i=info, z=zf: z.open(i), dst, min_sec, stats, "mendeley_resp"):
                    records.append((dst, pid, "mendeley_resp", "respiratory_sound", disease, "respiratory"))
    return records


def main() -> None:
    ap = argparse.ArgumentParser(description="Prepare Androids, BMD-HS, UCLASS, and Mendeley datasets")
    ap.add_argument("--dl-dir", default="data/raw/_new_downloads")
    ap.add_argument("--out-dir", default="data/raw/new")
    ap.add_argument("--meta", default="data/meta.csv")
    ap.add_argument("--min-sec", type=float, default=0.1)
    args = ap.parse_args()

    dl_dir = ROOT / args.dl_dir
    out_dir = ROOT / args.out_dir
    meta_path = ROOT / args.meta
    stats: Counter = Counter()

    records = []
    records.extend(collect_androids(dl_dir / "Androids-Corpus.zip", out_dir, args.min_sec, stats))
    records.extend(collect_bmd_hs(dl_dir / "BMD-HS-Dataset", out_dir, args.min_sec, stats))
    records.extend(collect_uclass(dl_dir, out_dir, args.min_sec, stats))
    records.extend(collect_mendeley(dl_dir, out_dir, args.min_sec, stats))

    added, total = write_meta(meta_path, records, overwrite=False)
    print("Stats:", dict(sorted(stats.items())))
    print(f"Appended +{added} rows to data/meta.csv (total={total})\n")

    by_bucket = defaultdict(lambda: [set(), 0])
    with open(meta_path, "r", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            k = (r["category"], r["disease"], r["dataset"])
            by_bucket[k][0].add(r["patient_id"])
            by_bucket[k][1] += 1
    for (cat, dis, ds), (pids, cnt) in sorted(by_bucket.items()):
        print(f"  {cat:12s} | {dis:22s} | {ds:14s} | patients={len(pids):4d} | clips={cnt}")


if __name__ == "__main__":
    main()
