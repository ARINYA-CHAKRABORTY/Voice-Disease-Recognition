"""Local B2B recording collection and disease-head training UI.

Run from the repository root:
    python b2b/app.py

Uploads are stored under b2b/data and trained model checkpoints under
b2b/checkpoints.  The server binds to loopback by default so that it does not
accidentally expose sensitive study data on a network.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import subprocess
import sys
import threading
import uuid
from collections import defaultdict
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import librosa

ROOT = Path(__file__).resolve().parent.parent
B2B = Path(__file__).resolve().parent
DATA = B2B / "data"
AUDIO = DATA / "audio"
LEGACY_META = DATA / "metadata.csv"
META = DATA / "metadata.json"
UI = B2B / "ui" / "index.html"
MANIFESTS = B2B / "manifests"
MAX_UPLOAD_BYTES = 25 * 1024 * 1024
MIN_RECORDINGS = 500
MIN_DISEASES_PER_LABEL = 3
SAFE_AUDIO_SUFFIXES = {".wav", ".mp3", ".flac", ".m4a", ".mp4", ".aac", ".ogg", ".webm"}
MODALITIES = {"speech", "respiratory", "heart_sound"}
TASKS = {
    "speech": {"read_passage", "sustained_vowel", "counting"},
    "respiratory": {"cough", "breathing"},
    "heart_sound": {"pcg_stethoscope"},
}
SEX_VALUES = {"male", "female", "kinner"}
DIAGNOSIS_VALUES = {"clinician_confirmed", "self_reported", "healthy_control"}
# The first six columns intentionally match the metadata schema expected by
# src/extract.py and src/train2.py. Extra columns are retained for collection
# quality checks but are ignored by those existing scripts.
CSV_FIELDS = [
    "path", "patient_id", "dataset", "task_type", "disease", "category",
    "record_id", "uploaded_at", "age", "sex_assigned_at_birth", "recording_modality",
    "device_type", "language", "diagnosis_status", "consent",
]

_data_lock = threading.Lock()
_job_lock = threading.Lock()
_job: dict = {"status": "idle", "disease": None, "log": "", "started_at": None, "finished_at": None}
_REPO_CATALOG_CACHE: dict[str, dict[str, list[str]]] = {}


def load_repo_catalog() -> dict[str, list[str]]:
    """Return existing project labels -> sorted diseases from data/meta.csv (or fallback)."""
    root_key = str(ROOT.resolve())
    if root_key in _REPO_CATALOG_CACHE:
        return _REPO_CATALOG_CACHE[root_key]
    catalog: dict[str, set[str]] = defaultdict(set)
    main_meta = ROOT / "data" / "meta.csv"
    if main_meta.is_file():
        try:
            with main_meta.open(newline="", encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    dis = (r.get("disease") or "").strip().lower()
                    cat = (r.get("category") or "").strip().lower()
                    if dis and cat and dis != "healthy" and cat != "healthy":
                        catalog[cat].add(dis)
        except Exception:
            pass
    if not catalog:
        # Fallback to trained results JSON if meta.csv is absent.
        res_dir = ROOT / "results"
        if res_dir.is_dir():
            for p in res_dir.glob("*.json"):
                if p.stem != "stage1":
                    catalog.setdefault("existing", set()).add(p.stem)
    out = {k: sorted(v) for k, v in sorted(catalog.items())}
    _REPO_CATALOG_CACHE[root_key] = out
    return out


def normalize_label(value: str, field_name: str = "Disease name") -> str:
    """Make a predictable, safe label for a disease directory, label group, or checkpoint."""
    label = re.sub(r"[^a-z0-9]+", "_", value.strip().lower()).strip("_")
    if not label or len(label) > 64:
        raise ValueError(f"{field_name} must contain 1–64 letters or numbers.")
    return label


def setup_storage() -> None:
    AUDIO.mkdir(parents=True, exist_ok=True)
    (B2B / "checkpoints").mkdir(exist_ok=True)
    (B2B / "results").mkdir(exist_ok=True)
    if not META.exists():
        # Preserve an earlier B2B CSV if one exists, then make JSON the
        # authoritative store. New installations simply begin with no records.
        legacy_rows = []
        if LEGACY_META.exists():
            with LEGACY_META.open(newline="", encoding="utf-8") as f:
                legacy_rows = list(csv.DictReader(f))
        _write_rows_unlocked(legacy_rows)


def _write_rows_unlocked(rows: list[dict]) -> None:
    """Atomically replace the JSON record store. Caller owns _data_lock."""
    payload = {"schema_version": 1, "records": rows}
    tmp = META.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(META)


def _read_rows_unlocked() -> list[dict]:
    try:
        payload = json.loads(META.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError("B2B metadata.json is not valid JSON.") from exc
    # Accept a top-level list too, so a hand-created JSON data file remains usable.
    rows = payload.get("records", []) if isinstance(payload, dict) else payload
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        raise ValueError("B2B metadata.json must contain a 'records' array.")
    return rows


def read_rows() -> list[dict]:
    setup_storage()
    with _data_lock:
        return _read_rows_unlocked()


def summary() -> dict:
    rows = read_rows()
    by_disease: dict[str, list[dict]] = defaultdict(list)
    by_label: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        by_disease[row["disease"]].append(row)
        if row["disease"] != "healthy":
            by_label[row["category"]].add(row["disease"])

    diseases = []
    for disease, positive in by_disease.items():
        if disease == "healthy":
            continue
        label = positive[0]["category"]
        label_count = len(by_label[label])
        rec_ready = len(positive) >= MIN_RECORDINGS
        lbl_ready = label_count >= MIN_DISEASES_PER_LABEL
        pairs = sorted({f"{r['recording_modality']} / {r['task_type']}" for r in positive})
        diseases.append({
            "disease": disease,
            "label": label,
            "category": label,
            "recordings": len(positive),
            "participants": len({r["patient_id"] for r in positive}),
            "pairs": pairs,
            "label_disease_count": label_count,
            "recordings_ready": rec_ready,
            "label_ready": lbl_ready,
            "ready": rec_ready and lbl_ready,
        })

    # Sort diseases by label first, then disease name.
    diseases.sort(key=lambda d: (d["label"], d["disease"]))

    labels = [
        {
            "label": lbl,
            "diseases": sorted(ds_set),
            "disease_count": len(ds_set),
            "ready": len(ds_set) >= MIN_DISEASES_PER_LABEL,
        }
        for lbl, ds_set in sorted(by_label.items())
    ]

    merged: dict[str, set[str]] = defaultdict(set)
    for lbl, ds_list in load_repo_catalog().items():
        merged[lbl].update(ds_list)
    for lbl, ds_set in by_label.items():
        merged[lbl].update(ds_set)

    selectable_labels = [
        {
            "label": lbl,
            "diseases": sorted(ds_set),
            "b2b_disease_count": len(by_label.get(lbl, set())),
            "b2b_recordings_by_disease": {
                d: len(by_disease[d]) for d in sorted(ds_set) if d in by_disease
            },
        }
        for lbl, ds_set in sorted(merged.items())
    ]

    with _job_lock:
        job = _job.copy()
    return {
        "minimum_recordings": MIN_RECORDINGS,
        "minimum_diseases_per_label": MIN_DISEASES_PER_LABEL,
        "total_recordings": len(rows),
        "healthy_recordings": len(by_disease.get("healthy", [])),
        "labels": labels,
        "selectable_labels": selectable_labels,
        "diseases": diseases,
        "job": job,
    }


def header(request: BaseHTTPRequestHandler, name: str) -> str:
    return str(request.headers.get(name, "")).strip()


def validate_upload(request: BaseHTTPRequestHandler) -> dict:
    category = normalize_label(header(request, "X-Category"), "Label")
    disease = normalize_label(header(request, "X-Disease"), "Disease name")
    patient_id = header(request, "X-Participant-Id")
    if not re.fullmatch(r"[A-Za-z0-9_-]{3,64}", patient_id):
        raise ValueError("Participant code must be 3–64 letters, numbers, hyphens, or underscores.")
    try:
        age = int(header(request, "X-Age"))
    except ValueError as exc:
        raise ValueError("Age must be a whole number.") from exc
    if not 18 <= age <= 120:
        raise ValueError("Age must be between 18 and 120.")

    sex = header(request, "X-Sex").lower()
    modality = header(request, "X-Modality")
    task = header(request, "X-Task")
    diagnosis = header(request, "X-Diagnosis-Status")
    device = header(request, "X-Device-Type")
    language = header(request, "X-Language")
    consent = header(request, "X-Research-Consent").lower()
    if sex not in SEX_VALUES:
        raise ValueError("Select gender: Male, Female, or Kinner.")
    if modality not in MODALITIES or task not in TASKS.get(modality, set()):
        raise ValueError("Choose a valid recording modality and task.")
    if disease == "healthy" or category == "healthy":
        if disease != "healthy" or category != "healthy":
            raise ValueError("Healthy control uploads must use 'healthy' for both label and disease.")
    if diagnosis not in DIAGNOSIS_VALUES:
        raise ValueError("Choose diagnosis status.")
    if disease == "healthy" and diagnosis != "healthy_control":
        raise ValueError("Healthy uploads must use the healthy-control diagnosis status.")
    if disease != "healthy" and diagnosis == "healthy_control":
        raise ValueError("A condition upload cannot use healthy-control diagnosis status.")
    if not device or len(device) > 80 or not language or len(language) > 80:
        raise ValueError("Device type and language are required (maximum 80 characters each).")
    if consent != "yes":
        raise ValueError("Explicit research consent is required before uploading.")
    # Keep a disease bound to one label group and recording modality so training
    # data stays consistent.
    existing = read_rows()
    prior = [r for r in existing if r["disease"] == disease]
    if prior and prior[0]["category"] != category:
        raise ValueError(f"'{disease}' is already registered under label '{prior[0]['category']}', not '{category}'.")
    if disease != "healthy":
        prior_modalities = {r["recording_modality"] for r in prior}
        if prior_modalities and modality not in prior_modalities:
            raise ValueError(
                f"'{disease}' already uses {next(iter(prior_modalities))} recordings. "
                "Use one modality per disease head."
            )
    return {
        "disease": disease,
        "patient_id": patient_id,
        "dataset": "b2b",
        "category": category,
        "age": age,
        "sex_assigned_at_birth": sex,
        "recording_modality": modality,
        "task_type": task,
        "device_type": device,
        "language": language,
        "diagnosis_status": diagnosis,
        "consent": "yes",
    }


def write_training_manifest(disease: str, rows: list[dict], category: str) -> tuple[Path, str]:
    """Create a compatible, disease-specific view for the existing scripts.

    This is data maintenance only: the selected CSV still has the exact schema
    expected by src/extract.py and src/train2.py. It keeps one disease modality
    and only tasks represented in that disease, avoiding unrelated uploads from
    becoming accidental negatives.
    """
    positives = [r for r in rows if r["disease"] == disease]
    modalities = {r["recording_modality"] for r in positives}
    if len(modalities) != 1:
        raise ValueError("A disease needs exactly one recording modality before it can be trained.")
    modality = next(iter(modalities))
    tasks = {r["task_type"] for r in positives}
    selected = [
        r for r in rows
        if r["recording_modality"] == modality
        and r["task_type"] in tasks
        and (r["disease"] == disease or r["disease"] == "healthy" or r["category"] == category)
    ]
    if not any(r["disease"] != disease for r in selected):
        raise ValueError(
            "No comparable negative examples found. Add healthy controls or another condition in the same category "
            "with the same recording modality and task."
        )
    signature = hashlib.sha256("\n".join(r["record_id"] for r in selected).encode("utf-8")).hexdigest()[:10]
    MANIFESTS.mkdir(exist_ok=True)
    manifest = MANIFESTS / f"{disease}-{signature}.csv"
    if not manifest.exists():
        with manifest.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
            writer.writeheader()
            writer.writerows(selected)
    return manifest, f"b2b_{disease}_{signature}"


def start_training(disease: str) -> dict:
    disease = normalize_label(disease)
    state = summary()
    row = next((d for d in state["diseases"] if d["disease"] == disease), None)
    if row is None:
        raise ValueError(f"No recordings found for '{disease}'.")
    if not row["label_ready"]:
        raise ValueError(
            f"Label '{row['label']}' currently has {row['label_disease_count']} disease(s); "
            f"at least {MIN_DISEASES_PER_LABEL} diseases under the same label must exist before training."
        )
    if not row["recordings_ready"]:
        raise ValueError(f"'{disease}' needs {MIN_RECORDINGS} recordings; it currently has {row['recordings']}.")
    rows = read_rows()
    manifest, feature_name = write_training_manifest(disease, rows, row["category"])

    with _job_lock:
        if _job["status"] == "running":
            raise ValueError(f"Training is already running for '{_job['disease']}'.")
        _job.update({
            "status": "running", "disease": disease,
            "log": "Preparing the B2B dataset, then calling src/extract.py and src/train2.py…",
            "started_at": datetime.now(timezone.utc).isoformat(), "finished_at": None,
        })

    def runner() -> None:
        # Reuse the existing project pipeline. This only changes its input
        # metadata and output directories; it does not duplicate training code.
        extract_command = [
            sys.executable, str(ROOT / "src" / "extract.py"),
            "--meta", str(manifest), "--name", feature_name,
        ]
        train_command = [
            sys.executable, str(ROOT / "src" / "train2.py"), disease,
            "--meta", str(manifest), "--feats", feature_name,
            "--checkpoint-dir", str(B2B / "checkpoints"),
            "--results-dir", str(B2B / "results"),
        ]
        try:
            extracted = subprocess.run(extract_command, cwd=ROOT, text=True, capture_output=True, check=False)
            if extracted.returncode:
                completed = extracted
                log = "Feature extraction failed:\n" + (extracted.stdout + "\n" + extracted.stderr).strip()
            else:
                completed = subprocess.run(train_command, cwd=ROOT, text=True, capture_output=True, check=False)
                log = "Feature extraction:\n" + extracted.stdout.strip()
                log += "\n\nTraining:\n" + (completed.stdout + "\n" + completed.stderr).strip()
            with _job_lock:
                _job["status"] = "completed" if completed.returncode == 0 else "failed"
                _job["log"] = log[-12000:] or "Training process returned no output."
                _job["finished_at"] = datetime.now(timezone.utc).isoformat()
        except Exception as exc:  # surface unexpected launcher failures in the UI
            with _job_lock:
                _job["status"] = "failed"
                _job["log"] = f"Could not start training: {exc}"
                _job["finished_at"] = datetime.now(timezone.utc).isoformat()

    threading.Thread(target=runner, daemon=True, name=f"train-{disease}").start()
    return {"message": f"Training started for {disease}."}


def make_handler() -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def send_json(self, code: int, payload: dict) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            path = urlparse(self.path).path
            if path in {"/", "/index.html"}:
                raw = UI.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(raw)
                return
            if path == "/api/status":
                self.send_json(HTTPStatus.OK, summary())
                return
            self.send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

        def do_POST(self) -> None:
            path = urlparse(self.path).path
            try:
                if path == "/api/recordings":
                    self.upload_recording()
                    return
                if path == "/api/train":
                    length = int(self.headers.get("Content-Length", "0"))
                    if length <= 0 or length > 4096:
                        raise ValueError("Invalid training request.")
                    body = json.loads(self.rfile.read(length).decode("utf-8"))
                    self.send_json(HTTPStatus.ACCEPTED, start_training(str(body.get("disease", ""))))
                    return
                self.send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
            except ValueError as exc:
                self.send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            except Exception as exc:
                self.send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"Server error: {exc}"})

        def upload_recording(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > MAX_UPLOAD_BYTES:
                raise ValueError("Recording must be between 1 byte and 25 MB.")
            row = validate_upload(self)
            original = Path(header(self, "X-Filename") or "recording.wav")
            suffix = original.suffix.lower()
            if suffix not in SAFE_AUDIO_SUFFIXES:
                raise ValueError("Supported audio formats: WAV, MP3, FLAC, M4A, OGG, WebM.")

            record_id = uuid.uuid4().hex
            output_dir = AUDIO / row["disease"]
            output_dir.mkdir(parents=True, exist_ok=True)
            output = output_dir / f"{record_id}{suffix}"
            data = self.rfile.read(length)
            output.write_bytes(data)
            try:
                audio, sr = librosa.load(str(output), sr=None, mono=True, duration=1.0)
                if sr is None or len(audio) < max(1, int(sr * 0.2)):
                    raise ValueError("Recording is shorter than 0.2 seconds.")
            except Exception as exc:
                output.unlink(missing_ok=True)
                hint = (
                    " (Browser upload converts .m4a/.aac/.webm to WAV automatically; "
                    "refresh the page or install ffmpeg for direct server-side .m4a decoding.)"
                    if suffix in {".m4a", ".mp4", ".aac", ".webm"}
                    else ""
                )
                raise ValueError(f"Audio could not be decoded: {exc}{hint}") from exc

            row.update({
                "record_id": record_id,
                "path": output.relative_to(ROOT).as_posix(),
                "uploaded_at": datetime.now(timezone.utc).isoformat(),
            })
            with _data_lock:
                records = _read_rows_unlocked()
                records.append(row)
                _write_rows_unlocked(records)
            self.send_json(HTTPStatus.CREATED, {"message": "Recording saved.", "record_id": record_id, "status": summary()})

        def log_message(self, fmt: str, *args: object) -> None:
            print(f"[b2b] {self.address_string()} - {fmt % args}", flush=True)

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description="Run local B2B voice-dataset collection UI")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8090)
    args = parser.parse_args()
    if args.host not in {"127.0.0.1", "localhost", "::1"}:
        raise SystemExit("For privacy this collector only allows a loopback host.")
    setup_storage()
    server = ThreadingHTTPServer((args.host, args.port), make_handler())
    print(f"B2B collector ready at http://{args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.server_close()


if __name__ == "__main__":
    main()
