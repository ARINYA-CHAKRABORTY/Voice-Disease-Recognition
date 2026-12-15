"""
app.py - VoiceMed web UI and inference server for speech-disease.

Matches the Android VoiceMed app workflow (mode separation, audio quality gate,
optional head calibration, symptom red-flag triage, and Gemini AI summary/TTS).

Usage:
    python app.py
    python app.py --host 0.0.0.0 --port 8000
"""
import argparse
import hashlib
import json
import math
import sys
import tempfile
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import librosa
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from ai_voice import (
    explain_with_gemini,
    get_gemini_key,
    load_env_file,
    speak_with_gemini,
)
from biomarkers import DISEASE_INFO, build_triage_summary, extract_biomarkers
from extract import SR, encode, load_encoder
from infer import evidence, load_head, score

load_env_file(ROOT / ".env")

VOICE_TASKS = {
    "parkinsons",
    "dysarthria",
    "depression",
    "stuttering",
    "covid19",
    "asthma",
    "cld",
    "pneumonia",
    "chronic_bronchitis",
    "emphysema",
}
CARDIAC_TASKS = {
    "aortic_stenosis",
    "aortic_regurgitation",
    "mitral_regurgitation",
    "mitral_stenosis",
    "multi_valvular",
}
MODE_TASKS = {"voice": VOICE_TASKS, "cardiac": CARDIAC_TASKS}
RED_FLAGS = ["chest_pain", "shortness_of_breath", "sudden_slurring"]

SAMPLE_PATHS = {
    "healthy": ("Healthy Control", "voice", "data/raw/combined/healthy/ID00/read_text.wav"),
    "parkinsons": ("Parkinson's Sample", "voice", "data/raw/combined/parkinsons/ID02/read_text.wav"),
    "dysarthria": ("Dysarthria Sample", "voice", "data/raw/combined/dysarthria/F01/wav_arrayMic_F01_0001.wav"),
    "depression": ("Depression Sample", "voice", "data/raw/new/androids/depression/01_P/interview_01_PM58_2.wav"),
    "stuttering": ("Stuttering Sample", "voice", "data/raw/new/uclass/stuttering/F_0050/r1_monologue_F_0050_10y9m_1.wav"),
    "covid19": ("COVID-19 Sample", "voice", "data/raw/coswara/hte8VptUoGVFEqvHpbh5brgfcNP2/counting-normal.wav"),
    "asthma": ("Asthma Sample", "voice", "data/raw/coswara/mFQ65xqfxpXiS6vwK1HKwq7j8o62/breathing-deep.wav"),
    "cld": ("CLD Sample", "voice", "data/raw/coswara/y71bldtMZsh4Qemwyr86rXevPcH2/counting-normal.wav"),
    "pneumonia": ("Pneumonia Sample", "voice", "data/raw/coswara/QKnsqWkOf6Tv9O1kze0qEHpvI2T2/counting-normal.wav"),
    "chronic_bronchitis": ("Chronic Bronchitis", "voice", "data/raw/new/mendeley_resp/chronic_bronchitis/NE_109/NE_109.wav"),
    "emphysema": ("Emphysema Sample", "voice", "data/raw/new/mendeley_resp/emphysema/NE_1/NE_1.wav"),
    "aortic_stenosis": ("Aortic Stenosis (Heart)", "cardiac", "data/raw/new/bmd_hs/aortic_stenosis/patient_005/AS_005_sup_Mit.wav"),
    "aortic_regurgitation": ("Aortic Regurgitation (Heart)", "cardiac", "data/raw/new/bmd_hs/aortic_regurgitation/patient_016/AR_016_sup_Mit.wav"),
    "mitral_regurgitation": ("Mitral Regurgitation (Heart)", "cardiac", "data/raw/new/bmd_hs/mitral_regurgitation/patient_002/MR_002_sup_Mit.wav"),
    "mitral_stenosis": ("Mitral Stenosis (Heart)", "cardiac", "data/raw/new/bmd_hs/mitral_stenosis/patient_006/MS_006_sup_Mit.wav"),
    "multi_valvular": ("Multi-Valvular (Heart)", "cardiac", "data/raw/new/bmd_hs/multi_valvular/patient_001/MD_001_sup_Mit.wav"),
}

MAX_UPLOAD_BYTES = 25 * 1024 * 1024
MIN_HARD_SEC = 1.0
MIN_RECOMMENDED_SEC = 5.0
CLIP_PEAK = 0.99
DISCLAIMER = (
    "Research screening aid — not a medical diagnosis. "
    "Models currently report internal validation AUC only (external_auc is null)."
)


def check_audio_quality(wav: np.ndarray, sr: int = SR, mode: str = "voice") -> dict:
    """Duration / loudness / clipping / noise-floor gate matching the VoiceMed Android app."""
    quiet_limit = -45.0 if mode == "voice" else -40.0
    noise_limit = -35.0 if mode == "voice" else -20.0
    snr_min = 8.0 if mode == "voice" else 5.0

    duration = float(len(wav) / sr) if sr else 0.0
    peak = float(np.max(np.abs(wav))) if len(wav) else 0.0
    rms = librosa.feature.rms(y=wav, frame_length=1024, hop_length=256)[0] if len(wav) else np.zeros(1)
    frame_db = 20.0 * np.log10(np.maximum(rms, 1e-8))
    clip_ratio = float(np.mean(np.abs(wav) >= CLIP_PEAK)) if len(wav) else 0.0

    loud_db = float(np.percentile(frame_db, 95))
    quiet = np.sort(frame_db)[: max(1, int(len(frame_db) * 0.10))]
    noise_db = float(np.mean(quiet))
    snr_db = float(loud_db - noise_db)

    issues, advice = [], []
    if duration < MIN_HARD_SEC:
        issues.append("duration_too_short")
        advice.append("Record at least 5 seconds. The full guided take is 30 seconds.")
    elif duration < MIN_RECOMMENDED_SEC:
        issues.append("duration_short")
        advice.append("Aim for 10 to 30 seconds of steady sound for a stable estimate.")

    if peak < 1e-4:
        issues.append("silent")
        advice.append("No sound was detected. Check the microphone and try again.")
    elif loud_db < quiet_limit:
        issues.append("too_quiet")
        advice.append("The recording is very quiet. Move closer or speak louder.")

    if clip_ratio > 0.002:
        issues.append("clipped")
        advice.append("The sound is too loud and distorted. Move a little further away.")
    elif peak >= CLIP_PEAK:
        issues.append("peak_near_full_scale")
        advice.append("The level is at the maximum. Lower input gain if the sound distorts.")

    if noise_db > noise_limit:
        issues.append("noisy_background")
        advice.append("Background noise is high. Move to a quiet room.")
    elif snr_db < snr_min:
        issues.append("low_snr")
        advice.append("The signal is weak against background noise. Move to a quiet room.")

    blocking = any(i in issues for i in ("duration_too_short", "silent", "too_quiet", "clipped"))
    return {
        "passed": not blocking,
        "duration_sec": round(duration, 2),
        "peak": round(min(peak, 1.0), 4),
        "loudness_db": round(loud_db, 1),
        "noise_floor_db": round(noise_db, 1),
        "snr_db": round(snr_db, 1),
        "clipping_ratio": round(clip_ratio, 5),
        "issues": issues,
        "advice": advice or ["Audio quality is good."],
    }


def _quality_triage(quality: dict) -> dict:
    return {
        "level": "retake",
        "headline": "Recording quality is not good enough to score",
        "action": " ".join(quality["advice"]),
        "top_condition": None,
        "top_score": 0.0,
        "observations": [f"Detected issues: {', '.join(quality['issues'])}"],
        "disclaimer": DISCLAIMER,
    }


def apply_symptoms(triage: dict, symptoms: dict) -> dict:
    """Red-flag symptoms always escalate, even when every model score is low."""
    fired = [k for k in RED_FLAGS if symptoms.get(k)]
    triage = dict(triage)
    triage["red_flags"] = fired
    if fired:
        triage["level"] = "urgent"
        triage["headline"] = "Urgent red-flag symptom reported"
        triage["action"] = (
            "You reported a red-flag symptom. Do not wait for a screening result. "
            "Contact emergency services or go to the nearest urgent-care clinic now."
        )
        return triage

    if symptoms.get("fever") or symptoms.get("persistent_cough"):
        notes = []
        if symptoms.get("fever"):
            notes.append("fever")
        if symptoms.get("persistent_cough"):
            notes.append("persistent cough")
        triage["observations"] = list(triage.get("observations") or []) + [
            f"You reported {', '.join(notes)}. Mention this to a clinician."
        ]
        if triage.get("level") == "low":
            triage["level"] = "moderate"
            triage["headline"] = "Symptoms reported"
            triage["action"] = (
                "Symptoms matter even when model scores are low. "
                "Re-test in 2 days, and see a doctor if symptoms get worse or last more than a week."
            )
    return triage


class ModelBundle:
    """Holds the frozen WavLM encoder, trained heads, and optional Platt calibration."""

    def __init__(self) -> None:
        ck_dir = ROOT / "checkpoints"
        s1_path = ck_dir / "stage1.pt"
        s2_paths = sorted((ck_dir / "stage2").glob("*.pt"))
        if not s1_path.exists() and not s2_paths:
            raise RuntimeError("No trained checkpoints found in checkpoints/.")

        self.s1 = load_head(s1_path) if s1_path.exists() else None
        self.s2 = [load_head(p) for p in s2_paths]
        cfg = (self.s1[1] if self.s1 else self.s2[0][1])["encoder"] or {}
        self.model_name = cfg.get("model", "microsoft/wavlm-base-plus")
        self.layers = cfg.get("layers", [6, 9, 12])
        self.pool = cfg.get("pool", 1)
        self.max_sec = float(cfg.get("max_sec", 30.0))
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.fe, self.enc = load_encoder(self.model_name, self.device)
        self.stage1_cal, self.stage2_cal, self.calibrated = self._load_optional_calibration(ck_dir, s1_path, s2_paths)
        self.lock = threading.Lock()

    def _load_optional_calibration(self, ck_dir: Path, s1_path: Path, s2_paths: list[Path]):
        """Load verified Platt calibration from sibling unscripted voice app if checkpoints match."""
        app_dir = ROOT.parent / "unscripted voice app" / "model"
        heads_file = app_dir / "heads.json"
        verified_file = app_dir / "verified.json"
        if not heads_file.is_file() or not verified_file.is_file():
            return {}, {}, False
        try:
            verified = json.loads(verified_file.read_text(encoding="utf-8"))
            for p in [*([s1_path] if s1_path.is_file() else []), *s2_paths, heads_file]:
                key = "metadata" if p.suffix == ".json" else p.relative_to(ck_dir).as_posix()
                with p.open("rb") as fh:
                    if hashlib.file_digest(fh, "sha256").hexdigest() != verified.get(key):
                        return {}, {}, False
            data = json.loads(heads_file.read_text(encoding="utf-8"))
            s1_cal = data.get("stage1_calibration") or {}
            s2_cal = {h["task"]: h["calibration"] for h in data.get("heads", []) if "calibration" in h}
            valid = all(
                0 < p["scale"] < math.inf and math.isfinite(p["bias"])
                for p in [*s1_cal.values(), *s2_cal.values()]
            )
            return (s1_cal, s2_cal, True) if valid and s2_cal else ({}, {}, False)
        except Exception:
            return {}, {}, False

    @staticmethod
    def _calibrate(raw_prob: float, params: dict | None) -> float:
        if not params:
            return float(np.clip(raw_prob, 0.0, 1.0))
        scale = float(params.get("scale", 1.0))
        bias = float(params.get("bias", 0.0))
        if scale == 1.0 and bias == 0.0:
            return float(np.clip(raw_prob, 0.0, 1.0))
        p = float(np.clip(raw_prob, 1e-6, 1.0 - 1e-6))
        logit = float(np.log(p / (1.0 - p)))
        z = float(np.clip(scale * logit + bias, -30.0, 30.0))
        return float(1.0 / (1.0 + np.exp(-z)))

    def analyze_file(
        self,
        audio_path: Path,
        display_name: str,
        mode: str = "voice",
        symptoms: dict | None = None,
        threshold: float = 0.2,
    ) -> dict:
        if mode not in MODE_TASKS:
            raise ValueError("mode must be 'voice' or 'cardiac'.")
        symptoms = symptoms or {}
        wav, _ = librosa.load(str(audio_path), sr=SR, mono=True, duration=self.max_sec)
        if not len(wav) or not np.isfinite(wav).all():
            raise ValueError("Invalid or unreadable audio samples.")

        quality = check_audio_quality(wav, SR, mode=mode)
        if not quality["passed"]:
            return {
                "file": display_name,
                "mode": mode,
                "device": self.device,
                "calibrated": self.calibrated,
                "quality": quality,
                "stage1": None,
                "stage2": {},
                "biomarkers": None,
                "triage": apply_symptoms(_quality_triage(quality), symptoms),
                "disclaimer": DISCLAIMER,
            }

        allowed = MODE_TASKS[mode]
        with self.lock:
            frames = encode(wav, self.fe, self.enc, self.device, self.layers, self.pool)
            stage1_out = None
            stage1_scores = {}
            if self.s1:
                p1 = score(self.s1[0], frames)
                stage1_scores = {
                    c: round(self._calibrate(float(v), self.stage1_cal.get(c)), 3)
                    for c, v in zip(self.s1[1]["columns"], p1)
                    if (c == "cardiac") == (mode == "cardiac")
                }
                passed = sorted(c for c, v in stage1_scores.items() if v >= threshold)
                stage1_out = {
                    "scores": stage1_scores,
                    "categories_passed": passed,
                    "evidence": evidence(self.s1[1]),
                }

            stage2_out = {}
            for model, ck in self.s2:
                task = ck["task"]
                if task not in allowed:
                    continue
                cal_score = self._calibrate(float(score(model, frames)[0]), self.stage2_cal.get(task))
                stage2_out[task] = {
                    "category": ck["category"],
                    "score": round(cal_score, 3),
                    "gated_in": ck["category"] in (stage1_out["categories_passed"] if stage1_out else []),
                    "evidence": evidence(ck),
                    "info": DISEASE_INFO.get(task, {}),
                }

        biomarkers = extract_biomarkers(wav, sr=SR) if mode == "voice" else None
        triage_bio = biomarkers or {
            "duration_sec": quality["duration_sec"],
            "pitch_median_hz": 0.0,
            "pitch_range_hz": 0.0,
            "jitter_pct": 0.0,
            "shimmer_pct": 0.0,
            "hnr_db": 0.0,
            "pause_count": 0,
        }
        triage = build_triage_summary(stage1_scores, stage2_out, triage_bio)
        if mode == "cardiac":
            triage["observations"] = [
                "Audio passed heart-sound level checks. Only stethoscope PCG recordings are supported."
            ]
        triage = apply_symptoms(triage, symptoms)

        return {
            "file": display_name,
            "mode": mode,
            "device": self.device,
            "calibrated": self.calibrated,
            "quality": quality,
            "stage1": stage1_out,
            "stage2": dict(sorted(stage2_out.items(), key=lambda kv: kv[1]["score"], reverse=True)),
            "biomarkers": biomarkers,
            "triage": triage,
            "disclaimer": DISCLAIMER,
        }


def make_handler(bundle: ModelBundle, ui_path: Path):
    available_samples = [
        {"key": k, "label": label, "mode": mode}
        for k, (label, mode, rel) in SAMPLE_PATHS.items()
        if (ROOT / rel).is_file()
    ]

    class Handler(BaseHTTPRequestHandler):
        def _send_bytes(self, code: int, content_type: str, data: bytes) -> None:
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _send_json(self, code: int, payload: dict) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self._send_bytes(code, "application/json; charset=utf-8", raw)

        def _read_json(self, max_bytes: int = 1024 * 1024) -> dict:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > max_bytes:
                raise ValueError("Request JSON payload is empty or too large.")
            return json.loads(self.rfile.read(length).decode("utf-8"))

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path in ("/", "/index.html"):
                html = ui_path.read_bytes()
                self._send_bytes(HTTPStatus.OK, "text/html; charset=utf-8", html)
                return

            if parsed.path in ("/api/health", "/v1/health"):
                heads = [ck["task"] for _, ck in bundle.s2]
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "status": "ok",
                        "device": bundle.device,
                        "encoder": bundle.model_name,
                        "calibrated": bundle.calibrated,
                        "modes": {
                            "voice": sorted(t for t in heads if t in VOICE_TASKS),
                            "cardiac": sorted(t for t in heads if t in CARDIAC_TASKS),
                        },
                        "diseases": heads,
                        "samples": available_samples,
                        "ai_explain_available": bool(get_gemini_key()),
                        "tts_available": bool(get_gemini_key()),
                        "disclaimer": DISCLAIMER,
                    },
                )
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path == "/api/explain":
                try:
                    body = self._read_json()
                    result = body.get("result") if isinstance(body.get("result"), dict) else body
                    out = explain_with_gemini(result)
                    self._send_json(HTTPStatus.OK, out)
                except ValueError as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                except Exception as exc:
                    self._send_json(HTTPStatus.BAD_GATEWAY, {"error": str(exc)})
                return

            if parsed.path == "/api/speak":
                try:
                    body = self._read_json()
                    text = str(body.get("text") or "")
                    voice_name = body.get("voice_name")
                    audio, content_type = speak_with_gemini(text, voice_name=voice_name)
                    self._send_bytes(HTTPStatus.OK, content_type, audio)
                except ValueError as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                except Exception as exc:
                    self._send_json(HTTPStatus.BAD_GATEWAY, {"error": str(exc)})
                return

            if parsed.path != "/api/analyze":
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
                return

            qs = parse_qs(parsed.query)
            sample_key = qs.get("sample", [None])[0]
            mode = (qs.get("mode", [None])[0] or self.headers.get("X-Mode", "voice")).strip().lower()
            try:
                threshold = float(qs.get("threshold", ["0.2"])[0])
            except ValueError:
                threshold = 0.2

            raw_symptoms = qs.get("symptoms", [None])[0] or self.headers.get("X-Symptoms", "{}")
            try:
                symptoms = json.loads(raw_symptoms) if raw_symptoms else {}
                if not isinstance(symptoms, dict):
                    symptoms = {}
            except Exception:
                symptoms = {}

            if sample_key:
                entry = SAMPLE_PATHS.get(sample_key)
                if not entry:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Unknown sample '{sample_key}'"})
                    return
                sample_label, sample_mode, rel_path = entry
                sample_file = ROOT / rel_path
                if not sample_file.is_file():
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Sample audio not present locally"})
                    return
                try:
                    res = bundle.analyze_file(
                        sample_file,
                        rel_path,
                        mode=sample_mode,
                        symptoms=symptoms,
                        threshold=threshold,
                    )
                    res["demo"] = True
                    res["sample_label"] = sample_label
                    self._send_json(HTTPStatus.OK, res)
                except Exception as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return

            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > MAX_UPLOAD_BYTES:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Upload must be between 1 byte and 25 MB."})
                return

            body = self.rfile.read(length)
            raw_name = Path(self.headers.get("X-Filename", "upload.wav")).name or "upload.wav"
            suffix = Path(raw_name).suffix if Path(raw_name).suffix else ".wav"

            tmp_path = None
            try:
                with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tf:
                    tf.write(body)
                    tmp_path = Path(tf.name)
                res = bundle.analyze_file(
                    tmp_path,
                    raw_name,
                    mode=mode,
                    symptoms=symptoms,
                    threshold=threshold,
                )
                res["demo"] = False
                self._send_json(HTTPStatus.OK, res)
            except Exception as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Could not analyze audio: {exc}"})
            finally:
                if tmp_path is not None:
                    tmp_path.unlink(missing_ok=True)

        def log_message(self, fmt: str, *args) -> None:
            print(f"[http] {self.address_string()} - {fmt % args}", flush=True)

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser(description="Run VoiceMed Web UI & Screening Server")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()

    ui_path = ROOT / "ui" / "index.html"
    if not ui_path.is_file():
        raise SystemExit(f"Missing UI template: {ui_path}")

    print("Loading WavLM encoder and trained heads...", flush=True)
    bundle = ModelBundle()
    server = ThreadingHTTPServer((args.host, args.port), make_handler(bundle, ui_path))
    print(
        f"Ready on http://{args.host}:{args.port} (device={bundle.device}, calibrated={bundle.calibrated})",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down...")
        server.server_close()


if __name__ == "__main__":
    main()
