"""
api_server.py - FastAPI inference API for the "Voice as a Vital Sign" Android app.

It wraps the existing speech-disease repo (checkpoints, encoder, biomarkers, heads)
without changing any file inside that repo.

Run:
    cd "unscripted voice app/backend"
    ../../speech-disease/.venv/Scripts/python.exe api_server.py --host 0.0.0.0 --port 8000

Endpoints:
    GET  /v1/health
    POST /v1/screen   multipart: audio=<wav>, mode=<voice|cardiac>, symptoms=<json string>
"""
import argparse
import json
import os
import sys
import tempfile
import threading
from pathlib import Path
from typing import Optional

BACKEND_DIR = Path(__file__).resolve().parent
APP_ROOT = BACKEND_DIR.parent
PROJECT_ROOT = APP_ROOT.parent

# Keep the ML repo read-only: only add it to sys.path.
SPEECH_DIR = Path(os.environ.get("SPEECH_DISEASE_DIR", (PROJECT_ROOT if (PROJECT_ROOT / "src" / "infer.py").is_file() else PROJECT_ROOT / "speech-disease"))).resolve()
SRC_DIR = SPEECH_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

# fastapi/uvicorn may be installed into backend/.deps (outside the ML repo).
DEPS_DIR = BACKEND_DIR / ".deps"
if DEPS_DIR.is_dir() and str(DEPS_DIR) not in sys.path:
    sys.path.insert(0, str(DEPS_DIR))

os.environ.setdefault("HF_HOME", str(SPEECH_DIR / ".cache" / "huggingface"))
os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")  # the encoder is already cached on this machine

import librosa
import numpy as np
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile


from biomarkers import DISEASE_INFO, build_triage_summary, extract_biomarkers
from extract import SR, encode, load_encoder
from infer import evidence, load_head, score

# ----------------------------------------------------------------------------- modality rules
# Trained on speech / cough / breathing at 16 kHz. Never score these on PCG heart sounds.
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
# Trained on 4 kHz stethoscope PCG (BMD-HS). Never score these on ordinary voice.
CARDIAC_TASKS = {
    "aortic_stenosis",
    "aortic_regurgitation",
    "mitral_regurgitation",
    "mitral_stenosis",
    "multi_valvular",
}

MODE_TASKS = {"voice": VOICE_TASKS, "cardiac": CARDIAC_TASKS}

RED_FLAGS = ["chest_pain", "shortness_of_breath", "sudden_slurring"]

MAX_UPLOAD_BYTES = 25 * 1024 * 1024
MIN_HARD_SEC = 1.0
MIN_RECOMMENDED_SEC = 5.0
CLIP_PEAK = 0.99


def _resolve_model_id(model_name: str) -> str:
    p = Path(model_name)
    if not p.is_absolute() and (SPEECH_DIR / p).exists():
        return str((SPEECH_DIR / p).resolve())
    return model_name


# ----------------------------------------------------------------------------- audio quality
def check_audio_quality(wav: np.ndarray, sr: int = SR, mode: str = "voice") -> dict:
    """Duration / loudness / clipping / noise-floor gate. Bad audio gives false positives.

    Heart sounds (PCG) sit louder than speech, so the noise and level limits differ per mode.
    """
    import librosa as _lr

    quiet_limit = -45.0 if mode == "voice" else -40.0
    noise_limit = -35.0 if mode == "voice" else -20.0
    snr_min = 8.0 if mode == "voice" else 5.0

    duration = float(len(wav) / sr) if sr else 0.0
    peak = float(np.max(np.abs(wav))) if len(wav) else 0.0
    rms = _lr.feature.rms(y=wav, frame_length=1024, hop_length=256)[0] if len(wav) else np.zeros(1)
    frame_db = 20.0 * np.log10(np.maximum(rms, 1e-8))
    clip_ratio = float(np.mean(np.abs(wav) >= CLIP_PEAK)) if len(wav) else 0.0

    loud_db = float(np.percentile(frame_db, 95))  # active speech level, not overall average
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
    # Real clipping = many samples stuck at the ceiling. A single peak near full scale is fine.
    if clip_ratio > 0.002:
        issues.append("clipped")
        advice.append("The sound is too loud and distorted. Move a little further away.")
    elif peak >= CLIP_PEAK:
        issues.append("peak_near_full_scale")
        advice.append("The level is at the maximum. Lower the input gain if the sound distorts.")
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


# ----------------------------------------------------------------------------- model bundle
class ModelBundle:
    def __init__(self) -> None:
        ck_dir = SPEECH_DIR / "checkpoints"
        s1_path = ck_dir / "stage1.pt"
        s2_paths = sorted((ck_dir / "stage2").glob("*.pt"))
        if not s1_path.exists() or not s2_paths:
            raise RuntimeError(f"No trained checkpoints found in {ck_dir}")

        import hashlib
        verified = json.loads((APP_ROOT / "model/verified.json").read_text())
        for path in [s1_path, *s2_paths, APP_ROOT / "model/heads.json"]:
            key = "metadata" if path.suffix == ".json" else path.relative_to(ck_dir).as_posix()
            with path.open("rb") as src:
                if hashlib.file_digest(src, "sha256").hexdigest() != verified.get(key):
                    raise ValueError(f"Unverified artifact: {key}")
        self.s1 = load_head(s1_path)
        self.s2 = [load_head(p) for p in s2_paths]
        cfg = (self.s1[1] if self.s1 else self.s2[0][1])["encoder"] or {}
        self.model_name = cfg.get("model", "microsoft/wavlm-base-plus")
        self.layers = cfg.get("layers", [6, 9, 12])
        self.pool = cfg.get("pool", 1)
        self.max_sec = float(cfg.get("max_sec", 30.0))
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.fe, self.enc = load_encoder(_resolve_model_id(self.model_name), self.device)
        self.stage1_cal, self.stage2_cal = self._load_calibration()
        if self.model_id != verified["onnx"]:
            raise ValueError("ONNX model identity mismatch")
        self.lock = threading.Lock()

    def _load_calibration(self):
        import math
        data = json.loads((APP_ROOT / "model/heads.json").read_text(encoding="utf-8"))
        columns = self.s1[1]["columns"]
        heads = [ck for _, ck in self.s2]
        tasks = [ck["task"] for ck in heads]
        order = ["stage1:" + c for c in columns] + ["stage2:" + t for t in tasks]
        if (columns != ["cardiac", "neuro", "respiratory"] or data["stage1_columns"] != columns
                or tasks != sorted(VOICE_TASKS | CARDIAC_TASKS) or data["order"] != order
                or [(h["task"],h["category"]) for h in data["heads"]] != [(h["task"],h["category"]) for h in heads]
                or any(ck["encoder"] != self.s1[1]["encoder"] or ck["columns"] != [ck["task"]]
                       or (ck["category"] == "cardiac") != (ck["task"] in CARDIAC_TASKS) for ck in heads)
                or data["sample_rate"] != SR or data["layers"] != self.layers or data["pool"] != self.pool
                or self.fe.do_normalize or not self.fe.return_attention_mask):
            raise ValueError("Incompatible checkpoint or encoder metadata")
        self.model_id = data["sha256"]
        s1 = data["stage1_calibration"]
        s2 = {h["task"]:h["calibration"] for h in data["heads"]}
        if set(s1) != set(columns) or any(not (0 < p["scale"] < math.inf and math.isfinite(p["bias"]))
                                         for p in [*s1.values(), *s2.values()]):
            raise ValueError("Invalid calibration")
        return s1, s2

    @staticmethod
    def _calibrate(raw_prob: float, params: Optional[dict]) -> float:
        if not params or not 0 <= raw_prob <= 1:
            raise ValueError("Invalid model output or calibration")
        scale = float(params.get("scale", 1.0))
        bias = float(params.get("bias", 0.0))
        if scale == 1.0 and bias == 0.0:
            return float(np.clip(raw_prob, 0.0, 1.0))
        p = float(np.clip(raw_prob, 1e-6, 1.0 - 1e-6))
        logit = float(np.log(p / (1.0 - p)))
        z = float(np.clip(scale * logit + bias, -30.0, 30.0))
        return float(1.0 / (1.0 + np.exp(-z)))

    def heads_for_mode(self, mode: str):
        allowed = MODE_TASKS[mode]
        return [(m, ck) for m, ck in self.s2 if ck["task"] in allowed]

    def analyze(self, audio_path: Path, mode: str, symptoms: dict, threshold: float = 0.2) -> dict:
        wav, _ = librosa.load(str(audio_path), sr=SR, mono=True, duration=self.max_sec)
        if not len(wav) or not np.isfinite(wav).all():
            raise ValueError("Invalid audio samples")
        quality = check_audio_quality(wav, SR, mode)
        if not quality["passed"]:
            return {
                "mode": mode,
                "quality": quality,
                "stage1": None,
                "stage2": {},
                "biomarkers": None,
                "modelId": self.model_id,
                "triage": apply_symptoms(_quality_triage(quality, mode),symptoms,{}),
                "disclaimer": DISCLAIMER,
            }

        with self.lock:
            frames = encode(wav, self.fe, self.enc, self.device, self.layers, self.pool)
            stage1_scores = {}
            stage1_out = None
            if self.s1:
                p1 = score(self.s1[0], frames)
                stage1_scores = {
                    c: round(self._calibrate(float(v), self.stage1_cal.get(c)), 3)
                    for c, v in zip(self.s1[1]["columns"], p1, strict=True)
                    if (c == "cardiac") == (mode == "cardiac")
                }
                passed = sorted(c for c, v in stage1_scores.items() if v >= threshold)
                stage1_out = {
                    "scores": stage1_scores,
                    "categories_passed": passed,
                    "evidence": evidence(self.s1[1]),
                }

            stage2_out = {}
            for model, ck in self.heads_for_mode(mode):
                task = ck["task"]
                cal_score = self._calibrate(float(score(model, frames)[0]), self.stage2_cal.get(task))
                stage2_out[task] = {
                    "category": ck["category"],
                    "score": round(cal_score, 3),
                    "gated_in": ck["category"]
                    in (stage1_out["categories_passed"] if stage1_out else []),
                    "evidence": evidence(ck),
                    "info": DISEASE_INFO.get(task, {}),
                }

        biomarkers = extract_biomarkers(wav, sr=SR) if mode == "voice" else dict(
            duration_sec=quality["duration_sec"],pitch_median_hz=0,pitch_range_hz=0,
            jitter_pct=0,shimmer_pct=0,hnr_db=0,pause_count=0)
        triage_s1 = (
            {"cardiac": stage1_scores.get("cardiac", 0.0)}
            if mode == "cardiac"
            else {
                "neuro": stage1_scores.get("neuro", 0.0),
                "respiratory": stage1_scores.get("respiratory", 0.0),
            }
        )
        triage = build_triage_summary(triage_s1, stage2_out, biomarkers)
        if triage["level"] == "low":
            triage.update(headline="No strong model signal in this clip",
                          action="This research model can miss conditions. A low score cannot establish that you are healthy.")
        elif triage["level"] == "moderate":
            triage["headline"] = "Moderate acoustic model score"
        if mode == "cardiac":
            triage["observations"] = ["Audio passed basic level checks. Only stethoscope recordings are supported."]
            biomarkers = None
        elif triage["observations"] == ["Pitch, voicing stability, and phrasing fell within typical steady ranges."]:
            triage["observations"] = ["No additional acoustic observations."]
        if biomarkers and biomarkers["pitch_median_hz"] <= 0:
            for k in ("pitch_median_hz","pitch_range_hz","pitch_std_hz","jitter_pct","shimmer_pct"):
                biomarkers.pop(k, None)
        triage = apply_symptoms(triage, symptoms, stage2_out)
        return {
            "mode": mode,
            "quality": quality,
            "stage1": stage1_out,
            "modelId": self.model_id,
            "stage2": dict(
                sorted(stage2_out.items(), key=lambda kv: kv[1]["score"], reverse=True)
            ),
            "biomarkers": biomarkers,
            "triage": triage,
            "disclaimer": DISCLAIMER,
        }


DISCLAIMER = (
    "Early Screening Indicator - Not a Medical Diagnosis. Research prototype. "
    "No clinical validation yet (external_auc is null for every head)."
)


def _quality_triage(quality: dict, mode: str) -> dict:
    return {
        "level": "retake",
        "headline": "Recording quality is not good enough to score",
        "action": " ".join(quality["advice"]),
        "top_condition": None,
        "top_score": 0.0,
        "observations": [f"Detected issues: {', '.join(quality['issues'])}"],
        "disclaimer": DISCLAIMER,
    }


def apply_symptoms(triage: dict, symptoms: dict, stage2: dict) -> dict:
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
        triage["observations"] = triage.get("observations", []) + [
            f"You reported {', '.join(notes)}. Mention this to a clinician."
        ]
        if triage["level"] == "low":
            triage["level"] = "moderate"
            triage["headline"] = "Symptoms reported"
            triage["action"] = (
                "Symptoms matter even when model scores are low. "
                "Re-test in 2 days, and see a doctor if symptoms get worse or last more than a week."
            )
    return triage


# ----------------------------------------------------------------------------- app
bundle: Optional[ModelBundle] = None
app = FastAPI(title="Voice as a Vital Sign API", version="1.0.0")
@app.get("/v1/setup-help")
def get_setup_help():
    try:
        from setup_help import setup_help
        return {"guide": setup_help()}
    except Exception:
        raise HTTPException(status_code=503, detail="Setup guide unavailable.") from None


@app.on_event("startup")
def _load() -> None:
    global bundle
    if bundle is None:
        print("Loading WavLM encoder and trained heads...", flush=True)
        bundle = ModelBundle()
        print(f"Ready. device={bundle.device} heads={len(bundle.s2)}", flush=True)


@app.get("/v1/health")
def health() -> dict:
    heads = [] if bundle is None else [ck["task"] for _, ck in bundle.s2]
    return {
        "status": "ok" if bundle else "loading",
        "device": None if bundle is None else bundle.device,
        "encoder": None if bundle is None else bundle.model_name,
        "modes": {
            "voice": sorted(t for t in heads if t in VOICE_TASKS),
            "cardiac": sorted(t for t in heads if t in CARDIAC_TASKS),
        },
        "disclaimer": DISCLAIMER,
    }


@app.post("/v1/screen")
async def screen(
    audio: UploadFile = File(...),
    mode: str = Form("voice"),
    symptoms: str = Form("{}"),
    threshold: float = Form(0.2),
) -> dict:
    if bundle is None:
        raise HTTPException(status_code=503, detail="Model is still loading. Try again shortly.")
    if mode not in MODE_TASKS:
        raise HTTPException(status_code=400, detail="mode must be 'voice' or 'cardiac'.")

    try:
        parsed_symptoms = json.loads(symptoms) if symptoms else {}
        if not isinstance(parsed_symptoms, dict) or any(type(v) is not bool for v in parsed_symptoms.values()):
            raise ValueError("symptoms must be a JSON object")
    except Exception:
        raise HTTPException(status_code=400, detail="symptoms must be a JSON object string.")

    if not 0 <= threshold <= 1:
        raise HTTPException(400, "Invalid threshold.")
    raw = await audio.read(MAX_UPLOAD_BYTES + 1)
    if not raw:
        raise HTTPException(status_code=400, detail="Empty audio upload.")
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Audio file is larger than 25 MB.")

    if raw[:4] != b"RIFF" or raw[8:12] != b"WAVE":
        raise HTTPException(400, "Upload a valid WAV recording.")
    suffix = ".wav"
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tf:
            tf.write(raw)
            tmp_path = Path(tf.name)
        # Keep inference on the model-loading thread. PyTorch on Windows failed in AnyIO workers.
        return bundle.analyze(tmp_path, mode, parsed_symptoms, threshold=threshold)
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(status_code=400, detail="Analysis failed. Check the recording and model.") from None
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Voice as a Vital Sign inference API")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    import uvicorn

    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
