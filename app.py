"""
app.py - Lightweight local web UI and inference server for speech-disease.

Usage:
    python app.py
    python app.py --port 8000
"""
import argparse
import json
import sys
import tempfile
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import librosa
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

SAMPLE_PATHS = {
    "healthy": ("Healthy Control", "data/raw/combined/healthy/ID00/read_text.wav"),
    "parkinsons": ("Parkinson's Sample", "data/raw/combined/parkinsons/ID02/read_text.wav"),
    "dysarthria": ("Dysarthria Sample", "data/raw/combined/dysarthria/F01/wav_arrayMic_F01_0001.wav"),
    "depression": ("Depression Sample", "data/raw/new/androids/depression/01_P/interview_01_PM58_2.wav"),
    "stuttering": ("Stuttering Sample", "data/raw/new/uclass/stuttering/F_0050/r1_monologue_F_0050_10y9m_1.wav"),
    "covid19": ("COVID-19 Sample", "data/raw/coswara/hte8VptUoGVFEqvHpbh5brgfcNP2/counting-normal.wav"),
    "asthma": ("Asthma Sample", "data/raw/coswara/mFQ65xqfxpXiS6vwK1HKwq7j8o62/breathing-deep.wav"),
    "cld": ("CLD Sample", "data/raw/coswara/y71bldtMZsh4Qemwyr86rXevPcH2/counting-normal.wav"),
    "pneumonia": ("Pneumonia Sample", "data/raw/coswara/QKnsqWkOf6Tv9O1kze0qEHpvI2T2/counting-normal.wav"),
    "chronic_bronchitis": ("Chronic Bronchitis", "data/raw/new/mendeley_resp/chronic_bronchitis/NE_109/NE_109.wav"),
    "emphysema": ("Emphysema Sample", "data/raw/new/mendeley_resp/emphysema/NE_1/NE_1.wav"),
    "aortic_stenosis": ("Aortic Stenosis (Heart)", "data/raw/new/bmd_hs/aortic_stenosis/patient_005/AS_005_sup_Mit.wav"),
    "aortic_regurgitation": ("Aortic Regurgitation (Heart)", "data/raw/new/bmd_hs/aortic_regurgitation/patient_016/AR_016_sup_Mit.wav"),
    "mitral_regurgitation": ("Mitral Regurgitation (Heart)", "data/raw/new/bmd_hs/mitral_regurgitation/patient_002/MR_002_sup_Mit.wav"),
    "mitral_stenosis": ("Mitral Stenosis (Heart)", "data/raw/new/bmd_hs/mitral_stenosis/patient_006/MS_006_sup_Mit.wav"),
    "multi_valvular": ("Multi-Valvular (Heart)", "data/raw/new/bmd_hs/multi_valvular/patient_001/MD_001_sup_Mit.wav"),
}

MAX_UPLOAD_BYTES = 25 * 1024 * 1024


class ModelBundle:
    """Holds the frozen WavLM encoder and trained Stage 1 / Stage 2 heads."""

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
        self.lock = threading.Lock()

    def analyze_file(self, audio_path: Path, display_name: str, threshold: float = 0.2) -> dict:
        wav, _ = librosa.load(str(audio_path), sr=SR, mono=True, duration=self.max_sec)
        if len(wav) < SR * 0.2:
            raise ValueError("Audio clip is shorter than 0.2 seconds or could not be decoded.")

        with self.lock:
            frames = encode(wav, self.fe, self.enc, self.device, self.layers, self.pool)
            stage1_out = None
            stage1_scores = {}
            if self.s1:
                p1 = score(self.s1[0], frames)
                stage1_scores = {c: round(float(v), 3) for c, v in zip(self.s1[1]["columns"], p1)}
                passed = sorted(c for c, v in stage1_scores.items() if v >= threshold)
                stage1_out = {
                    "scores": stage1_scores,
                    "categories_passed": passed,
                    "evidence": evidence(self.s1[1]),
                }

            stage2_out = {}
            for model, ck in self.s2:
                task = ck["task"]
                info = DISEASE_INFO.get(task, {})
                stage2_out[task] = {
                    "category": ck["category"],
                    "score": round(float(score(model, frames)[0]), 3),
                    "gated_in": ck["category"] in (stage1_out["categories_passed"] if stage1_out else []),
                    "evidence": evidence(ck),
                    "info": info,
                }

        biomarkers = extract_biomarkers(wav, sr=SR)
        triage = build_triage_summary(stage1_scores, stage2_out, biomarkers)
        return {
            "file": display_name,
            "device": self.device,
            "stage1": stage1_out,
            "stage2": stage2_out,
            "biomarkers": biomarkers,
            "triage": triage,
        }


def make_handler(bundle: ModelBundle, ui_path: Path):
    available_samples = [
        {"key": k, "label": label}
        for k, (label, rel) in SAMPLE_PATHS.items()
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

            if parsed.path == "/api/health":
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "status": "ok",
                        "device": bundle.device,
                        "encoder": bundle.model_name,
                        "diseases": [ck["task"] for _, ck in bundle.s2],
                        "samples": available_samples,
                        "ai_explain_available": bool(get_gemini_key()),
                        "tts_available": bool(get_gemini_key()),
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
            try:
                threshold = float(qs.get("threshold", ["0.2"])[0])
            except ValueError:
                threshold = 0.2

            if sample_key:
                entry = SAMPLE_PATHS.get(sample_key)
                if not entry:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Unknown sample '{sample_key}'"})
                    return
                sample_file = ROOT / entry[1]
                if not sample_file.is_file():
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Sample audio not present locally"})
                    return
                try:
                    res = bundle.analyze_file(sample_file, entry[1], threshold=threshold)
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
                res = bundle.analyze_file(tmp_path, raw_name, threshold=threshold)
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
    ap = argparse.ArgumentParser(description="Run Voice Health Screening Web UI")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()

    ui_path = ROOT / "ui" / "index.html"
    if not ui_path.is_file():
        raise SystemExit(f"Missing UI template: {ui_path}")

    print("Loading WavLM encoder and trained heads...", flush=True)
    bundle = ModelBundle()
    server = ThreadingHTTPServer((args.host, args.port), make_handler(bundle, ui_path))
    print(f"Ready on http://{args.host}:{args.port} (device={bundle.device})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down...")
        server.server_close()


if __name__ == "__main__":
    main()
