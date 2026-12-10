"""
ai_voice.py - Optional Gemini result explanation and Gemini text-to-speech helpers.

Reads API key from process environment or a local .env file:
  - Gemini: gemini_key, GEMINI_API_KEY, or GOOGLE_API_KEY
"""
import base64
import io
import json
import os
import re
import urllib.error
import urllib.request
import wave
from pathlib import Path

from biomarkers import DISEASE_INFO

DEFAULT_GEMINI_MODELS = (
    "gemini-3.5-flash-lite",
    "gemini-3.5-flash",
    "gemini-flash-lite-latest",
    "gemini-flash-latest",
)

DEFAULT_GEMINI_TTS_MODELS = (
    "gemini-3.8-flash-lite-tts",
    "gemini-3.1-flash-tts-preview",
    "gemini-3.8-flash-tts",
)
DEFAULT_GEMINI_VOICE = "Kore"


def load_env_file(env_path: Path) -> None:
    """Populate os.environ from a .env file without overwriting existing variables."""
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        if key and key not in os.environ:
            os.environ[key] = val


def get_gemini_key() -> str:
    return (
        os.environ.get("gemini_key")
        or os.environ.get("GEMINI_API_KEY")
        or os.environ.get("GOOGLE_API_KEY")
        or ""
    ).strip()


def _format_screening_prompt(result: dict) -> str:
    triage = result.get("triage") or {}
    stage2 = result.get("stage2") or {}
    biomarkers = result.get("biomarkers") or {}

    ranked = sorted(stage2.items(), key=lambda kv: float(kv[1].get("score", 0.0)), reverse=True)
    elevated = [(k, v) for k, v in ranked if float(v.get("score", 0.0)) >= 0.35]
    focus = elevated[:4] if elevated else ranked[:3]

    condition_lines = []
    for key, item in focus:
        info = item.get("info") or DISEASE_INFO.get(key) or {}
        name = info.get("name", key)
        score_pct = float(item.get("score", 0.0)) * 100.0
        ev = item.get("evidence") or {}
        line = (
            f"- {name} ({item.get('category', 'unknown')}): probability={score_pct:.1f}%, "
            f"val_auc={ev.get('val_auc')}, external_auc={ev.get('external_auc')}"
        )
        if info.get("summary"):
            line += f"\n  About condition: {info['summary']}"
        if info.get("when_to_see_doctor"):
            line += f"\n  Clinical guidance: {info['when_to_see_doctor']}"
        condition_lines.append(line)

    lower_tail = ", ".join(
        f"{(item.get('info') or DISEASE_INFO.get(k) or {}).get('name', k)}={float(item.get('score', 0.0))*100:.1f}%"
        for k, item in ranked[len(focus) : len(focus) + 5]
    )
    has_cardiac_focus = any(item.get("category") == "cardiac" for _, item in focus)
    pcg_rule = (
        "Mention clearly that the cardiac heads were trained on stethoscope heart-sound (PCG) recordings rather than speech. "
        if has_cardiac_focus
        else ""
    )

    return (
        "You are a helpful health-screening assistant explaining automated voice and acoustic screening results "
        "in clear, calm, plain English for an everyday user.\n\n"
        "Instructions:\n"
        "- Write 3 short, natural-sounding paragraphs (roughly 150-210 words total) using plain text only "
        "(no markdown, asterisks, bullet symbols, or emojis) so it reads cleanly aloud.\n"
        "- Paragraph 1 (Stage 2 disease results first): Do not dwell on Stage 1 cluster scores. Jump straight into the "
        "Stage 2 specific condition probabilities. Clearly name any elevated or highest-scoring conditions using rounded "
        "percentages, explain briefly what each elevated condition is (or state clearly if all Stage 2 scores are low), "
        f"and mention lower-scoring conditions only briefly. {pcg_rule}\n"
        "- Paragraph 2 (Acoustic & vocal features): Clearly explain what the measured vocal biomarkers "
        "(pitch range, jitter, shimmer, HNR clarity, speech rate, breath pauses) indicate and how they relate to the findings.\n"
        "- Paragraph 3 (Condition-based advice & next steps): Give practical, actionable next steps tailored to the "
        "highest-probability Stage 2 diseases—including symptoms to watch for, specific medical checks or specialists to "
        "consider (such as spirometry/pulmonology, neurology, cardiology, speech therapy, or mental health follow-up), "
        "re-testing in a quiet room or tracking a baseline, and a concise reminder that this is an unvalidated research "
        "prototype rather than a medical diagnosis.\n\n"
        f"Audio sample: {result.get('file', 'recording')}\n"
        f"Overall screening level: {triage.get('level', 'unknown')} — {triage.get('headline', '')}\n"
        "Primary Stage 2 condition findings:\n"
        + ("\n".join(condition_lines) if condition_lines else "- None")
        + (f"\nOther lower Stage 2 scores: {lower_tail}" if lower_tail else "")
        + "\nMeasured acoustic biomarkers: "
        f"duration={biomarkers.get('duration_sec')}s, "
        f"median_pitch={biomarkers.get('pitch_median_hz')}Hz, "
        f"pitch_range={biomarkers.get('pitch_range_hz')}Hz, "
        f"jitter={biomarkers.get('jitter_pct')}%, "
        f"shimmer={biomarkers.get('shimmer_pct')}%, "
        f"hnr={biomarkers.get('hnr_db')}dB, "
        f"speech_rate={biomarkers.get('speech_rate_sps')}/s, "
        f"pauses={biomarkers.get('pause_count')} (avg {biomarkers.get('avg_pause_sec')}s).\n"
    )


def _clean_spoken_text(text: str) -> str:
    cleaned = re.sub(r"[*_`#>-]+", " ", text)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned[:2500]


def _parse_api_error(body: str, fallback: str) -> str:
    try:
        parsed = json.loads(body)
        if isinstance(parsed.get("error"), dict) and parsed["error"].get("message"):
            return str(parsed["error"]["message"])
        if isinstance(parsed.get("detail"), dict) and parsed["detail"].get("message"):
            return str(parsed["detail"]["message"])
        if isinstance(parsed.get("detail"), str):
            return parsed["detail"]
    except Exception:
        pass
    return fallback


def _run_gemini_models(models: list[str], payload: dict, key: str, timeout: int, extractor):
    last_err = "Unknown Gemini API error"
    encoded = json.dumps(payload).encode("utf-8")
    for model in models:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        req = urllib.request.Request(
            url,
            data=encoded,
            method="POST",
            headers={"Content-Type": "application/json", "x-goog-api-key": key},
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            out = extractor(model, data)
            if out is not None:
                return out
            last_err = "Gemini returned an empty response."
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            msg = _parse_api_error(body, body[:300])
            last_err = f"Gemini HTTP {exc.code}: {msg}"
            if exc.code in (400, 401, 403):
                break
        except Exception as exc:
            last_err = str(exc)
    raise RuntimeError(last_err)


def _normalize_gemini_audio(raw: bytes, mime_type: str) -> tuple[bytes, str]:
    base_mime = mime_type.split(";", 1)[0].strip().lower()
    if raw.startswith(b"RIFF") or base_mime in ("audio/wav", "audio/x-wav"):
        return raw, "audio/wav"
    if base_mime in ("audio/l16", "audio/pcm"):
        rate_m = re.search(r"rate=(\d+)", mime_type)
        ch_m = re.search(r"channels=(\d+)", mime_type)
        rate = int(rate_m.group(1)) if rate_m else 24000
        channels = int(ch_m.group(1)) if ch_m else 1
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(channels)
            wf.setsampwidth(2)
            wf.setframerate(rate)
            wf.writeframes(raw)
        return buf.getvalue(), "audio/wav"
    return raw, base_mime or "audio/wav"


def explain_with_gemini(result: dict, api_key: str | None = None) -> dict:
    """Ask Gemini to generate a plain-language description of a screening result."""
    key = (api_key or get_gemini_key()).strip()
    if not key:
        raise ValueError("Missing Gemini API key in .env (expected 'gemini_key' or 'GEMINI_API_KEY').")

    custom_model = (os.environ.get("GEMINI_MODEL") or "").strip()
    models = [custom_model] if custom_model else list(DEFAULT_GEMINI_MODELS)
    payload = {
        "contents": [{"parts": [{"text": _format_screening_prompt(result)}]}],
        "generationConfig": {"temperature": 0.4, "maxOutputTokens": 900},
    }

    def _extract_text(model: str, data: dict):
        candidates = data.get("candidates") or []
        parts = ((candidates[0].get("content") or {}).get("parts") or []) if candidates else []
        text = "\n".join(p.get("text", "") for p in parts if p.get("text")).strip()
        return {"description": text, "model": model} if text else None

    return _run_gemini_models(models, payload, key, timeout=30, extractor=_extract_text)


def speak_with_gemini(text: str, api_key: str | None = None, voice_name: str | None = None) -> tuple[bytes, str]:
    """Convert description text to playable WAV audio bytes using Gemini TTS."""
    key = (api_key or get_gemini_key()).strip()
    if not key:
        raise ValueError("Missing Gemini API key in .env (expected 'gemini_key' or 'GEMINI_API_KEY').")

    spoken = _clean_spoken_text(text)
    if not spoken:
        raise ValueError("Text to speak cannot be empty.")

    voice = (voice_name or os.environ.get("GEMINI_VOICE") or DEFAULT_GEMINI_VOICE).strip()
    custom_model = (os.environ.get("GEMINI_TTS_MODEL") or "").strip()
    models = [custom_model] if custom_model else list(DEFAULT_GEMINI_TTS_MODELS)

    payload = {
        "contents": [{"parts": [{"text": f"Read aloud calmly and clearly:\n\n{spoken}"}]}],
        "generationConfig": {
            "responseModalities": ["AUDIO"],
            "speechConfig": {
                "voiceConfig": {"prebuiltVoiceConfig": {"voiceName": voice}}
            },
        },
    }

    def _extract_audio(_model: str, data: dict):
        candidates = data.get("candidates") or []
        parts = ((candidates[0].get("content") or {}).get("parts") or []) if candidates else []
        for part in parts:
            inline = part.get("inlineData") or {}
            b64 = inline.get("data")
            if b64:
                raw = base64.b64decode(b64)
                if raw:
                    return _normalize_gemini_audio(raw, inline.get("mimeType") or "audio/wav")
        return None

    return _run_gemini_models(models, payload, key, timeout=45, extractor=_extract_audio)
