"""Only static setup copy goes to Gemini. No request data, audio, or results."""
import json, os, subprocess, urllib.request
from functools import lru_cache
from pathlib import Path
from threading import Lock

def _key():
    if os.getenv("GEMINI_API_KEY"):
        return os.environ["GEMINI_API_KEY"]
    if os.name == "nt":
        script = """Add-Type -AssemblyName System.Security
$p=Join-Path $env:LOCALAPPDATA 'VoiceVital/gemini.dpapi'
[Text.Encoding]::ASCII.GetString([Security.Cryptography.ProtectedData]::Unprotect([IO.File]::ReadAllBytes($p),$null,'CurrentUser'))"""
        return subprocess.check_output(["powershell.exe","-NoProfile","-NonInteractive","-Command",script],
                                       text=True,timeout=5,stderr=subprocess.DEVNULL).strip()
    raise RuntimeError("Missing GEMINI_API_KEY")

PROMPT = """Write a three-step plain English setup guide for this Android app. Under 65 words, plain text only. No medical content or advice. Use only these facts. In Settings turn on On-Device Inference for offline use. The model must already be installed. Run Self-Test uses a bundled demo and does not save to History. Turning off On-Device Inference sends audio and selected symptoms to the configured laptop server. Use only a trusted server and network. No heading."""
_lock = Lock()

@lru_cache(maxsize=1)
def _generate():
    url = "https://generativelanguage.googleapis.com/v1beta/models/gemini-3.1-flash-lite:generateContent"
    payload = {"contents":[{"parts":[{"text":PROMPT}]}],"generationConfig":{"maxOutputTokens":250,"temperature":0.1}}
    req = urllib.request.Request(url,json.dumps(payload).encode(),{"x-goog-api-key":_key(),"Content-Type":"application/json"})
    with urllib.request.urlopen(req,timeout=12) as response:
        text = json.load(response)["candidates"][0]["content"]["parts"][0]["text"].strip()
    if not 60 <= len(text) <= 580 or "http" in text.lower() or "self-test" not in text.lower():
        raise ValueError("Unexpected help response")
    return text

def setup_help():
    with _lock:
        return _generate()

if __name__ == "__main__":
    print(setup_help())
