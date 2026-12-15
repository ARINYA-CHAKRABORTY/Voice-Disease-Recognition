"""
make_reference.py - save the laptop (PyTorch) scores for a few real clips.

Run with the ML virtual environment (it has torch + librosa + transformers):
    SP=/path/to/speech-disease
    PYTHONPATH="$SP/src" $SP/.venv/Scripts/python.exe make_reference.py

Writes model/_verify/<clip>.npy (16 kHz mono float32 audio) and
       model/_verify/reference.json (positions and PyTorch scores).
verify_onnx.py then compares onnxruntime against these numbers.
"""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SPEECH = Path(os.environ.get("SPEECH_DISEASE_DIR", (ROOT.parent if (ROOT.parent / "src" / "infer.py").is_file() else ROOT.parent / "speech-disease"))).resolve()
sys.path.insert(0, str(SPEECH / "src"))
os.environ.setdefault("HF_HOME", str(SPEECH / ".cache" / "huggingface"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import librosa
import numpy as np
import torch

from extract import SR, encode, load_encoder
from infer import load_head, score

CLIPS = [
    ("healthy", SPEECH / "data/raw/combined/healthy/ID00/read_text.wav"),
    ("parkinsons", SPEECH / "data/raw/combined/parkinsons/ID02/read_text.wav"),
    ("dysarthria", SPEECH / "data/raw/combined/dysarthria/F01/wav_arrayMic_F01_0001.wav"),
    ("covid19", SPEECH / "data/raw/coswara/hte8VptUoGVFEqvHpbh5brgfcNP2/counting-normal.wav"),
    ("aortic_stenosis", SPEECH / "data/raw/new/bmd_hs/aortic_stenosis/patient_005/AS_005_sup_Mit.wav"),
    # The same file the app runs when you press "Run model self-test".
    ("selftest", ROOT / "android" / "app" / "src" / "main" / "assets" / "selftest.wav"),
]
MAX_SEC = 30.0


def resolve_model_id(model_name: str) -> str:
    p = Path(model_name)
    if not p.is_absolute() and (SPEECH / p).exists():
        return str((SPEECH / p).resolve())
    return model_name


def main() -> None:
    out_dir = ROOT / "model" / "_verify"
    out_dir.mkdir(parents=True, exist_ok=True)

    ck_dir = SPEECH / "checkpoints"
    s1 = load_head(ck_dir / "stage1.pt")
    s2 = {}
    for path in sorted((ck_dir / "stage2").glob("*.pt")):
        model, ck = load_head(path)
        s2[ck["task"]] = (model, ck)
    cfg = s1[1]["encoder"] or {}
    layers, pool = cfg.get("layers", [6, 9, 12]), cfg.get("pool", 1)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    fe, enc = load_encoder(resolve_model_id(cfg.get("model", "microsoft/wavlm-base-plus")), device)

    order = [f"stage1:{c}" for c in s1[1]["columns"]] + [f"stage2:{t}" for t in s2]
    reference = {"order": order, "clips": {}}

    for name, path in CLIPS:
        if not path.is_file():
            print(f"[skip] missing {path}")
            continue
        wav, _ = librosa.load(str(path), sr=SR, mono=True, duration=MAX_SEC)
        np.save(out_dir / f"{name}.npy", wav.astype(np.float32))

        frames = encode(wav, fe, enc, device, layers, pool)
        scores = {}
        p1 = score(s1[0], frames)
        for c, v in zip(s1[1]["columns"], p1):
            scores[f"stage1:{c}"] = float(v)
        for task, (model, _ck) in s2.items():
            scores[f"stage2:{task}"] = float(score(model, frames)[0])

        reference["clips"][name] = {"scores": scores, "seconds": round(len(wav) / SR, 2)}
        top = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:3]
        print(f"{name}: " + ", ".join(f"{k}={v:.4f}" for k, v in top))

    (out_dir / "reference.json").write_text(json.dumps(reference, indent=2))
    print(f"wrote {out_dir / 'reference.json'}")


if __name__ == "__main__":
    main()
