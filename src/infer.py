"""
infer.py  -  one audio file -> encoder (once) -> stage 1 category scores -> stage 2 disease scores.

    python src/infer.py recording.wav                 # soft gate: stage 2 runs for categories >= 0.2
    python src/infer.py recording.wav --threshold 0.1
    python src/infer.py recording.wav --all           # ignore the gate, run every disease head

Soft gate on purpose: stage 1 can learn "which dataset" instead of "which disease", so it should not
be allowed to silently hide a disease. Compare --all vs gated on held-out data to see if the gate helps.

Each disease result carries the evidence it was trained with (val AUC, baseline, EXTERNAL AUC).
A disease with no external AUC is unproven - treat its score accordingly.
Output is research output, not a diagnosis.
"""
import argparse
import json
from pathlib import Path

import librosa
import torch

from extract import SR, encode, load_encoder
from train1 import Head

ROOT = Path(__file__).resolve().parent.parent


def load_head(path):
    ck = torch.load(path, map_location="cpu")
    stats = ck.get("arch", "v1") == "v2"
    m = Head(ck["n_out"], ck["n_layers"], stats=stats)
    m.load_state_dict(ck["state"])
    return m.eval(), ck


@torch.no_grad()
def score(model, frames):
    X = frames.float().permute(1, 0, 2)[None]  # (1, T, L, d)
    mask = torch.ones(1, X.shape[1], dtype=torch.bool)
    return torch.sigmoid(model(X, mask))[0]


def evidence(ck):
    ext = ck.get("external_auc")
    return {
        "val_auc": round(ck["val_auc"], 3),
        "test_auc": None if ck.get("test_auc") is None else round(ck["test_auc"], 3),
        "baseline_auc": None if ck.get("baseline_auc") is None else round(ck["baseline_auc"], 3),
        "external_auc": None if ext is None else round(ext, 3),
        "tier": "externally tested" if ext is not None else "UNPROVEN (no external test)",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("audio")
    ap.add_argument("--threshold", type=float, default=0.2)
    ap.add_argument("--all", action="store_true", help="skip the stage-1 gate")
    args = ap.parse_args()

    ck_dir = ROOT / "checkpoints"
    s1_path = ck_dir / "stage1.pt"
    s2_paths = sorted((ck_dir / "stage2").glob("*.pt"))
    if not s2_paths and not s1_path.exists():
        raise SystemExit("No checkpoints found. Train first: python src/train1.py then src/train2.py <disease>")

    s1 = load_head(s1_path) if s1_path.exists() else None
    s2 = [load_head(p) for p in s2_paths]
    cfg = (s1[1] if s1 else s2[0][1])["encoder"] or {}
    model_name = cfg.get("model", "microsoft/wavlm-base-plus")
    layers, pool, max_sec = cfg.get("layers", [6, 9, 12]), cfg.get("pool", 1), cfg.get("max_sec", 30.0)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    fe, enc = load_encoder(model_name, dev)
    wav, _ = librosa.load(args.audio, sr=SR, mono=True, duration=max_sec)
    frames = encode(wav, fe, enc, dev, layers, pool)  # encoder runs ONCE

    result = {"file": args.audio, "stage1": None, "stage2": {}}
    open_cats = None
    if s1 and not args.all:
        p = score(s1[0], frames)
        cat_scores = {c: round(float(v), 3) for c, v in zip(s1[1]["columns"], p)}
        result["stage1"] = {"scores": cat_scores, "evidence": evidence(s1[1])}
        open_cats = {c for c, v in cat_scores.items() if v >= args.threshold}
        result["stage1"]["categories_passed"] = sorted(open_cats)

    for model, ck in s2:
        if open_cats is not None and ck["category"] not in open_cats:
            continue
        result["stage2"][ck["task"]] = {
            "category": ck["category"],
            "score": round(float(score(model, frames)[0]), 3),
            "evidence": evidence(ck),
        }

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
