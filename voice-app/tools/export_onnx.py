"""
export_onnx.py - fuse the WavLM encoder and all trained heads into ONE ONNX file.

Run once on the laptop. The Android app then runs this file offline with onnxruntime.

Standard retrain -> calibrate -> verify -> promote workflow:
    cd "unscripted voice app"
    # 1. Export newly trained checkpoints to model/candidate/ ready for calibration:
    PYTHONPATH="../speech-disease/src" ../speech-disease/.venv/Scripts/python.exe tools/export_onnx.py --for-calibration
    # 2. Calibrate on held-out val split & evaluate on disjoint test split:
    PYTHONPATH="../speech-disease/src" ../speech-disease/.venv/Scripts/python.exe tools/calibrate_heads.py --candidate
    # 3. Promote calibrated candidate -> model/, android assets/heads.json, and model/verified.json:
    PYTHONPATH="../speech-disease/src" ../speech-disease/.venv/Scripts/python.exe tools/export_onnx.py --promote
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SPEECH = Path(os.environ.get("SPEECH_DISEASE_DIR", (ROOT.parent if (ROOT.parent / "src" / "infer.py").is_file() else ROOT.parent / "speech-disease"))).resolve()
sys.path.insert(0, str(SPEECH / "src"))
os.environ.setdefault("HF_HOME", str(SPEECH / ".cache" / "huggingface"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import torch
from transformers import WavLMModel

from biomarkers import DISEASE_INFO
from infer import load_head

OUT_DIR = ROOT / "model" / "candidate"
SR = 16000


def resolve_model_id(model_name: str) -> str:
    p = Path(model_name)
    if not p.is_absolute() and (SPEECH / p).exists():
        return str((SPEECH / p).resolve())
    return model_name


class Fused(torch.nn.Module):
    """Waveform -> (stage1 sigmoid probs, every stage2 sigmoid score) in one graph."""

    def __init__(self, encoder, s1, heads, layers, pool):
        super().__init__()
        self.encoder = encoder
        self.s1 = s1
        self.heads = torch.nn.ModuleList([h for h, _ in heads])
        self.layers = list(layers)
        self.pool = int(pool)

    def _encode(self, input_values):
        attention_mask = torch.ones_like(input_values, dtype=torch.long)
        out = self.encoder(
            input_values=input_values, attention_mask=attention_mask, output_hidden_states=True
        )
        hs = out.hidden_states
        x = torch.stack([hs[l][0] for l in self.layers])  # (L, T, 768)
        if self.pool > 1:
            x = torch.nn.functional.avg_pool1d(
                x.permute(0, 2, 1), self.pool, self.pool, ceil_mode=True
            ).permute(0, 2, 1)
        return x.half().float()

    @staticmethod
    def _head(head, frames):
        x = frames.permute(1, 0, 2)[None]  # (1, T, L, d)
        mask = torch.ones(1, x.shape[1], dtype=torch.bool)
        return torch.sigmoid(head(x, mask))[0]

    def forward(self, input_values):
        frames = self._encode(input_values)
        parts = []
        if self.s1 is not None:
            parts.append(self._head(self.s1, frames))
        for head in self.heads:
            parts.append(self._head(head, frames))
        return torch.cat(parts)


def file_sha256(path: Path) -> str:
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def promote_candidate() -> None:
    cand_onnx = OUT_DIR / "voice_vital.onnx"
    cand_heads = OUT_DIR / "heads.json"
    if not cand_onnx.is_file() or not cand_heads.is_file():
        raise SystemExit(f"Missing candidate files in {OUT_DIR}. Run export_onnx.py --for-calibration first.")

    meta = json.loads(cand_heads.read_text(encoding="utf-8"))
    onnx_digest = file_sha256(cand_onnx)
    if meta.get("sha256") != onnx_digest:
        raise RuntimeError("Candidate heads.json sha256 does not match candidate voice_vital.onnx")

    s1_cal = meta.get("stage1_calibration", {})
    if set(s1_cal) != set(meta.get("stage1_columns", [])):
        raise RuntimeError("Candidate stage1_calibration is missing or incomplete. Run calibrate_heads.py --candidate first.")
    for h in meta.get("heads", []):
        if "calibration" not in h:
            raise RuntimeError(f"Candidate head {h.get('task')} has no calibration. Run calibrate_heads.py --candidate first.")

    model_dir = ROOT / "model"
    assets_heads = ROOT / "android" / "app" / "src" / "main" / "assets" / "heads.json"
    shutil.copy2(cand_onnx, model_dir / "voice_vital.onnx")
    shutil.copy2(cand_heads, model_dir / "heads.json")
    assets_heads.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(cand_heads, assets_heads)

    ck_dir = SPEECH / "checkpoints"
    verified = {"stage1.pt": file_sha256(ck_dir / "stage1.pt")}
    for p in sorted((ck_dir / "stage2").glob("*.pt")):
        verified[p.relative_to(ck_dir).as_posix()] = file_sha256(p)
    verified["onnx"] = onnx_digest
    verified["metadata"] = file_sha256(model_dir / "heads.json")
    (model_dir / "verified.json").write_text(json.dumps(verified, indent=2), encoding="utf-8")

    print(f"Promoted candidate -> {model_dir / 'voice_vital.onnx'}")
    print(f"Synced heads.json -> {model_dir / 'heads.json'} & {assets_heads}")
    print(f"Updated {model_dir / 'verified.json'} ({len(verified)} entries)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--for-calibration", action="store_true", help="export new candidate with identity calibration ready for calibrate_heads.py --candidate")
    ap.add_argument("--promote", action="store_true", help="promote calibrated model/candidate/ -> model/, assets/heads.json, and verified.json")
    args = ap.parse_args()

    if args.promote:
        promote_candidate()
        return

    ck_dir = SPEECH / "checkpoints"
    s1 = load_head(ck_dir / "stage1.pt")
    heads = [load_head(p) for p in sorted((ck_dir / "stage2").glob("*.pt"))]
    cfg = s1[1]["encoder"] or {}
    layers = cfg.get("layers", [6, 9, 12])
    pool = cfg.get("pool", 1)
    model_name = resolve_model_id(cfg.get("model", "microsoft/wavlm-base-plus"))

    print(f"encoder={model_name} layers={layers} pool={pool} heads={len(heads)}")
    encoder = WavLMModel.from_pretrained(model_name).eval()
    for p in encoder.parameters():
        p.requires_grad_(False)

    fused = Fused(encoder, s1[0], heads, layers, pool).eval()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    onnx_path = OUT_DIR / "voice_vital.onnx"
    dummy = torch.zeros(1, SR * 2)  # 2 s, dynamic length

    torch.onnx.export(
        fused,
        (dummy,),
        str(onnx_path),
        input_names=["input_values"],
        output_names=["scores"],
        dynamic_axes={"input_values": {1: "samples"}, "scores": {0: "heads"}},
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )

    digest = file_sha256(onnx_path)
    meta = {
        "sha256": digest,
        "sample_rate": SR,
        "layers": layers,
        "pool": pool,
        "stage1_columns": list(s1[1]["columns"]),
        "stage1_evidence": {
            "val_auc": s1[1]["val_auc"],
            "test_auc": s1[1].get("test_auc"),
            "baseline_auc": s1[1].get("baseline_auc"),
            "external_auc": s1[1].get("external_auc"),
            "tier": "externally tested" if s1[1].get("external_auc") is not None
            else "UNPROVEN (no external test)",
        },
        "heads": [
            {
                "task": ck["task"],
                "category": ck["category"],
                "val_auc": ck["val_auc"],
                "test_auc": ck.get("test_auc"),
                "baseline_auc": ck.get("baseline_auc"),
                "external_auc": ck.get("external_auc"),
                "tier": "externally tested" if ck.get("external_auc") is not None
                else "UNPROVEN (no external test)",
            }
            for _, ck in heads
        ],
        "order": [f"stage1:{c}" for c in s1[1]["columns"]]
        + [f"stage2:{ck['task']}" for _, ck in heads],
        "disease_info": {task: DISEASE_INFO.get(task, {}) for task in
                         [c for c in s1[1]["columns"]] + [ck["task"] for _, ck in heads]},
        "file": onnx_path.name,
        "size_mb": round(onnx_path.stat().st_size / (1024 * 1024), 1),
    }

    heads_path = OUT_DIR / "heads.json"
    previous = ROOT / "model" / "heads.json"
    copied_old = False
    if previous.is_file():
        old_meta = json.loads(previous.read_text(encoding="utf-8"))
        if old_meta.get("sha256") == digest:
            if "stage1_calibration" in old_meta:
                meta["stage1_calibration"] = old_meta["stage1_calibration"]
            old_cal = {h["task"]: h["calibration"] for h in old_meta.get("heads", []) if "calibration" in h}
            for h in meta["heads"]:
                if h["task"] in old_cal:
                    h["calibration"] = old_cal[h["task"]]
            copied_old = True
        elif not args.for_calibration:
            raise RuntimeError(
                "Candidate has no verified calibration. Pass --for-calibration, then run calibrate_heads.py --candidate."
            )

    if not copied_old:
        meta["stage1_calibration"] = {c: {"scale": 1.0, "bias": 0.0} for c in meta["stage1_columns"]}
        for h in meta["heads"]:
            h["calibration"] = {"scale": 1.0, "bias": 0.0}

    heads_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"wrote {onnx_path} ({meta['size_mb']} MB)")
    print(f"wrote {heads_path}")
    if not copied_old:
        print("NEXT: run calibrate_heads.py --candidate, then export_onnx.py --promote")


if __name__ == "__main__":
    main()
