"""
extract.py  -  audio -> saved WavLM frames.  Run ONCE per encoder.

    python src/extract.py                       # defaults: wavlm-base-plus, layers 6/9/12
    python src/extract.py --pool 5              # average every 5 frames (5x less disk)
    python src/extract.py --layers 4 8 12 --name wavlm_l4_8_12

Reads  data/meta.csv  (needs a `path` column; row number = feature id).
Writes feats/<name>/<row_id>.pt   (fp16 tensor, shape (n_layers, frames, 768))
       feats/<name>/config.json   (model/layers/pool/max_sec, so train + infer stay in sync)

Safe to re-run: files that already exist are skipped, so you can resume after a crash.
"""
import argparse
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")
os.environ.setdefault("HF_HOME", str(ROOT / ".cache" / "huggingface"))

import librosa
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoFeatureExtractor, WavLMModel

SR = 16000


def load_encoder(model_name, device):
    local = Path(model_name)
    if not local.is_absolute() and (ROOT / local).is_dir():
        model_name = str((ROOT / local).resolve())
    fe = AutoFeatureExtractor.from_pretrained(model_name)
    enc = WavLMModel.from_pretrained(model_name).to(device).eval()
    return fe, enc


@torch.no_grad()
def encode(wav, fe, enc, device, layers, pool=1):
    """wav: 1-D float numpy array at 16 kHz -> fp16 CPU tensor (n_layers, frames, 768)."""
    inp = fe(wav, sampling_rate=SR, return_tensors="pt").to(device)
    hs = enc(**inp, output_hidden_states=True).hidden_states
    x = torch.stack([hs[l][0] for l in layers])  # (L, T, 768)
    if pool > 1:
        x = F.avg_pool1d(x.permute(0, 2, 1), pool, pool, ceil_mode=True).permute(0, 2, 1)
    return x.half().cpu()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", default=str(ROOT / "data" / "meta.csv"))
    ap.add_argument("--model", default="microsoft/wavlm-base-plus")
    ap.add_argument("--layers", type=int, nargs="+", default=[6, 9, 12])
    ap.add_argument("--max-sec", type=float, default=30.0, help="crop longer recordings")
    ap.add_argument("--pool", type=int, default=1, help="average every N frames before saving")
    ap.add_argument("--name", default="wavlm_base_plus", help="folder name under feats/")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = ROOT / "feats" / args.name
    out.mkdir(parents=True, exist_ok=True)
    config = {"model": args.model, "layers": args.layers,
              "pool": args.pool, "max_sec": args.max_sec}
    config_path = out / "config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise SystemExit("Feature configuration changed. Choose a new --name.")
    config_path.write_text(json.dumps(config, indent=2))

    meta = pd.read_csv(args.meta)
    fe, enc = load_encoder(args.model, device)
    print(f"device={device}  clips={len(meta)}  out={out}")

    done = skipped = failed = 0
    for i, row in meta.iterrows():
        dst = out / f"{i}.pt"
        if dst.exists():
            skipped += 1
            continue
        try:
            audio_path = Path(row.path)
            if not audio_path.is_absolute():
                audio_path = ROOT / audio_path
            wav, _ = librosa.load(str(audio_path), sr=SR, mono=True, duration=args.max_sec)
            if len(wav) < SR // 10:
                raise ValueError("audio shorter than 0.1 s")
            torch.save(encode(wav, fe, enc, device, args.layers, args.pool), dst)
            done += 1
        except Exception as e:  # keep going; one bad file should not kill a 6-hour run
            failed += 1
            print(f"[skip] row {i} {row.path}: {e}")
        if (i + 1) % 50 == 0:
            print(f"{i + 1}/{len(meta)}  new={done} cached={skipped} failed={failed}")

    print(f"finished. new={done} cached={skipped} failed={failed}")
    if failed:
        print("Rows that failed have no .pt file; train.py drops them automatically.")


if __name__ == "__main__":
    main()
