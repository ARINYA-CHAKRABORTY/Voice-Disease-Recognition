"""
finetune_wavlm.py  -  Fix 2 ("The Hard Way"): domain-robust fine-tuning of top WavLM layers.

Unfreezes the top N transformer layers of microsoft/wavlm-base-plus and trains them
jointly on raw .wav clips from the speaker-disjoint TRAIN split with:
  - 6-10s random window cropping (prevents 30s dilution of coughs/stuttering/murmurs)
  - Smartphone mic simulation (random gain, FIR mic EQ tilt, additive noise, frame masking)
  - Domain-balanced sampling across datasets/categories + Focal BCE + joint cardiac CE

Saves a standard HuggingFace encoder directory to checkpoints/wavlm_finetuned/ so:
  1. python src/extract.py --model checkpoints/wavlm_finetuned --name wavlm_ft
  2. python src/train1.py --feats wavlm_ft
  3. python src/train2.py --all-voice --feats wavlm_ft
  4. python src/train2.py --joint-cardiac --feats wavlm_ft
work seamlessly without changing export_onnx.py or Android OnnxScorer.kt.
"""
import argparse
import contextlib
import json
import os
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("HF_HOME", str(ROOT / ".cache" / "huggingface"))

import librosa
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from transformers import AutoFeatureExtractor, WavLMModel

from train1 import (
    Head,
    build_stage1,
    domain_sample_weights,
    masked_focal_bce,
    split_train_val_test,
)
from train2 import CARDIAC_CLASSES

SR = 16000
VOICE_TASKS = [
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
]


def resolve_audio_path(raw_path: str) -> Path:
    p = Path(str(raw_path))
    return p if p.is_absolute() else (ROOT / p)


def augment_waveform(
    wav: np.ndarray,
    rng: np.random.Generator,
    min_sec: float = 6.0,
    max_sec: float = 10.0,
    is_cardiac: bool = False,
) -> np.ndarray:
    """Random 6-10s crop + phone-mic gain/EQ/noise augmentation."""
    target_sec = float(rng.uniform(min_sec, max_sec))
    max_len = int(target_sec * SR)
    if len(wav) > max_len:
        start = int(rng.integers(0, len(wav) - max_len + 1))
        wav = wav[start : start + max_len]

    wav = wav.astype(np.float32, copy=True)

    # Random gain (-6 dB to +6 dB)
    gain = float(10.0 ** (rng.uniform(-6.0, 6.0) / 20.0))
    wav *= gain

    # Phone-mic frequency tilt (keep off for cardiac murmurs so low frequencies survive)
    if not is_cardiac and rng.random() < 0.70:
        if rng.random() < 0.50:
            alpha = float(rng.uniform(0.15, 0.70))
            kernel = np.array([-alpha, 1.0], dtype=np.float32)
        else:
            alpha = float(rng.uniform(0.12, 0.35))
            kernel = np.array([alpha, 1.0 - 2.0 * alpha, alpha], dtype=np.float32)
        wav = np.convolve(wav, kernel, mode="same").astype(np.float32)

    # Mild additive mic floor noise (SNR 18-36 dB)
    if rng.random() < 0.65:
        rms = float(np.sqrt(np.mean(wav * wav) + 1e-8))
        snr_db = float(rng.uniform(18.0, 36.0))
        noise_std = rms / (10.0 ** (snr_db / 20.0))
        wav = wav + (noise_std * rng.standard_normal(len(wav))).astype(np.float32)

    peak = float(np.max(np.abs(wav))) if len(wav) else 0.0
    if peak > 0.98:
        wav = wav * (0.95 / peak)
    return wav


class RawAudioDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        Y_bin: np.ndarray,
        y_cardiac: np.ndarray,
        max_sec: float,
        min_sec: float,
        seed: int = 0,
    ):
        self.paths = [resolve_audio_path(p) for p in df.path.values]
        self.is_cardiac = (df.dataset == "bmd_hs").values
        self.Y_bin = Y_bin.astype(np.float32)
        self.y_cardiac = y_cardiac.astype(np.int64)
        self.max_sec = max_sec
        self.min_sec = min_sec
        self.rng = np.random.default_rng(seed)
        self.cache = {}
        for i, p in enumerate(self.paths):
            try:
                wav, _ = librosa.load(str(p), sr=SR, mono=True, duration=30.0)
            except Exception as exc:
                raise ValueError(f"Cannot decode training audio {p}") from exc
            if len(wav) < SR // 2:
                wav = np.pad(wav, (0, max(SR - len(wav), 0)))
            self.cache[i] = wav

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx: int):
        wav = self.cache[idx].copy()
        wav = augment_waveform(
            wav,
            self.rng,
            min_sec=self.min_sec,
            max_sec=self.max_sec,
            is_cardiac=bool(self.is_cardiac[idx]),
        )
        return wav, self.Y_bin[idx], int(self.y_cardiac[idx])


def make_collate(fe):
    def collate_raw(batch):
        wavs, y_bins, y_cards = zip(*batch)
        inp = fe(list(wavs), sampling_rate=SR, padding=True, return_tensors="pt")
        return (
            inp["input_values"],
            inp["attention_mask"],
            torch.tensor(np.stack(y_bins), dtype=torch.float32),
            torch.tensor(y_cards, dtype=torch.long),
        )

    return collate_raw


def build_multitask_targets(meta: pd.DataFrame):
    """Returns Y_bin (N, 3 + 10) with -1 unknown mask, and y_cardiac (N,) with -1 non-bmd_hs."""
    _, Y1, s1_cols, _ = build_stage1(meta, "stage1")
    covers = {d: set(g.category) - {"healthy"} for d, g in meta.groupby("dataset")}
    d2c = dict(zip(meta.disease, meta.category))
    Y2 = np.full((len(meta), len(VOICE_TASKS)), -1.0, dtype=np.float32)

    for n, r in enumerate(meta.itertuples()):
        for j, task in enumerate(VOICE_TASKS):
            cat = d2c.get(task)
            if r.disease == task:
                Y2[n, j] = 1.0
            elif r.category in (cat, "healthy") and (cat in covers.get(r.dataset, set())):
                Y2[n, j] = 0.0

    card_map = {c: i for i, c in enumerate(CARDIAC_CLASSES)}
    y_card = np.full(len(meta), -1, dtype=np.int64)
    for n, r in enumerate(meta.itertuples()):
        if r.dataset == "bmd_hs" and r.disease in card_map:
            y_card[n] = card_map[r.disease]

    return np.concatenate([Y1, Y2], axis=1), y_card, s1_cols


def apply_frame_mask(X: torch.Tensor, mask: torch.Tensor, rng: np.random.Generator) -> torch.Tensor:
    """SpecAugment-style time span dropout on WavLM hidden states (B, T, L, d)."""
    B, T, _, _ = X.shape
    if T < 10:
        return X
    X = X.clone()
    for b in range(B):
        valid_t = int(mask[b].sum().item())
        if valid_t < 10:
            continue
        for _ in range(2):
            span = int(rng.integers(2, max(3, int(0.10 * valid_t))))
            s0 = int(rng.integers(0, max(1, valid_t - span)))
            X[b, s0 : s0 + span] = 0.0
    return X


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", default=str(ROOT / "data" / "meta.csv"))
    ap.add_argument("--base-model", default="microsoft/wavlm-base-plus")
    ap.add_argument("--out", default=str(ROOT / "checkpoints" / "wavlm_finetuned"))
    ap.add_argument("--layers", type=int, nargs="+", default=[6, 9, 12])
    ap.add_argument("--unfreeze-layers", type=int, default=3, help="top N transformer blocks to unfreeze")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--steps-per-epoch", type=int, default=800)
    ap.add_argument("--bs", type=int, default=6)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr-enc", type=float, default=2e-5)
    ap.add_argument("--lr-head", type=float, default=5e-4)
    ap.add_argument("--min-sec", type=float, default=6.0)
    ap.add_argument("--max-sec", type=float, default=10.0)
    ap.add_argument("--max-pos-weight", type=float, default=8.0)
    ap.add_argument("--holdout", default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cpu":
        print(
            "[warn] CUDA GPU not detected — fine-tuning WavLM on CPU is slow (~2-6 hours for full run).\n"
            "       Tip: use --steps-per-epoch 250 --epochs 2 on CPU or run on an NVIDIA GPU."
        )

    meta = pd.read_csv(args.meta)
    meta["group"] = meta.dataset.astype(str) + "_" + meta.patient_id.astype(str)
    exists_mask = meta.path.map(lambda p: resolve_audio_path(p).is_file())
    if not exists_mask.all():
        raise SystemExit(f"Missing {(~exists_mask).sum()} raw audio files. Restore the dataset before fine-tuning.")
        meta = meta[exists_mask].reset_index(drop=True)

    ext = meta.dataset == args.holdout if args.holdout else pd.Series(False, index=meta.index)
    pool_idx = np.where(~ext)[0]
    tr_i, va_i, te_i = split_train_val_test(pool_idx, meta.group.values, seed=args.seed)
    print(f"WavLM fine-tune split (speaker-disjoint): train={len(tr_i)} val={len(va_i)} test={len(te_i)} dev={dev}")

    Y_bin, y_card, s1_cols = build_multitask_targets(meta)
    tr_df = meta.iloc[tr_i].reset_index(drop=True)
    Y_bin_tr = Y_bin[tr_i]
    y_card_tr = y_card[tr_i]

    fe = AutoFeatureExtractor.from_pretrained(args.base_model)
    if fe.do_normalize or not fe.return_attention_mask:
        raise SystemExit(
            f"Incompatible feature extractor settings: do_normalize={fe.do_normalize}, "
            f"return_attention_mask={fe.return_attention_mask}"
        )

    from extract import load_encoder
    fe, enc = load_encoder(args.base_model, dev)
    for p in enc.parameters():
        p.requires_grad_(False)

    n_blocks = len(enc.encoder.layers)
    unfreeze_from = max(0, n_blocks - args.unfreeze_layers)
    for idx in range(unfreeze_from, n_blocks):
        for p in enc.encoder.layers[idx].parameters():
            p.requires_grad_(True)
    if hasattr(enc.encoder, "layer_norm"):
        for p in enc.encoder.layer_norm.parameters():
            p.requires_grad_(True)

    n_trainable = sum(p.numel() for p in enc.parameters() if p.requires_grad)
    print(f"Unfrozen top {args.unfreeze_layers}/{n_blocks} WavLM layers ({n_trainable / 1e6:.2f}M trainable params)")

    L = len(args.layers)
    bin_head = Head(n_out=Y_bin.shape[1], L=L, stats=True).to(dev)
    card_head = Head(n_out=len(CARDIAC_CLASSES), L=L, stats=True).to(dev)

    pw = [
        min((Y_bin_tr[:, j] == 0).sum() / max((Y_bin_tr[:, j] == 1).sum(), 1), args.max_pos_weight)
        for j in range(Y_bin_tr.shape[1])
    ]
    pos_w = torch.tensor(pw, dtype=torch.float32, device=dev)

    c_mask = y_card_tr >= 0
    if c_mask.any():
        c_counts = np.bincount(y_card_tr[c_mask], minlength=len(CARDIAC_CLASSES)).astype(np.float64)
        cw = torch.tensor(np.clip(c_counts.max() / np.maximum(c_counts, 1.0), 1.0, 6.0), dtype=torch.float32, device=dev)
    else:
        cw = torch.ones(len(CARDIAC_CLASSES), dtype=torch.float32, device=dev)
    ce_card = nn.CrossEntropyLoss(weight=cw, label_smoothing=0.05)

    weights = domain_sample_weights(tr_df, max_ratio=10.0)
    weights = weights / weights.sum()
    n_samples_epoch = args.steps_per_epoch * args.bs

    ds_tr = RawAudioDataset(tr_df, Y_bin_tr, y_card_tr, max_sec=args.max_sec, min_sec=args.min_sec, seed=args.seed)
    collate_fn = make_collate(fe)

    trainable_params = (
        [p for p in enc.parameters() if p.requires_grad]
        + list(bin_head.parameters())
        + list(card_head.parameters())
    )
    opt = torch.optim.AdamW(
        [
            {"params": [p for p in enc.parameters() if p.requires_grad], "lr": args.lr_enc, "weight_decay": 1e-2},
            {"params": list(bin_head.parameters()) + list(card_head.parameters()), "lr": args.lr_head, "weight_decay": 2e-2},
        ]
    )
    total_opt_steps = max((args.epochs * args.steps_per_epoch) // max(args.grad_accum, 1), 1)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_opt_steps)
    use_amp = dev == "cuda"
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    t0 = time.time()
    for ep in range(args.epochs):
        chosen = rng.choice(len(tr_df), size=n_samples_epoch, replace=True, p=weights)
        sampler = torch.utils.data.SubsetRandomSampler(chosen.tolist())
        dl = torch.utils.data.DataLoader(
            ds_tr,
            batch_size=args.bs,
            sampler=sampler,
            collate_fn=collate_fn,
            num_workers=0,
        )
        enc.train()
        bin_head.train()
        card_head.train()
        opt.zero_grad()
        running_loss = 0.0
        n_steps = 0

        for step, (input_values, attn_mask, yb, yc) in enumerate(dl, 1):
            input_values = input_values.to(dev, non_blocking=True)
            attn_mask = attn_mask.to(dev, non_blocking=True)
            yb = yb.to(dev, non_blocking=True)
            yc = yc.to(dev, non_blocking=True)

            amp_ctx = torch.amp.autocast("cuda") if use_amp else contextlib.nullcontext()
            with amp_ctx:
                out = enc(input_values=input_values, attention_mask=attn_mask, output_hidden_states=True)
                hs = out.hidden_states
                X = torch.stack([hs[l] for l in args.layers], dim=2)  # (B, T_f, L, d)
                feat_len = X.shape[1]
                feat_mask = enc._get_feature_vector_attention_mask(feat_len, attn_mask)
                X = apply_frame_mask(X, feat_mask, rng)

                loss_bin = masked_focal_bce(bin_head(X, feat_mask), yb, pos_w, gamma=1.5)
                c_idx = yc >= 0
                if c_idx.any():
                    loss_card = ce_card(card_head(X[c_idx], feat_mask[c_idx]), yc[c_idx])
                    loss = loss_bin + 0.5 * loss_card
                else:
                    loss = loss_bin
                loss_scaled = loss / max(args.grad_accum, 1)

            if scaler is not None:
                scaler.scale(loss_scaled).backward()
            else:
                loss_scaled.backward()

            running_loss += float(loss.item())
            n_steps += 1

            if step % args.grad_accum == 0 or step == len(dl):
                if scaler is not None:
                    scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.5)
                if scaler is not None:
                    scaler.step(opt)
                    scaler.update()
                else:
                    opt.step()
                opt.zero_grad()
                sched.step()

            if step % 100 == 0 or step == len(dl):
                elapsed = time.time() - t0
                print(
                    f"epoch {ep + 1}/{args.epochs}  step {step}/{len(dl)}  "
                    f"loss={running_loss / max(n_steps, 1):.4f}  elapsed={elapsed / 60:.1f}m"
                )

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    enc.eval().cpu()
    enc.save_pretrained(out_dir)
    fe.save_pretrained(out_dir)
    (out_dir / "finetune_info.json").write_text(
        json.dumps(
            {
                "base_model": args.base_model,
                "unfreeze_layers": args.unfreeze_layers,
                "layers": args.layers,
                "s1_cols": s1_cols,
                "voice_tasks": VOICE_TASKS,
                "cardiac_classes": CARDIAC_CLASSES,
                "epochs": args.epochs,
                "steps_per_epoch": args.steps_per_epoch,
                "holdout": args.holdout,
                "seed": args.seed,
            },
            indent=2,
        )
    )
    print(f"Saved fine-tuned WavLM encoder to {out_dir}")
    print("Next step: python src/extract.py --model checkpoints/wavlm_finetuned --name wavlm_ft")


if __name__ == "__main__":
    main()
