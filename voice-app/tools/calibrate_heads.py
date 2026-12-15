"""
calibrate_heads.py - Clean held-out validation calibration (Fix 4).

Key fixes over the legacy script:
  1. Uses the exact 3-way speaker-disjoint split (train / val / test) from train1.py.
  2. Fits (scale, bias) strictly on VAL (never peeking at TRAIN or TEST).
  3. Fits within-domain (matched healthy + same-category controls) WITHOUT cross-corpus
     minimum-bias clamping (-15.08) that capped Parkinson's at 0.22 (22/100).
  4. Handles joint-cardiac checkpoints strictly inside bmd_hs.
  5. Reports unbiased TEST split AUROC, AUPRC, TPR@0.35, TPR@0.65, and FPR_healthy@0.35.

Usage:
  python tools/calibrate_heads.py --candidate          # calibrate model/candidate/heads.json
  python tools/calibrate_heads.py                      # calibrate model/heads.json + assets/heads.json
"""
import argparse
import json
import math
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SPEECH = Path(os.environ.get("SPEECH_DISEASE_DIR", (ROOT.parent if (ROOT.parent / "src" / "infer.py").is_file() else ROOT.parent / "speech-disease"))).resolve()
sys.path.insert(0, str(SPEECH / "src"))

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

from infer import load_head
from train1 import (
    DS,
    build_stage1,
    collate,
    ensure_fast_cache,
    predict,
    split_train_val_test,
)
from train2 import CARDIAC_CLASSES, build_stage2


def logit(p):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    return np.log(p / (1.0 - p))


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


def logit_scalar(p: float) -> float:
    return math.log(p / (1.0 - p))


def fit_head_calibration(
    z_pos: np.ndarray,
    z_in_neg: np.ndarray,
    z_in_healthy: np.ndarray | None = None,
    target_h_p90: float = 0.32,
    target_h_p95: float = 0.44,
    min_pos_median: float = 0.52,
) -> dict:
    """Fit Platt (scale, bias) strictly on in-domain val logits, aligning to 0.35 / 0.65."""
    if len(z_pos) < 2 or len(z_in_neg) < 2:
        med_neg = float(np.median(z_in_neg)) if len(z_in_neg) else 0.0
        return {"scale": 1.0, "bias": round(logit_scalar(0.30) - med_neg, 4), "val_auc": float("nan")}

    y_all = np.concatenate([np.ones(len(z_pos)), np.zeros(len(z_in_neg))])
    z_all = np.concatenate([z_pos, z_in_neg])
    auc = float(roc_auc_score(y_all, z_all))

    if auc < 0.55 or len(np.unique(z_pos)) < 2:
        scale = 1.0
        b_platt = logit_scalar(0.30) - float(np.quantile(z_in_neg, 0.85))
    else:
        lr = LogisticRegression(class_weight="balanced", max_iter=1000)
        lr.fit(z_all[:, None], y_all)
        raw_coef = float(lr.coef_[0, 0])
        raw_int = float(lr.intercept_[0])
        if raw_coef > 1e-6:
            scale = float(np.clip(raw_coef, 0.45, 2.5))
            b_platt = raw_int * (scale / raw_coef)
        else:
            scale = 1.0
            b_platt = -float(np.median(z_in_neg))

    h_ref = z_in_healthy if (z_in_healthy is not None and len(z_in_healthy) >= 5) else z_in_neg
    q90, q95 = np.quantile(h_ref, [0.90, 0.95])
    b_spec = min(
        logit_scalar(target_h_p90) - scale * float(q90),
        logit_scalar(target_h_p95) - scale * float(q95),
    )

    bias = b_platt
    if b_spec < bias:
        if auc >= 0.62:
            # Never push a strong head's positive median into a sub-threshold ceiling.
            b_floor = logit_scalar(min_pos_median) - scale * float(np.median(z_pos))
            bias = max(b_spec, min(bias, b_floor))
        else:
            bias = b_spec

    return {
        "scale": round(float(scale), 4),
        "bias": round(float(bias), 4),
        "val_auc": round(auc, 4),
    }


def eval_scores(model, df, feats_dir, packed_idx, dev):
    ds = DS(df, np.zeros((len(df), 1), dtype=np.float32), feats_dir, packed_idx)
    dl = torch.utils.data.DataLoader(ds, batch_size=32, shuffle=False, collate_fn=collate)
    _, pv = predict(model.to(dev), dl, dev)
    return pv


def summarize_split(z_pos: np.ndarray, z_neg: np.ndarray, z_h: np.ndarray, cal: dict, alert_th: float = 0.35):
    scale, bias = cal["scale"], cal["bias"]
    p_pos = sigmoid(scale * z_pos + bias) if len(z_pos) else np.array([])
    p_neg = sigmoid(scale * z_neg + bias) if len(z_neg) else np.array([])
    p_h = sigmoid(scale * z_h + bias) if len(z_h) else np.array([])

    auc = float("nan")
    auprc = float("nan")
    if len(p_pos) and len(p_neg):
        yt = np.concatenate([np.ones(len(p_pos)), np.zeros(len(p_neg))])
        yp = np.concatenate([p_pos, p_neg])
        if len(np.unique(yt)) == 2:
            auc = float(roc_auc_score(yt, yp))
            auprc = float(average_precision_score(yt, yp))

    tpr35 = float((p_pos >= alert_th).mean() * 100.0) if len(p_pos) else float("nan")
    tpr65 = float((p_pos >= 0.65).mean() * 100.0) if len(p_pos) else float("nan")
    fpr_h = float((p_h >= alert_th).mean() * 100.0) if len(p_h) else float("nan")
    return {
        "auc": auc,
        "auprc": auprc,
        "tpr35": tpr35,
        "tpr65": tpr65,
        "fpr_h": fpr_h,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--feats", default=None, help="feats/<name> folder (defaults to stage1.pt encoder feats)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--holdout", default=None)
    ap.add_argument("--candidate", action="store_true", help="update model/candidate/heads.json instead of model/heads.json")
    args = ap.parse_args()

    ck_dir = SPEECH / "checkpoints"
    s1_model, s1_ck = load_head(ck_dir / "stage1.pt")
    feats_name = args.feats or s1_ck.get("feats", "wavlm_base_plus")
    feats_dir = SPEECH / "feats" / feats_name
    if not feats_dir.is_dir():
        raise SystemExit(f"Feature directory not found: {feats_dir}")

    meta = pd.read_csv(SPEECH / "data" / "meta.csv")
    meta["fid"] = meta.index
    meta = meta[meta.fid.map(lambda f: (feats_dir / f"{f}.pt").exists())].reset_index(drop=True)
    meta["group"] = meta.dataset.astype(str) + "_" + meta.patient_id.astype(str)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    L = int(s1_ck.get("n_layers", 3))
    packed_idx, _ = ensure_fast_cache(feats_dir, meta.fid.values, L=L)
    print(f"Calibrating using feats={feats_name}  device={dev}  seed={args.seed}")

    # ---- Stage 1 calibration (fit strictly on val, report on test) ----
    sub1, Y1, cols1, _ = build_stage1(meta, "stage1", seed=args.seed)
    pool1 = np.where(sub1.dataset != args.holdout)[0] if args.holdout else np.arange(len(sub1))
    _, va1, te1 = split_train_val_test(pool1, sub1.group.values, seed=args.seed)

    def _eval_stage1_split(idx):
        df = sub1.iloc[idx].reset_index(drop=True)
        y = Y1[idx]
        p = eval_scores(s1_model, df, feats_dir, packed_idx, dev)
        return df, y, logit(p)

    df1_va, Y1_va, Z1_va = _eval_stage1_split(va1)
    df1_te, Y1_te, Z1_te = _eval_stage1_split(te1)

    stage1_calib = {}
    print("\n=== Stage 1 Calibration (fit=VAL, verified=TEST) ===")
    for ci, col in enumerate(cols1):
        m_pos_v = Y1_va[:, ci] == 1
        m_neg_v = Y1_va[:, ci] == 0
        m_h_v = m_neg_v & (df1_va.disease.values == "healthy")
        if col == "cardiac":
            m_h_v = m_neg_v & (df1_va.dataset.values == "bmd_hs") & (df1_va.disease.values == "healthy")
        cal = fit_head_calibration(
            Z1_va[m_pos_v, ci],
            Z1_va[m_neg_v, ci],
            Z1_va[m_h_v, ci],
            target_h_p90=0.34,
            target_h_p95=0.45,
            min_pos_median=0.55,
        )
        stage1_calib[col] = {"scale": cal["scale"], "bias": cal["bias"]}

        m_pos_t = Y1_te[:, ci] == 1
        m_neg_t = Y1_te[:, ci] == 0
        m_h_t = m_neg_t & (df1_te.disease.values == "healthy")
        st = summarize_split(Z1_te[m_pos_t, ci], Z1_te[m_neg_t, ci], Z1_te[m_h_t, ci], cal, alert_th=0.40)
        print(
            f"  stage1:{col:12s} | scale={cal['scale']:5.3f} bias={cal['bias']:6.3f} | "
            f"TEST AUC={st['auc']:.3f} AUPRC={st['auprc']:.3f} | "
            f"pos>=0.40={st['tpr35']:.1f}% healthy>=0.40={st['fpr_h']:.1f}%"
        )

    # ---- Stage 2 calibration (fit strictly on val, report on test) ----
    stage2_calib = {}
    print("\n=== Stage 2 Calibration (fit=VAL, verified=TEST) ===")

    # Pre-split cardiac once so all 5 valve heads share identical bmd_hs val/test speakers
    sub_card = meta[(meta.dataset == "bmd_hs") & (meta.disease.isin(CARDIAC_CLASSES))].reset_index(drop=True)
    _, va_card_i, te_card_i = split_train_val_test(np.arange(len(sub_card)), sub_card.group.values, seed=args.seed)

    for p in sorted((ck_dir / "stage2").glob("*.pt")):
        model, ck = load_head(p)
        task = ck["task"]
        cat = ck["category"]

        if cat == "cardiac":
            df_va = sub_card.iloc[va_card_i].reset_index(drop=True)
            df_te = sub_card.iloc[te_card_i].reset_index(drop=True)
            y_va = (df_va.disease.values == task).astype(np.float32)
            y_te = (df_te.disease.values == task).astype(np.float32)
            z_va = logit(eval_scores(model, df_va, feats_dir, packed_idx, dev)[:, 0])
            z_te = logit(eval_scores(model, df_te, feats_dir, packed_idx, dev)[:, 0])

            m_pos_v = y_va == 1
            m_h_v = df_va.disease.values == "healthy"
            # Compare against bmd_hs healthy + other valves in val
            m_neg_v = y_va == 0
            cal = fit_head_calibration(
                z_va[m_pos_v],
                z_va[m_neg_v],
                z_va[m_h_v],
                target_h_p90=0.33,
                target_h_p95=0.45,
                min_pos_median=0.52,
            )

            m_pos_t = y_te == 1
            m_neg_t = y_te == 0
            m_h_t = df_te.disease.values == "healthy"
            st = summarize_split(z_te[m_pos_t], z_te[m_neg_t], z_te[m_h_t], cal, alert_th=0.35)
        else:
            sub, Y, _, _ = build_stage2(meta, task, seed=args.seed)
            pool_i = np.where(sub.dataset != args.holdout)[0] if args.holdout else np.arange(len(sub))
            _, va_i, te_i = split_train_val_test(pool_i, sub.group.values, seed=args.seed)

            df_va = sub.iloc[va_i].reset_index(drop=True)
            df_te = sub.iloc[te_i].reset_index(drop=True)
            y_va = Y[va_i, 0]
            y_te = Y[te_i, 0]

            pos_datasets = set(sub.loc[Y[:, 0] == 1, "dataset"].unique())
            z_va = logit(eval_scores(model, df_va, feats_dir, packed_idx, dev)[:, 0])
            z_te = logit(eval_scores(model, df_te, feats_dir, packed_idx, dev)[:, 0])

            m_pos_v = y_va == 1
            m_in_neg_v = (y_va == 0) & df_va.dataset.isin(pos_datasets).values
            m_in_h_v = (df_va.disease.values == "healthy") & df_va.dataset.isin(pos_datasets).values
            neg_v = z_va[m_in_neg_v] if m_in_neg_v.sum() >= 5 else z_va[y_va == 0]
            h_v = z_va[m_in_h_v] if m_in_h_v.sum() >= 5 else z_va[df_va.disease.values == "healthy"]

            cal = fit_head_calibration(
                z_va[m_pos_v],
                neg_v,
                h_v,
                target_h_p90=0.31,
                target_h_p95=0.43,
                min_pos_median=0.55,
            )

            m_pos_t = y_te == 1
            m_in_neg_t = (y_te == 0) & df_te.dataset.isin(pos_datasets).values
            m_h_t = df_te.disease.values == "healthy"
            neg_t = z_te[m_in_neg_t] if m_in_neg_t.sum() >= 5 else z_te[y_te == 0]
            st = summarize_split(z_te[m_pos_t], neg_t, z_te[m_h_t], cal, alert_th=0.35)

        stage2_calib[task] = {"scale": cal["scale"], "bias": cal["bias"]}
        print(
            f"  {task:20s} | scale={cal['scale']:5.3f} bias={cal['bias']:6.3f} | "
            f"TEST AUC={st['auc']:.3f} AUPRC={st['auprc']:.3f} | "
            f"pos>=0.35={st['tpr35']:.1f}% pos>=0.65={st['tpr65']:.1f}% healthy>=0.35={st['fpr_h']:.1f}%"
        )

    targets = (
        [ROOT / "model" / "candidate" / "heads.json"]
        if args.candidate
        else [
            ROOT / "model" / "heads.json",
            ROOT / "android" / "app" / "src" / "main" / "assets" / "heads.json",
        ]
    )
    updated = 0
    for heads_path in targets:
        if not heads_path.is_file():
            continue
        meta_json = json.loads(heads_path.read_text(encoding="utf-8"))
        meta_json["stage1_calibration"] = stage1_calib
        for h in meta_json["heads"]:
            t = h["task"]
            if t in stage2_calib:
                h["calibration"] = stage2_calib[t]
        heads_path.write_text(json.dumps(meta_json, indent=2), encoding="utf-8")
        print(f"Updated {heads_path}")
        updated += 1
    if updated == 0:
        raise SystemExit(f"No heads.json found at targets: {targets}. Run export_onnx.py --for-calibration first.")

    # ---- Optional sanity check on reference clips if present ----
    ref_path = ROOT / "model" / "_verify" / "reference.json"
    if ref_path.is_file():
        ref = json.loads(ref_path.read_text(encoding="utf-8"))
        print("\n=== Calibrated Reference Clips (on current reference.json) ===")
        for name, clip in ref["clips"].items():
            cal_s1 = {}
            cal_s2 = {}
            for k, v in clip["scores"].items():
                kind, key = k.split(":", 1)
                c = stage1_calib.get(key) if kind == "stage1" else stage2_calib.get(key)
                pv = float(sigmoid(c["scale"] * logit(v) + c["bias"])) if c else v
                if kind == "stage1":
                    cal_s1[key] = round(pv, 3)
                else:
                    cal_s2[key] = round(pv, 3)
            top4 = sorted(cal_s2.items(), key=lambda kv: kv[1], reverse=True)[:4]
            print(f"  {name:16s} | s1={cal_s1} | top4={top4}")


if __name__ == "__main__":
    main()
