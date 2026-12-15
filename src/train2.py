"""
train2.py  -  STAGE 2: which disease inside its category.

    python src/train2.py parkinsons
    python src/train2.py --all-voice                 # train all 10 voice heads with matched negatives
    python src/train2.py --joint-cardiac             # train all 5 cardiac valve heads jointly on bmd_hs
    python src/train2.py depression --holdout daicwoz

Upgrades (Fix 1 & Fix 3):
  - Voice heads: pairs positives primarily with IN-DOMAIN healthy + same-category controls,
    capping unmatched out-of-domain healthy rows so 25k Coswara rows never drown 30 MDVR-KCL rows.
  - Cardiac heads: trains a 6-class joint classifier strictly inside bmd_hs (never mixing
    speech as cardiac negatives), then exports each valve's log-odds vs healthy (W_k - W_healthy)
    as a standard Head(n_out=1) checkpoint so ONNX/Android/backend stay 100% compatible.
"""
import argparse
from pathlib import Path
import json

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, roc_auc_score

from train1 import (
    ROOT,
    BucketBatchSampler,
    Head,
    add_common_args,
    baseline_aucs,
    collate,
    ensure_fast_cache,
    load_meta_and_feats,
    mean_auc,
    predict,
    split_train_val_test,
    DS,
)

CARDIAC_CLASSES = [
    "healthy",
    "aortic_regurgitation",
    "aortic_stenosis",
    "mitral_regurgitation",
    "mitral_stenosis",
    "multi_valvular",
]


def build_stage2(meta, task, seed=0):
    d2c = dict(zip(meta.disease, meta.category))
    if task not in d2c or task == "healthy":
        raise SystemExit(f"Unknown disease '{task}'. In meta.csv: {sorted(set(d2c) - {'healthy'})}")
    cat = d2c[task]
    if cat == "cardiac":
        raise SystemExit("Use --joint-cardiac for cardiac valve heads so they compete jointly within bmd_hs.")

    pos_df = meta[meta.disease == task].copy()
    pos_datasets = set(pos_df.dataset.unique())

    # Same-category competing diseases + healthy controls from the SAME datasets as positives
    in_dom_neg = meta[
        (meta.disease != task)
        & (meta.category.isin([cat, "healthy"]))
        & (meta.dataset.isin(pos_datasets))
    ].copy()

    # Cap out-of-domain healthy controls stratified by dataset so they teach broad voice
    # specificity without creating a 922:1 dataset-detection shortcut.
    out_dom_healthy = meta[
        (meta.category == "healthy") & (~meta.dataset.isin(pos_datasets))
    ]
    out_cap_total = max(len(pos_df) * 3, min(len(in_dom_neg) * 2, 2400))
    out_parts = []
    if len(out_dom_healthy) and out_cap_total > 0:
        groups = list(out_dom_healthy.groupby("dataset"))
        per_ds = max(out_cap_total // max(len(groups), 1), 1)
        for _, g in groups:
            out_parts.append(g.sample(n=min(len(g), per_ds), random_state=seed))
    out_df = pd.concat(out_parts, ignore_index=True) if out_parts else out_dom_healthy.iloc[:0]

    sub = pd.concat([pos_df, in_dom_neg, out_df], ignore_index=True).drop_duplicates(subset=["fid"]).reset_index(drop=True)
    Y = (sub.disease == task).astype(np.float32).values[:, None]
    return sub, Y, [task], {
        "category": cat,
        "use_domain_sampler": True,
        "epoch_size": max(len(pos_df) * 8, min(len(sub), 4000)),
    }


def train_joint_cardiac(args):
    torch.manual_seed(args.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    meta, feats_dir, cfg = load_meta_and_feats(args)

    sub = meta[
        (meta.dataset == "bmd_hs") & (meta.disease.isin(CARDIAC_CLASSES))
    ].reset_index(drop=True)
    if len(sub) == 0:
        raise SystemExit("No bmd_hs cardiac rows found in meta.csv")

    cls_to_id = {c: i for i, c in enumerate(CARDIAC_CLASSES)}
    y_cls = sub.disease.map(cls_to_id).astype(np.int64).values

    pool_idx = np.arange(len(sub))
    tr_i, va_i, te_i = split_train_val_test(pool_idx, sub.group.values, seed=args.seed)
    print(f"task=joint_cardiac (6 classes)  train={len(tr_i)} val={len(va_i)} test={len(te_i)}  device={dev}")

    L = len(cfg.get("layers", [6, 9, 12]))
    packed_idx, _ = ensure_fast_cache(feats_dir, sub.fid.values, L=L)

    # Balanced class weights (capped) so rare valves compete fairly against healthy & multi_valvular
    counts = np.bincount(y_cls[tr_i], minlength=len(CARDIAC_CLASSES)).astype(np.float64)
    raw_cw = counts.max() / np.maximum(counts, 1.0)
    cw = torch.tensor(np.clip(raw_cw, 1.0, 6.0), dtype=torch.float32, device=dev)
    sample_w = np.clip(raw_cw[y_cls[tr_i]], 1.0, 6.0)

    def make_loader(idx, shuffle=False, weights=None):
        lengths = packed_idx[sub.fid.values[idx], 2]
        sampler = BucketBatchSampler(lengths, args.bs, shuffle=shuffle, seed=args.seed, weights=weights)
        Y_dummy = y_cls[idx, None].astype(np.float32)
        return torch.utils.data.DataLoader(
            DS(sub.iloc[idx], Y_dummy, feats_dir, packed_idx), batch_sampler=sampler, collate_fn=collate
        )

    dl_tr = make_loader(tr_i, shuffle=True, weights=sample_w)
    dl_va = make_loader(va_i)
    dl_te = make_loader(te_i)

    model = Head(n_out=len(CARDIAC_CLASSES), L=L, stats=True).to(dev)
    opt = torch.optim.AdamW(model.parameters(), args.lr, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(args.epochs, 1))
    ce = nn.CrossEntropyLoss(weight=cw, label_smoothing=0.05)

    best_auc, best_state = -1.0, None
    for ep in range(args.epochs):
        model.train()
        for X, m, y in dl_tr:
            X, m = X.to(dev, non_blocking=True).float(), m.to(dev, non_blocking=True)
            yt = y[:, 0].long().to(dev, non_blocking=True)
            opt.zero_grad()
            loss = ce(model(X, m), yt)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        model.eval()
        logits_va, ys_va = [], []
        with torch.no_grad():
            for X, m, y in dl_va:
                logits_va.append(model(X.to(dev).float(), m.to(dev)).cpu().numpy())
                ys_va.append(y[:, 0].long().numpy())
        Lva = np.concatenate(logits_va)
        Yva = np.concatenate(ys_va)
        probs = np.exp(Lva - Lva.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        aucs = []
        for ci in range(1, len(CARDIAC_CLASSES)):
            yb = (Yva == ci).astype(np.int32)
            if len(np.unique(yb)) == 2:
                aucs.append(roc_auc_score(yb, probs[:, ci]))
        m_auc = float(np.mean(aucs)) if aucs else float("nan")
        print(f"epoch {ep:2d}  val macro valve AUC {m_auc:.3f}")
        if not np.isnan(m_auc) and m_auc > best_auc:
            best_auc = m_auc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is None:
        raise SystemExit("Joint cardiac validation AUC undefined.")
    model.load_state_dict(best_state)

    # Evaluate on disjoint test split
    model.eval()
    logits_te, ys_te = [], []
    with torch.no_grad():
        for X, m, y in dl_te:
            logits_te.append(model(X.to(dev).float(), m.to(dev)).cpu().numpy())
            ys_te.append(y[:, 0].long().numpy())
    Lte = np.concatenate(logits_te)
    Yte = np.concatenate(ys_te)

    # Export each valve as a standard 1-output Head whose logit = logit(valve_k) - logit(healthy)
    out_dir = Path(args.checkpoint_dir) / "stage2"
    out_dir.mkdir(parents=True, exist_ok=True)
    res_dir = Path(args.results_dir)
    res_dir.mkdir(parents=True, exist_ok=True)

    w_all = best_state["out.weight"]
    b_all = best_state["out.bias"]
    w_h, b_h = w_all[0], b_all[0]

    for ci, task in enumerate(CARDIAC_CLASSES[1:], start=1):
        single_state = {k: v.clone() for k, v in best_state.items() if not k.startswith("out.")}
        single_state["out.weight"] = (w_all[ci] - w_h).unsqueeze(0).clone()
        single_state["out.bias"] = (b_all[ci] - b_h).unsqueeze(0).clone()

        # Score the exported log-odds head on disjoint test split
        diff_logits = Lte[:, ci] - Lte[:, 0]
        p_test = 1.0 / (1.0 + np.exp(-np.clip(diff_logits, -30.0, 30.0)))
        yb = (Yte == ci).astype(np.int32)
        t_auc = float(roc_auc_score(yb, p_test)) if len(np.unique(yb)) == 2 else float("nan")
        t_pr = float(average_precision_score(yb, p_test)) if len(np.unique(yb)) == 2 else float("nan")
        print(f"  cardiac {task:22s} | test AUC={t_auc:.3f}  AUPRC={t_pr:.3f}")

        torch.save({
            "state": single_state, "n_out": 1, "n_layers": L, "arch": "v2",
            "task": task, "columns": [task], "category": "cardiac",
            "feats": args.feats, "encoder": cfg,
            "val_auc": best_auc, "test_auc": t_auc if not np.isnan(t_auc) else None,
            "test_auprc": t_pr if not np.isnan(t_pr) else None,
            "baseline_auc": None, "external_auc": None, "holdout": None, "seed": args.seed,
        }, out_dir / f"{task}.pt")

        (res_dir / f"{task}.json").write_text(json.dumps({
            "task": task, "columns": [task], "arch": "v2", "joint_cardiac": True,
            "val_auc": best_auc, "test_auc": t_auc if not np.isnan(t_auc) else None,
            "test_auprc": t_pr if not np.isnan(t_pr) else None,
            "n_train": int(len(tr_i)), "n_val": int(len(va_i)), "n_test": int(len(te_i)),
        }, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("disease", nargs="?", default=None, help="a value from the `disease` column of meta.csv")
    ap.add_argument("--joint-cardiac", action="store_true", help="train all 5 cardiac valves jointly on bmd_hs")
    ap.add_argument("--all-voice", action="store_true", help="train all 10 voice disease heads sequentially")
    add_common_args(ap)
    args = ap.parse_args()

    if args.joint_cardiac:
        train_joint_cardiac(args)
    elif args.all_voice:
        from train1 import _train
        for d in [
            "parkinsons", "dysarthria", "depression", "stuttering",
            "covid19", "asthma", "cld", "pneumonia", "chronic_bronchitis", "emphysema",
        ]:
            print(f"\n==================== Training {d} ====================")
            args.task = d
            _train(args, build_stage2)
    elif args.disease:
        from train1 import _train
        args.task = args.disease
        _train(args, build_stage2)
    else:
        raise SystemExit("Provide <disease>, --all-voice, or --joint-cardiac")
