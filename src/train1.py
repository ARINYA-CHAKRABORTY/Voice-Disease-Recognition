"""
train1.py  -  STAGE 1: which category (neuro / psychiatric / respiratory / ...).
Also holds the shared model/loss/data code that train2.py and infer.py import.

    python src/train1.py
    python src/train1.py --holdout pcgita      # keep one WHOLE dataset out as external test

meta.csv columns:  path, patient_id, dataset, task_type, disease, category
    healthy controls:  disease = healthy, category = healthy

Label logic
  one output per category.  1 = has it, 0 = healthy control from a dataset that covers
           that category, -1 = unknown (loss skips it).  A Parkinson's recording says nothing
           about depression, so that column is -1, never 0.
  (see train2.py for stage 2) one output.  Rows = that disease's category + healthy.  Positive = this disease,
           negative = healthy AND the other diseases of the same category (harder, honest).

Each run prints: mean-pooled logistic-regression baseline, the attention head, learned layer
weights, and (with --holdout) the external-dataset AUC.  Keep the head only if it beats the baseline.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from torch.nn.utils.rnn import pad_sequence

ROOT = Path(__file__).resolve().parent.parent


# --------------------------------------------------------------------------- model + loss
class Head(nn.Module):
    """Learned layer blend -> small projection -> attention pooling over frames -> n_out logits."""

    def __init__(s, n_out=1, L=3, d=768, h=128):
        super().__init__()
        s.lw = nn.Parameter(torch.zeros(L))  # which WavLM layer matters
        s.proj = nn.Sequential(nn.LayerNorm(d), nn.Dropout(0.3), nn.Linear(d, h), nn.GELU())
        s.att = nn.Linear(h, 1)  # which frames matter
        s.out = nn.Linear(h, n_out)

    def forward(s, X, mask):  # X (B,T,L,d)  mask (B,T) True = real frame
        X = (X * s.lw.softmax(0)[None, None, :, None]).sum(2)
        H = s.proj(X)
        a = s.att(H).squeeze(-1).masked_fill(~mask, -1e9).softmax(1)
        return s.out((a.unsqueeze(-1) * H).sum(1))  # (B, n_out)


def masked_bce(logits, y, pos_w=None):
    """BCE that ignores y == -1 (unknown)."""
    m = (y != -1).float()
    loss = nn.functional.binary_cross_entropy_with_logits(
        logits, y.clamp(min=0), pos_weight=pos_w, reduction="none")
    return (loss * m).sum() / m.sum().clamp(min=1)


# --------------------------------------------------------------------------- data
def ensure_fast_cache(feats_dir: Path, fids: np.ndarray, L: int = 3, d: int = 768):
    """Pack per-clip .pt files once into packed.bin + pooled.npy for fast sequential/random reads."""
    idx_path = feats_dir / "packed_idx.npy"
    bin_path = feats_dir / "packed.bin"
    pool_path = feats_dir / "pooled.npy"
    max_fid = int(fids.max()) if len(fids) else -1
    if idx_path.is_file() and bin_path.is_file() and pool_path.is_file():
        idx = np.load(idx_path)
        if len(idx) > max_fid and np.all(idx[fids, 2] > 0):
            return idx, np.load(pool_path, mmap_mode="r")

    print(f"Building fast feature cache in {feats_dir} for {len(fids)} clips (one-time)...")
    all_pts = sorted(feats_dir.glob("*.pt"), key=lambda p: int(p.stem) if p.stem.isdigit() else -1)
    valid_fids = [int(p.stem) for p in all_pts if p.stem.isdigit()]
    n_slots = max([max_fid] + valid_fids) + 1
    idx = np.zeros((n_slots, 3), dtype=np.int64)  # offset, L, T
    pooled = np.zeros((n_slots, L * d), dtype=np.float32)

    tmp_bin = bin_path.with_suffix(".bin.tmp")
    offset = 0
    with open(tmp_bin, "wb") as bf:
        for count, fid in enumerate(valid_fids, 1):
            t = torch.load(feats_dir / f"{fid}.pt", map_location="cpu", weights_only=True)
            arr = t.half().numpy()
            mean_vec = t.float().mean(1).reshape(-1).numpy()
            raw = arr.tobytes()
            bf.write(raw)
            idx[fid] = (offset, arr.shape[0], arr.shape[1])
            pooled[fid] = mean_vec
            offset += len(raw)
            if count % 5000 == 0:
                print(f"  cached {count}/{len(valid_fids)} clips...")
    tmp_bin.replace(bin_path)
    np.save(idx_path, idx)
    np.save(pool_path, pooled)
    print(f"Fast cache ready: {bin_path.name} ({offset / (1024 ** 3):.2f} GB)")
    return idx, pooled


class DS(torch.utils.data.Dataset):
    def __init__(s, meta, Y, feats_dir, packed_idx=None):
        s.fid, s.Y, s.dir = meta.fid.values, Y, feats_dir
        s.packed_idx = packed_idx
        s.bin_path = feats_dir / "packed.bin"
        s._fh = None

    def __len__(s):
        return len(s.fid)

    def __getitem__(s, k):
        fid = int(s.fid[k])
        if s.packed_idx is not None and fid < len(s.packed_idx) and s.packed_idx[fid, 2] > 0:
            if s._fh is None:
                s._fh = open(s.bin_path, "rb")
            off, L, T = int(s.packed_idx[fid, 0]), int(s.packed_idx[fid, 1]), int(s.packed_idx[fid, 2])
            s._fh.seek(off)
            raw = s._fh.read(L * T * 768 * 2)
            x = torch.from_numpy(np.frombuffer(raw, dtype=np.float16).reshape(L, T, 768).copy())
        else:
            x = torch.load(s.dir / f"{fid}.pt", map_location="cpu", weights_only=True).half()  # (L, T, d)
        return x, torch.tensor(s.Y[k])

    def __getstate__(s):
        d = s.__dict__.copy()
        d["_fh"] = None
        return d


class BucketBatchSampler:
    """Group clips of similar frame length into batches to avoid padding waste while shuffling batch order."""

    def __init__(s, lengths, bs, shuffle=True, seed=0):
        s.lengths = np.asarray(lengths)
        s.bs = bs
        s.shuffle = shuffle
        s.rng = np.random.default_rng(seed)

    def __len__(s):
        return (len(s.lengths) + s.bs - 1) // s.bs

    def __iter__(s):
        if s.shuffle:
            noisy = s.lengths + s.rng.uniform(0, 50, size=len(s.lengths))
            order = np.argsort(noisy, kind="mergesort")
        else:
            order = np.argsort(s.lengths, kind="mergesort")
        batches = [order[i : i + s.bs].tolist() for i in range(0, len(order), s.bs)]
        if s.shuffle:
            s.rng.shuffle(batches)
        return iter(batches)


def collate(b):
    xs, ys = zip(*b)
    xs = [x.permute(1, 0, 2) for x in xs]  # (T, L, d)
    lens = torch.tensor([len(x) for x in xs])
    X = pad_sequence(xs, batch_first=True)  # (B, Tmax, L, d) fp16
    mask = torch.arange(X.shape[1])[None] < lens[:, None]
    return X, mask, torch.stack(ys)


def build_stage1(meta, task="stage1"):
    """Returns (meta_subset, Y[N, n_out], column_names, extra_info)."""
    cats = sorted(set(meta.category) - {"healthy"})
    # a dataset can only give honest negatives for categories it actually contains
    covers = {d: set(g.category) - {"healthy"} for d, g in meta.groupby("dataset")}
    Y = np.full((len(meta), len(cats)), -1.0, dtype=np.float32)
    for n, r in enumerate(meta.itertuples()):
        if r.category == "healthy":
            for j, c in enumerate(cats):
                if c in covers[r.dataset]:
                    Y[n, j] = 0
        else:
            Y[n, cats.index(r.category)] = 1
    return meta, Y, cats, {"cats": cats}


# --------------------------------------------------------------------------- metrics
def col_aucs(Y, P):
    out = []
    for j in range(Y.shape[1]):
        k = Y[:, j] != -1
        out.append(roc_auc_score(Y[k, j], P[k, j]) if k.sum() and len(set(Y[k, j])) == 2 else float("nan"))
    return out


def mean_auc(a):
    a = [x for x in a if not np.isnan(x)]
    return float(np.mean(a)) if a else float("nan")


@torch.no_grad()
def predict(model, loader, dev):
    model.eval()
    ps, ys = [], []
    for X, m, y in loader:
        ps.append(torch.sigmoid(model(X.to(dev, non_blocking=True).float(), m.to(dev, non_blocking=True))).cpu().numpy())
        ys.append(y.numpy())
    return np.concatenate(ys), np.concatenate(ps)


def pooled_features(meta, feats_dir, pooled_mmap=None):
    if pooled_mmap is not None:
        return np.asarray(pooled_mmap[meta.fid.values], dtype=np.float32)
    return np.stack([torch.load(feats_dir / f"{f}.pt", map_location="cpu", weights_only=True).float().mean(1).reshape(-1).numpy() for f in meta.fid])


def baseline_aucs(tr, va, Ytr, Yva, feats_dir, pooled_mmap=None):
    """Mean-pooled logistic regression, same split. The number the head has to beat."""
    Xtr_raw = pooled_features(tr, feats_dir, pooled_mmap)
    Xva_raw = pooled_features(va, feats_dir, pooled_mmap)
    sc = StandardScaler().fit(Xtr_raw)
    Xtr, Xva = sc.transform(Xtr_raw), sc.transform(Xva_raw)
    P = np.full(Yva.shape, 0.5)
    for j in range(Ytr.shape[1]):
        k = Ytr[:, j] != -1
        if len(set(Ytr[k, j])) == 2:
            P[:, j] = LogisticRegression(max_iter=2000, class_weight="balanced").fit(Xtr[k], Ytr[k, j]).predict_proba(Xva)[:, 1]
    return col_aucs(Yva, P)


# --------------------------------------------------------------------------- main
def run(task, builder, ap):
    ap.add_argument("--meta", default=str(ROOT / "data" / "meta.csv"))
    ap.add_argument("--feats", default="wavlm_base_plus", help="folder name under feats/")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--holdout", default=None, help="dataset name kept out entirely as external test")
    ap.add_argument("--no-baseline", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--checkpoint-dir", default=str(ROOT / "checkpoints"),
                    help="directory where the trained checkpoint is saved")
    ap.add_argument("--results-dir", default=str(ROOT / "results"),
                    help="directory where the training metrics JSON is saved")
    args = ap.parse_args()
    args.task = task or args.disease
    _train(args, builder)


def _train(args, builder):

    torch.manual_seed(args.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    feats_dir = ROOT / "feats" / args.feats
    cfg = json.loads((feats_dir / "config.json").read_text()) if (feats_dir / "config.json").exists() else {}

    meta = pd.read_csv(args.meta)
    meta["fid"] = meta.index  # original row id -> feats/<fid>.pt, survives any filtering
    have = meta.fid.map(lambda f: (feats_dir / f"{f}.pt").exists())
    if not have.all():
        print(f"[warn] dropping {(~have).sum()} rows with no extracted features")
    meta = meta[have].reset_index(drop=True)
    meta["group"] = meta.dataset.astype(str) + "_" + meta.patient_id.astype(str)  # split by PATIENT

    meta, Y, cols, extra = builder(meta, args.task)
    n_out = len(cols)

    ext = meta.dataset == args.holdout if args.holdout else pd.Series(False, index=meta.index)
    pool_idx = np.where(~ext)[0]
    ext_idx = np.where(ext)[0]
    if args.holdout and not len(ext_idx):
        raise SystemExit(f"--holdout '{args.holdout}' matched no rows for this task")

    sp = GroupShuffleSplit(1, test_size=0.2, random_state=args.seed)
    a, b = next(sp.split(pool_idx, groups=meta.group.values[pool_idx]))
    tr_i, va_i = pool_idx[a], pool_idx[b]
    print(f"task={args.task}  outputs={cols}  train={len(tr_i)} val={len(va_i)} external={len(ext_idx)}  device={dev}")

    L = len(cfg.get("layers", [6, 9, 12]))
    packed_idx, pooled_mmap = ensure_fast_cache(feats_dir, meta.fid.values, L=L)

    def loader(idx, shuffle=False):
        lengths = packed_idx[meta.fid.values[idx], 2]
        sampler = BucketBatchSampler(lengths, args.bs, shuffle=shuffle, seed=args.seed)
        return torch.utils.data.DataLoader(
            DS(meta.iloc[idx], Y[idx], feats_dir, packed_idx), batch_sampler=sampler, collate_fn=collate)

    dl_tr, dl_va = loader(tr_i, True), loader(va_i)

    base = None
    if not args.no_baseline:
        base = baseline_aucs(meta.iloc[tr_i], meta.iloc[va_i], Y[tr_i], Y[va_i], feats_dir, pooled_mmap)
        print(f"BASELINE mean-pool logistic regression  val AUC {mean_auc(base):.3f}  {np.round(base, 3).tolist()}")

    model = Head(n_out, L).to(dev)
    opt = torch.optim.AdamW(model.parameters(), args.lr, weight_decay=1e-2)

    Ytr = Y[tr_i]
    pw = [((Ytr[:, j] == 0).sum() / max((Ytr[:, j] == 1).sum(), 1)) for j in range(n_out)]
    pos_w = torch.tensor(pw, dtype=torch.float32, device=dev)

    best, best_state, best_per = -1.0, None, None
    for ep in range(args.epochs):
        model.train()
        for X, m, y in dl_tr:
            X, m, y = X.to(dev, non_blocking=True).float(), m.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            opt.zero_grad()
            masked_bce(model(X, m), y, pos_w).backward()
            opt.step()
        yv, pv = predict(model, dl_va, dev)
        per = col_aucs(yv, pv)
        auc = mean_auc(per)
        print(f"epoch {ep:2d}  val AUC {auc:.3f}")
        if not np.isnan(auc) and auc > best:
            best, best_per = auc, per
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is None:
        raise SystemExit("Validation AUC was undefined every epoch (val set has one class?). Need more data/patients.")
    model.load_state_dict(best_state)
    print(f"\nlayer weights {model.lw.softmax(0).detach().cpu().numpy().round(3).tolist()}  (layers {cfg.get('layers')})")
    print(f"BEST head val AUC {best:.3f}  vs baseline {mean_auc(base) if base else float('nan'):.3f}"
          "   <- keep the head only if it beats the baseline")
    print("(val AUC is optimistic: best epoch was picked on this same split.)")

    ext_auc = None
    if len(ext_idx):
        ye, pe = predict(model, loader(ext_idx), dev)
        ext_per = col_aucs(ye, pe)
        ext_auc = mean_auc(ext_per)
        print(f"EXTERNAL dataset '{args.holdout}' AUC {ext_auc:.3f}  {np.round(ext_per, 3).tolist()}   <- the honest number")

    out = Path(args.checkpoint_dir) / ("stage1.pt" if args.task == "stage1" else f"stage2/{args.task}.pt")
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state": best_state, "n_out": n_out, "n_layers": L, "task": args.task, "columns": cols,
        "feats": args.feats, "encoder": cfg, "val_auc": best, "baseline_auc": mean_auc(base) if base else None,
        "external_auc": ext_auc, "holdout": args.holdout, **extra,
    }, out)

    res = Path(args.results_dir)
    res.mkdir(exist_ok=True)
    (res / f"{args.task}.json").write_text(json.dumps({
        "task": args.task, "columns": cols, "val_auc": best, "val_auc_per_col": best_per,
        "baseline_auc": mean_auc(base) if base else None, "external_auc": ext_auc, "holdout": args.holdout,
        "n_train": int(len(tr_i)), "n_val": int(len(va_i)), "n_external": int(len(ext_idx)),
    }, indent=2))
    print(f"saved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    run("stage1", build_stage1, argparse.ArgumentParser())
