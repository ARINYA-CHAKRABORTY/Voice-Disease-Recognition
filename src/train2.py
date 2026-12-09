"""
train2.py  -  STAGE 2: which disease inside its category.

    python src/train2.py parkinsons
    python src/train2.py depression --holdout daicwoz     # whole dataset kept out as external test

Difference from stage 1: ONE output per disease.  Rows used = that disease's category + healthy.
Positive = this disease.  Negative = healthy AND the other diseases of the same category
(e.g. Parkinson's vs ALS + healthy), so the head must learn the disease, not "sick vs healthy".
Everything else (model, loss, split, baseline, external test) is shared with train1.py.
"""
import argparse

import numpy as np

from train1 import run


def build_stage2(meta, task):
    d2c = dict(zip(meta.disease, meta.category))
    if task not in d2c or task == "healthy":
        raise SystemExit(f"Unknown disease '{task}'. In meta.csv: {sorted(set(d2c) - {'healthy'})}")
    cat = d2c[task]
    sub = meta[meta.category.isin([cat, "healthy"])].reset_index(drop=True)
    Y = (sub.disease == task).astype(np.float32).values[:, None]
    return sub, Y, [task], {"category": cat}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("disease", help="a value from the `disease` column of meta.csv")
    run(None, build_stage2, ap)
