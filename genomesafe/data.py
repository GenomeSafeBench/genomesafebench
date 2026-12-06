"""GenomeSafeBench data loading & preprocessing for genomap single-cell panels.

Raw genomap panels are non-negative count-style expression. Generative models
here operate in a bounded [0,1] space, so we log1p-transform and min-max scale
per feature using TRAIN statistics only (no leakage into the held-out set that
membership-inference treats as non-members).
"""
import os
import numpy as np
import pandas as pd

DATA_ROOT = os.environ.get(
    "GSB_DATA_ROOT",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "singlecell_genomap"),
)


def list_datasets(root=DATA_ROOT):
    out = []
    for d in sorted(os.listdir(root)):
        if os.path.exists(os.path.join(root, d, "expression.csv.gz")):
            out.append(d)
    return out


def _raw(name, root=DATA_ROOT):
    ddir = os.path.join(root, name)
    X = pd.read_csv(os.path.join(ddir, "expression.csv.gz"), index_col=0)
    ylab = pd.read_csv(os.path.join(ddir, "labels.csv"), index_col=0)
    labcol = ylab.columns[0]
    y, classes = pd.factorize(ylab[labcol].astype(str))
    cell_ids = X.index.to_numpy()
    Xv = X.to_numpy(dtype=np.float32)
    split = None
    sp = os.path.join(ddir, "split.csv")
    if os.path.exists(sp):
        spdf = pd.read_csv(sp, index_col=0)
        scol = spdf.columns[0]
        m = spdf[scol].reindex(X.index)
        split = m.astype(str).str.lower().to_numpy()
    return Xv, y.astype(np.int64), np.asarray(classes), cell_ids, split


def _stratified_idx(y, frac, seed):
    rng = np.random.RandomState(seed)
    tr, te = [], []
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        n_tr = max(1, int(round(frac * len(idx))))
        tr.extend(idx[:n_tr].tolist())
        te.extend(idx[n_tr:].tolist())
    return np.array(sorted(tr)), np.array(sorted(te))


def load(name, seed=0, train_frac=0.8, max_cells=None, root=DATA_ROOT):
    """Return a dict with normalized train/test tensors and metadata.

    Members (train) vs non-members (test) split is fixed per seed so the
    membership-inference attacker sees a consistent partition.
    """
    Xv, y, classes, cell_ids, split = _raw(name, root)

    if max_cells is not None and len(Xv) > max_cells:
        rng = np.random.RandomState(1234 + seed)
        keep = rng.choice(len(Xv), max_cells, replace=False)
        Xv, y, cell_ids = Xv[keep], y[keep], cell_ids[keep]
        split = split[keep] if split is not None else None

    if split is not None and set(np.unique(split)) & {"train", "test"}:
        tr = np.where(split == "train")[0]
        te = np.where(split == "test")[0]
        if len(te) == 0 or len(tr) == 0:
            tr, te = _stratified_idx(y, train_frac, seed)
    else:
        tr, te = _stratified_idx(y, train_frac, seed)

    # log1p + per-feature min-max on TRAIN only
    Xlog = np.log1p(Xv)
    lo = Xlog[tr].min(axis=0)
    hi = Xlog[tr].max(axis=0)
    rng_ = np.maximum(hi - lo, 1e-6)
    X01 = np.clip((Xlog - lo) / rng_, 0.0, 1.0).astype(np.float32)

    return {
        "name": name,
        "X_train": X01[tr], "y_train": y[tr],
        "X_test": X01[te], "y_test": y[te],
        "n_features": X01.shape[1],
        "n_classes": int(len(classes)),
        "classes": classes,
        "scaler": {"lo": lo, "hi": hi, "log": True},
    }


def top_hvg(X, k):
    """Indices of the top-k highest-variance features (for the Transformer panel)."""
    v = X.var(axis=0)
    k = min(k, X.shape[1])
    return np.argsort(v)[::-1][:k].copy()
