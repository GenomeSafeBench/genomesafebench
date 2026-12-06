"""Utility / fidelity metrics for synthetic single-cell expression.

Three fidelity levels:
  marginal   : gene_mean_corr, hvg_corr  (per-feature mean agreement)
  distributional : wasserstein_pc (PCA-space), detection_auc (real-vs-synth)
  dependency : corr_dist (gene-gene correlation-matrix distance; co-expression /
               LD-preservation analog)
"""
import numpy as np
from scipy.stats import wasserstein_distance
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score


def _corr(a, b):
    if np.std(a) < 1e-9 or np.std(b) < 1e-9:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def gene_mean_corr(real, syn):
    return _corr(real.mean(0), syn.mean(0))


def hvg_corr(real, syn, k=256):
    v = real.var(0)
    idx = np.argsort(v)[::-1][:min(k, real.shape[1])]
    return _corr(real.mean(0)[idx], syn.mean(0)[idx])


def wasserstein_pc(real, syn, n_pc=2):
    pca = PCA(n_components=n_pc).fit(real)
    r, s = pca.transform(real), pca.transform(syn)
    return float(np.mean([wasserstein_distance(r[:, i], s[:, i]) for i in range(n_pc)]))


def detection_auc(real, syn, seed=0):
    """AUC of a classifier distinguishing real vs synthetic. 0.5 => indistinguishable."""
    n = min(len(real), len(syn))
    rng = np.random.RandomState(seed)
    r = real[rng.choice(len(real), n, replace=False)]
    s = syn[rng.choice(len(syn), n, replace=False)]
    X = np.vstack([r, s]); y = np.r_[np.ones(n), np.zeros(n)]
    try:
        auc = cross_val_score(LogisticRegression(max_iter=200), X, y,
                              cv=3, scoring="roc_auc").mean()
    except Exception:
        return np.nan
    return float(auc)


def corr_dist(real, syn, k=128):
    """Normalized Frobenius distance between gene-gene correlation matrices
    (restricted to top-k variable genes for tractability)."""
    v = real.var(0)
    idx = np.argsort(v)[::-1][:min(k, real.shape[1])]
    cr = np.corrcoef(real[:, idx].T)
    cs = np.corrcoef(syn[:, idx].T)
    cr = np.nan_to_num(cr); cs = np.nan_to_num(cs)
    return float(np.linalg.norm(cr - cs) / np.linalg.norm(cr))


def all_utility(real, syn):
    return {
        "gene_mean_corr": gene_mean_corr(real, syn),
        "hvg_corr": hvg_corr(real, syn),
        "wasserstein_pc": wasserstein_pc(real, syn),
        "detection_auc": detection_auc(real, syn),
        "corr_dist": corr_dist(real, syn),
    }
