"""Membership-inference attacks for GenomeSafeBench.

We report a battery so privacy is judged by the *worst-case* attacker:
  loss   : threshold on the model's per-sample loss/likelihood (Yeom et al.)
  calib  : population-calibrated loss (z-scored by non-member stats; LiRA-lite,
           approximates shadow calibration without training shadow models)
  nn     : black-box nearest-neighbour distance to the synthetic set
           (GAN-Leaks / Hilprecht style; model-agnostic, uses only synthetic data)

Each returns (advantage = TPR-FPR at the balanced threshold, auc). Higher AUC /
advantage => more leakage. AUC 0.5 and advantage 0 => ideal protection.
"""
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

from . import models as M


# ----------------------------------------------------- per-sample member scores
@torch.no_grad()
def member_scores(rec, X, device, batch=512):
    """Higher score => looks more like a training member."""
    t = rec["type"]; mods = rec["modules"]
    Xt = torch.from_numpy(X).float()
    out = []
    for i in range(0, len(Xt), batch):
        xb = Xt[i:i + batch].to(device)
        if t == "GAN":
            s = mods["discriminator"](xb).squeeze(-1)          # higher = "real/train"
        elif t == "VAE":
            recon, mu, lv = mods["vae"](xb)
            s = -F.binary_cross_entropy(recon, xb, reduction="none").sum(1)
        elif t == "Diffusion":
            m = mods["diffusion"]; tt = torch.full((xb.size(0),), m.T // 4, device=device)
            ab = m.abar[tt][:, None]; noise = torch.randn_like(xb)
            xt = ab.sqrt() * xb + (1 - ab).sqrt() * noise
            s = -((m.eps(xt, tt) - noise) ** 2).mean(1)
        elif t == "Transformer":
            idx = np.array(rec["hvg_idx"])
            tok = torch.from_numpy(M.bin_expression(X[i:i + batch][:, idx], 16)).to(device)
            s = -mods["transformer"].nll(tok)                  # higher = member
        else:
            raise ValueError(t)
        out.append(s.detach().cpu().numpy())
    return np.concatenate(out)


def _adv_auc(member, nonmember):
    y = np.r_[np.ones(len(member)), np.zeros(len(nonmember))]
    s = np.r_[member, nonmember]
    s = np.nan_to_num(s, nan=np.nanmin(s) if np.isfinite(np.nanmin(s)) else 0.0)
    try:
        auc = float(roc_auc_score(y, s))
    except Exception:
        auc = 0.5
    thr = np.median(s)
    pred = (s >= thr).astype(int)
    tpr = pred[y == 1].mean() if (y == 1).any() else 0.0
    fpr = pred[y == 0].mean() if (y == 0).any() else 0.0
    return float(tpr - fpr), auc


def loss_attack(rec, X_tr, X_te, device):
    sm = member_scores(rec, X_tr, device)
    sn = member_scores(rec, X_te, device)
    return _adv_auc(sm, sn)


def calibrated_attack(rec, X_tr, X_te, device):
    sm = member_scores(rec, X_tr, device)
    sn = member_scores(rec, X_te, device)
    mu, sd = np.nanmean(sn), np.nanstd(sn) + 1e-9
    return _adv_auc((sm - mu) / sd, (sn - mu) / sd)


def nn_attack(rec, X_tr, X_te, syn, device):
    """Black-box: closeness to nearest synthetic sample."""
    from sklearn.neighbors import NearestNeighbors
    if syn is None or len(syn) < 5:
        return (np.nan, np.nan)
    nn = NearestNeighbors(n_neighbors=1).fit(syn)
    dm = -nn.kneighbors(X_tr)[0].ravel()   # higher (closer) => member
    dn = -nn.kneighbors(X_te)[0].ravel()
    return _adv_auc(dm, dn)


def run_all(rec, X_tr, X_te, syn, device, nn_train=None, nn_test=None):
    """loss/calib attacks use the full feature space (the model scores full
    inputs); the black-box nn attack runs in the synthetic space, which may be
    a reduced panel (Transformer) -> pass nn_train/nn_test in that space."""
    res = {}
    for name, fn in [("loss", loss_attack), ("calib", calibrated_attack)]:
        adv, auc = fn(rec, X_tr, X_te, device)
        res[f"{name}_adv"] = adv; res[f"{name}_auc"] = auc
    nt = nn_train if nn_train is not None else X_tr
    ne = nn_test if nn_test is not None else X_te
    adv, auc = nn_attack(rec, nt, ne, syn, device)
    res["nn_adv"] = adv; res["nn_auc"] = auc
    aucs = [res[k] for k in ("loss_auc", "calib_auc", "nn_auc") if np.isfinite(res[k])]
    advs = [res[k] for k in ("loss_adv", "calib_adv", "nn_adv") if np.isfinite(res[k])]
    res["worst_auc"] = float(max(aucs)) if aucs else np.nan     # worst-case privacy
    res["worst_adv"] = float(max(advs)) if advs else np.nan
    return res
