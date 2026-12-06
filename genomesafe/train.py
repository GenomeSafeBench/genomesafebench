"""Unified trainer: (model_type x privacy_mode) -> trained modules + telemetry.

Every run returns a structured record including status/error, training time and
peak GPU memory, so failures (OOM, incompatibility) become analyzable data
rather than silently-swallowed exceptions.
"""
import time
import traceback
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from . import models as M
from . import data as D
from .privacy import make_dp, Clipper, target_epsilon

DELTA = 1e-5
TRANSFORMER_PANEL = 256  # HVG panel size to bound AR sequence length / memory


def _loader(X, bs):
    ds = TensorDataset(torch.from_numpy(X))
    return DataLoader(ds, batch_size=bs, shuffle=True, drop_last=True)


def _peak_mem_mb(device):
    if device.type == "cuda":
        return torch.cuda.max_memory_allocated(device) / 1e6
    return 0.0


def train(model_type, dset, privacy="none", clip=1.0, noise=1.0,
          epochs=100, batch_size=64, lr=1e-3, seed=0, device=None):
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed); np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    X = dset["X_train"]; d = dset["n_features"]
    rec = {"type": model_type, "privacy": privacy, "clip": clip, "noise": noise,
           "epochs": epochs, "seed": seed, "status": "ok", "error": "",
           "epsilon": float("nan"), "sec": 0.0, "peak_mem_mb": 0.0,
           "modules": {}, "losses": None, "hvg_idx": None}
    t0 = time.time()
    try:
        if model_type == "GAN":
            _train_gan(X, d, privacy, clip, noise, epochs, batch_size, device, rec)
        elif model_type == "VAE":
            _train_simple(M.VAE(d), X, "vae", privacy, clip, noise, epochs,
                          batch_size, lr, device, rec, functorch=False)
        elif model_type == "Diffusion":
            _train_simple(M.DiffusionMLP(d), X, "diffusion", privacy, clip, noise,
                          epochs, batch_size, lr, device, rec, functorch=False)
        elif model_type == "Transformer":
            _train_transformer(X, privacy, clip, noise, epochs, batch_size, lr,
                               device, rec)
        else:
            raise ValueError(model_type)
    except Exception as e:  # captured, not swallowed silently
        rec["status"] = "failed"
        rec["error"] = f"{type(e).__name__}: {e}"[:300]
        rec["traceback"] = traceback.format_exc()[-1500:]
    rec["sec"] = round(time.time() - t0, 2)
    rec["peak_mem_mb"] = round(_peak_mem_mb(device), 1)
    return rec


# --------------------------------------------------------------------------- GAN
def _train_gan(X, d, privacy, clip, noise, epochs, bs, device, rec):
    G = M.Generator(64, d).to(device)
    Dsc = M.Discriminator(d).to(device)
    loader = _loader(X, bs)
    gopt = torch.optim.Adam(G.parameters(), lr=1e-4, betas=(0.5, 0.9))
    engine = None
    if privacy == "dp":
        Dsc, dopt, loader, engine = make_dp(
            Dsc, lambda p: torch.optim.Adam(p, lr=4e-4, betas=(0.5, 0.9)),
            loader, noise, clip)
    else:
        dopt = torch.optim.Adam(Dsc.parameters(), lr=4e-4, betas=(0.5, 0.9))
    clipper = Clipper(privacy, clip)
    bce = nn.BCEWithLogitsLoss()
    gl, dl = [], []
    for ep in range(epochs):
        eg = ed = nb = 0
        for (real,) in loader:
            real = real.to(device); b = real.size(0)
            dopt.zero_grad()
            d_real = bce(Dsc(real), torch.ones(b, 1, device=device))
            z = torch.randn(b, 64, device=device)
            fake = G(z).detach()
            d_fake = bce(Dsc(fake), torch.zeros(b, 1, device=device))
            (d_real + d_fake).backward()
            clipper(Dsc.parameters()); dopt.step()
            gopt.zero_grad()
            z = torch.randn(b, 64, device=device)
            g_loss = bce(Dsc(G(z)), torch.ones(b, 1, device=device))
            g_loss.backward(); gopt.step()
            eg += g_loss.item(); ed += (d_real + d_fake).item(); nb += 1
        gl.append(eg / max(nb, 1)); dl.append(ed / max(nb, 1))
    if engine is not None:
        rec["epsilon"] = target_epsilon(engine, DELTA)
    rec["modules"] = {"generator": G.eval(), "discriminator": Dsc.eval()}
    rec["losses"] = {"g": gl, "d": dl}


# ------------------------------------------------------------- VAE / Diffusion
def _train_simple(module, X, key, privacy, clip, noise, epochs, bs, lr, device,
                  rec, functorch):
    module = module.to(device)
    loader = _loader(X, bs)
    engine = None
    if privacy == "dp":
        module, opt, loader, engine = make_dp(
            module, lambda p: torch.optim.Adam(p, lr=lr),
            loader, noise, clip, functorch=functorch)
    else:
        opt = torch.optim.Adam(module.parameters(), lr=lr)
    clipper = Clipper(privacy, clip)
    losses = []
    for ep in range(epochs):
        tot = nb = 0
        for (x,) in loader:
            x = x.to(device)
            opt.zero_grad()
            if key == "vae":
                # forward returns (recon, mu, logvar) whether wrapped or not
                recon, mu, lv = module(x)
                rec_l = F.binary_cross_entropy(recon, x, reduction="none").sum(1)
                kl = -0.5 * torch.sum(1 + lv - mu.pow(2) - lv.exp(), dim=1)
                loss = (rec_l + kl).mean()
            else:  # diffusion: forward returns scalar loss
                loss = module(x)
            loss.backward()
            clipper(module.parameters()); opt.step()
            tot += loss.item(); nb += 1
        losses.append(tot / max(nb, 1))
    base = module._module if hasattr(module, "_module") else module
    if engine is not None:
        rec["epsilon"] = target_epsilon(engine, DELTA)
    rec["modules"] = {key: base.eval()}
    rec["losses"] = losses


# ------------------------------------------------------------------- Transformer
def _train_transformer(X, privacy, clip, noise, epochs, bs, lr, device, rec):
    idx = D.top_hvg(X, TRANSFORMER_PANEL)
    rec["hvg_idx"] = idx.tolist()
    Xp = X[:, idx]
    n_bins = 16
    tok = torch.from_numpy(M.bin_expression(Xp, n_bins))
    from torch.utils.data import DataLoader, TensorDataset
    loader = DataLoader(TensorDataset(tok), batch_size=bs, shuffle=True, drop_last=True)
    module = M.TransformerAR(Xp.shape[1], n_bins=n_bins).to(device)
    engine = None
    if privacy == "dp":
        # transformer is now Linear/LayerNorm/Embedding-only -> Opacus hooks mode
        # supports it directly (no MultiheadAttention, no functorch needed).
        module, opt, loader, engine = make_dp(
            module, lambda p: torch.optim.Adam(p, lr=lr),
            loader, noise, clip, functorch=False)
    else:
        opt = torch.optim.Adam(module.parameters(), lr=lr)
    clipper = Clipper(privacy, clip)
    losses = []
    for ep in range(epochs):
        tot = nb = 0
        for (t,) in loader:
            t = t.to(device)
            opt.zero_grad()
            loss = module(t)
            loss.backward(); clipper(module.parameters()); opt.step()
            tot += loss.item(); nb += 1
        losses.append(tot / max(nb, 1))
    base = module._module if hasattr(module, "_module") else module
    if engine is not None:
        rec["epsilon"] = target_epsilon(engine, DELTA)
    rec["modules"] = {"transformer": base.eval()}
    rec["losses"] = losses


def synthesize(rec, n, dset, device):
    """Draw n synthetic cells. GAN/VAE/Diffusion return the full feature space;
    the Transformer returns its modelled HVG panel only (evaluation is done in
    that same panel space to avoid inflating fidelity with mean-imputed genes)."""
    mods = rec["modules"]
    t = rec["type"]
    if t == "GAN":
        return mods["generator"].sample(n, device)
    if t == "VAE":
        return mods["vae"].sample(n, device)
    if t == "Diffusion":
        return mods["diffusion"].sample(n, device)
    if t == "Transformer":
        return mods["transformer"].sample(n, device)      # [n, panel]
    raise ValueError(t)
