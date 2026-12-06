"""Generative model architectures for GenomeSafeBench.

All models operate on expression scaled to [0,1] and expose a unified interface:
  - a training `forward`/loss path that Opacus can wrap (no calls to custom
    sub-methods during the private forward pass), and
  - a `sample(n, device)` method used *after* training (on the unwrapped module)
    to draw synthetic cells.

Design notes tied to the instructor's critique of the original manuscript:
  * The original "Transformer" was an encoder trained to reproduce its own input
    with no causal mask -> it trivially copied the input (near-zero loss, NaN
    rare-variant correlation). Here it is a proper causal autoregressive model
    over binned expression levels.
  * VAE/Diffusion generation used custom methods (`.decode`) that Opacus'
    GradSampleModule does not expose, causing "object has no attribute decode".
    We never call those during private training; sampling uses the base module.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------- GAN
class Generator(nn.Module):
    def __init__(self, latent_dim, output_dim, h=(256, 512)):
        super().__init__()
        self.latent_dim = latent_dim
        self.net = nn.Sequential(
            nn.Linear(latent_dim, h[0]), nn.LeakyReLU(0.2), nn.BatchNorm1d(h[0]),
            nn.Linear(h[0], h[1]), nn.LeakyReLU(0.2), nn.BatchNorm1d(h[1]),
            nn.Linear(h[1], output_dim), nn.Sigmoid(),  # -> [0,1]
        )

    def forward(self, z):
        return self.net(z)

    @torch.no_grad()
    def sample(self, n, device):
        self.eval()
        z = torch.randn(n, self.latent_dim, device=device)
        return self(z).cpu().numpy()


class Discriminator(nn.Module):
    def __init__(self, input_dim, h=(512, 256)):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, h[0]), nn.LeakyReLU(0.2), nn.Dropout(0.3),
            nn.Linear(h[0], h[1]), nn.LeakyReLU(0.2), nn.Dropout(0.3),
            nn.Linear(h[1], 1),
        )

    def forward(self, x):
        return self.net(x)  # logits (BCEWithLogits)


# --------------------------------------------------------------------------- VAE
class VAE(nn.Module):
    def __init__(self, input_dim, latent_dim=64, h=(512, 256)):
        super().__init__()
        self.latent_dim = latent_dim
        self.enc = nn.Sequential(
            nn.Linear(input_dim, h[0]), nn.LeakyReLU(0.2),
            nn.Linear(h[0], h[1]), nn.LeakyReLU(0.2),
        )
        self.fc_mu = nn.Linear(h[1], latent_dim)
        self.fc_lv = nn.Linear(h[1], latent_dim)
        self.dec = nn.Sequential(
            nn.Linear(latent_dim, h[1]), nn.LeakyReLU(0.2),
            nn.Linear(h[1], h[0]), nn.LeakyReLU(0.2),
            nn.Linear(h[0], input_dim), nn.Sigmoid(),
        )

    def forward(self, x):
        h = self.enc(x)
        mu, lv = self.fc_mu(h), self.fc_lv(h)
        std = torch.exp(0.5 * lv)
        z = mu + torch.randn_like(std) * std
        recon = self.dec(z)
        return recon, mu, lv

    def loss(self, x, beta=1.0):
        recon, mu, lv = self(x)
        rec = F.binary_cross_entropy(recon, x, reduction="none").sum(1)
        kl = -0.5 * torch.sum(1 + lv - mu.pow(2) - lv.exp(), dim=1)
        return (rec + beta * kl).mean()

    @torch.no_grad()
    def sample(self, n, device):
        self.eval()
        z = torch.randn(n, self.latent_dim, device=device)
        return self.dec(z).cpu().numpy()


# --------------------------------------------------------------------- Diffusion
class DiffusionMLP(nn.Module):
    """TabDDPM-style Gaussian diffusion on continuous [0,1] expression.

    Trains an epsilon-predictor; samples via ancestral DDPM. Works directly on
    the scaled feature space (clamped back to [0,1] at the end).
    """
    def __init__(self, dim, T=200, h=512):
        super().__init__()
        self.dim, self.T = dim, T
        betas = torch.linspace(1e-4, 0.02, T)
        alphas = 1.0 - betas
        abar = torch.cumprod(alphas, 0)
        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("abar", abar)
        self.net = nn.Sequential(
            nn.Linear(dim + 64, h), nn.SiLU(),
            nn.Linear(h, h), nn.SiLU(),
            nn.Linear(h, h), nn.SiLU(),
            nn.Linear(h, dim),
        )

    def _temb(self, t):
        half = 32
        freqs = torch.exp(-np.log(10000) * torch.arange(half, device=t.device) / half)
        a = t.float()[:, None] * freqs[None]
        return torch.cat([torch.sin(a), torch.cos(a)], dim=1)  # [B,64]

    def eps(self, x, t):
        return self.net(torch.cat([x, self._temb(t)], dim=1))

    def loss(self, x0):
        b = x0.size(0)
        t = torch.randint(0, self.T, (b,), device=x0.device)
        ab = self.abar[t][:, None]
        noise = torch.randn_like(x0)
        xt = ab.sqrt() * x0 + (1 - ab).sqrt() * noise
        return F.mse_loss(self.eps(xt, t), noise)

    def forward(self, x0):  # so Opacus can wrap a scalar-producing forward
        return self.loss(x0)

    @torch.no_grad()
    def sample(self, n, device):
        self.eval()
        x = torch.randn(n, self.dim, device=device)
        for ti in reversed(range(self.T)):
            t = torch.full((n,), ti, device=device, dtype=torch.long)
            beta = self.betas[ti]; alpha = self.alphas[ti]; ab = self.abar[ti]
            eps = self.eps(x, t)
            mean = (x - beta / (1 - ab).sqrt() * eps) / alpha.sqrt()
            x = mean + (beta.sqrt() * torch.randn_like(x) if ti > 0 else 0.0)
        return x.clamp(0, 1).cpu().numpy()


# ------------------------------------------------------------------- Transformer
class _CausalBlock(nn.Module):
    """Pre-norm transformer block with manual multi-head causal attention built
    from Linear/LayerNorm only -> compatible with Opacus (no nn.MultiheadAttention)
    and vmap-friendly for functorch per-sample gradients."""
    def __init__(self, d, nhead):
        super().__init__()
        self.h = nhead; self.hd = d // nhead
        self.ln1 = nn.LayerNorm(d); self.qkv = nn.Linear(d, 3 * d); self.proj = nn.Linear(d, d)
        self.ln2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x, mask):
        b, L, d = x.shape
        y = self.ln1(x)
        qkv = self.qkv(y).reshape(b, L, 3, self.h, self.hd).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]                       # [b,h,L,hd]
        att = (q @ k.transpose(-2, -1)) / (self.hd ** 0.5)     # [b,h,L,L]
        att = att + mask
        att = F.softmax(att, dim=-1)
        o = (att @ v).transpose(1, 2).reshape(b, L, d)
        x = x + self.proj(o)
        x = x + self.mlp(self.ln2(x))
        return x


class TransformerAR(nn.Module):
    """Causal autoregressive transformer over binned expression tokens.

    Expression is discretized into `n_bins` levels per feature; the model
    predicts token_i from tokens_<i under a causal mask (the fix for the
    original encoder copy-collapse). Built from Linear/LayerNorm so it trains
    under DP-SGD (Opacus) as well as in the clear.
    """
    def __init__(self, seq_len, n_bins=16, d_model=64, nhead=4, layers=2):
        super().__init__()
        self.seq_len, self.n_bins, self.d_model = seq_len, n_bins, d_model
        self.tok = nn.Embedding(n_bins, d_model)
        # positional + BOS as Embeddings (NOT bare Parameters) so Opacus' hooks
        # mode has per-sample grad rules and never falls back to functorch.
        self.pos_emb = nn.Embedding(seq_len, d_model)
        self.bos_emb = nn.Embedding(1, d_model)
        self.blocks = nn.ModuleList([_CausalBlock(d_model, nhead) for _ in range(layers)])
        self.lnf = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, n_bins)

    def _bos(self, b, device):
        return self.bos_emb(torch.zeros(b, 1, dtype=torch.long, device=device))

    def _logits(self, tokens):
        """Teacher-forced logits for positions 0..L-1 given full token seq."""
        b, L = tokens.shape
        # batched position indices [b,L] so Opacus' per-sample Embedding grad
        # sampler sees a batch dimension matching the token batch.
        pidx = torch.arange(L, device=tokens.device)[None].expand(b, L)
        te = self.tok(tokens) + self.pos_emb(pidx)
        x = torch.cat([self._bos(b, tokens.device), te[:, :-1]], dim=1)
        mask = torch.triu(torch.full((L, L), float("-inf"), device=tokens.device), 1)
        for blk in self.blocks:
            x = blk(x, mask)
        return self.head(self.lnf(x))                          # [b,L,n_bins]

    def forward(self, tokens):
        logits = self._logits(tokens)
        return F.cross_entropy(logits.reshape(-1, self.n_bins), tokens.reshape(-1))

    def nll(self, tokens):
        """Per-sample mean negative log-likelihood (membership signal)."""
        logits = self._logits(tokens)
        ce = F.cross_entropy(logits.reshape(-1, self.n_bins), tokens.reshape(-1),
                             reduction="none").reshape(tokens.size(0), -1)
        return ce.mean(1)

    @torch.no_grad()
    def sample(self, n, device):
        self.eval()
        seq = torch.zeros(n, 0, dtype=torch.long, device=device)
        for m in range(self.seq_len):
            if m == 0:
                x = self._bos(n, device)
            else:
                pidx = torch.arange(m, device=device)[None].expand(n, m)
                te = self.tok(seq) + self.pos_emb(pidx)         # tokens at pos 0..m-1
                x = torch.cat([self._bos(n, device), te], dim=1)
            L = x.size(1)
            mask = torch.triu(torch.full((L, L), float("-inf"), device=device), 1)
            for blk in self.blocks:
                x = blk(x, mask)
            logits = self.head(self.lnf(x))[:, -1]             # predict token m
            nxt = torch.multinomial(F.softmax(logits, -1), 1)
            seq = torch.cat([seq, nxt], dim=1)
        return (seq.float() / (self.n_bins - 1)).cpu().numpy()


def bin_expression(X01, n_bins):
    """[0,1] floats -> integer token ids in {0..n_bins-1}."""
    t = np.clip((X01 * n_bins).astype(np.int64), 0, n_bins - 1)
    return t
