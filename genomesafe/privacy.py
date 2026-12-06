"""Privacy mechanisms for GenomeSafeBench.

Four modes span the practical spectrum:
  none      : standard training (no protection)
  clip      : global gradient-norm clipping (cheap heuristic; no formal guarantee)
  adaptive  : global clipping with an EMA-tracked norm threshold
  dp        : Opacus DP-SGD (per-sample clip + Gaussian noise; formal (eps,delta))

Opacus wrapping uses grad_sample_mode='functorch' for models containing
attention (Transformer) so arbitrary layers are supported without hand-written
per-sample grad rules — avoiding the ModuleValidator failures that sank the
original manuscript's Transformer/VAE private runs.
"""
import torch
from opacus import PrivacyEngine
from opacus.validators import ModuleValidator


def make_dp(module, opt_factory, loader, noise, clip, functorch=False):
    """Fix the module for DP FIRST, then build the optimizer on the (possibly
    replaced) parameters, then privatize. Building the optimizer before the fix
    causes Opacus' "Module parameters are different than optimizer Parameters".
    `opt_factory` is a callable: params -> torch optimizer.
    """
    kw = {}
    if functorch:
        # functorch computes per-sample grads via vmap on the ORIGINAL module,
        # so we must NOT run ModuleValidator.fix (its DPMultiheadAttention
        # rejects causal masks -> "We currently do not support causal mask").
        kw["grad_sample_mode"] = "functorch"
    else:
        module = ModuleValidator.fix(module)
        ModuleValidator.validate(module, strict=False)
    optimizer = opt_factory(module.parameters())
    engine = PrivacyEngine()
    module, optimizer, loader = engine.make_private(
        module=module, optimizer=optimizer, data_loader=loader,
        noise_multiplier=noise, max_grad_norm=clip,
        poisson_sampling=False, **kw,
    )
    return module, optimizer, loader, engine


class Clipper:
    """Non-DP gradient clipping used before optimizer.step() for clip/adaptive."""
    def __init__(self, mode, clip):
        self.mode = mode
        self.clip = clip
        self.ema = clip  # adaptive threshold state

    def __call__(self, params):
        if self.mode == "none" or self.mode == "dp":
            return
        params = [p for p in params if p.grad is not None]
        if not params:
            return
        if self.mode == "adaptive":
            total = torch.norm(torch.stack([p.grad.detach().norm() for p in params]))
            self.ema = 0.99 * self.ema + 0.01 * float(total)
            thr = self.ema
        else:  # fixed clip
            thr = self.clip
        torch.nn.utils.clip_grad_norm_(params, thr)


def target_epsilon(engine, delta):
    try:
        return float(engine.get_epsilon(delta))
    except Exception:
        return float("nan")
