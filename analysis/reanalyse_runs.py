"""Recompute GenomeSafeBench summaries from the saved per-run records.

Reads results/all_runs.csv and sweeps/configs.tsv. No model is trained, sampled or attacked here.
Writes analysis/output/*.csv and prints a report.
Run: python analysis/reanalyse_runs.py
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, wilcoxon, binomtest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ART = ROOT
OUT = os.path.join(ROOT, "analysis", "output")
os.makedirs(OUT, exist_ok=True)

CORE = ["baron", "muraro", "segerstolpe", "xin", "tcell"]
df = pd.read_csv(os.path.join(ART, "results", "all_runs.csv"))
cfg = pd.read_csv(os.path.join(ART, "sweeps", "configs.tsv"), sep="\t", header=None,
                  names=["model", "dataset", "privacy", "clip", "noise", "seed", "epochs", "max_cells"])
P = lambda *a: print(*a)  # noqa: E731

# ------------------------------------------------------------ 1. coverage
cfg["tag"] = (cfg.model + "__" + cfg.dataset + "__" + cfg.privacy + "__c" + cfg["clip"].astype(str)
              + "__n" + cfg["noise"].astype(str) + "__s" + cfg["seed"].astype(str))
P("configs planned:", len(cfg), " run records:", len(df), " unique tags:", df.tag.nunique())
missing = sorted(set(cfg.tag) - set(df.tag))
P("planned but no record:", len(missing))
pd.Series(missing, name="tag").to_csv(os.path.join(OUT, "missing_runs.csv"), index=False)
P("status:", df.status.value_counts().to_dict())
fail = df[df.status != "ok"][["tag", "error"]]
fail.to_csv(os.path.join(OUT, "failed_runs.csv"), index=False)
P("failure errors:", fail.error.str.slice(0, 70).value_counts().to_dict())


def cohort(r):
    if r["clip"] == 1.0 and r["noise"] == 1.0 and r["dataset"] in CORE:
        return "primary"
    if r["privacy"] == "dp" and r["dataset"] in ("xin", "baron") and (r["clip"] != 1.0 or r["noise"] != 1.0):
        return "dp_sweep"
    return "extension"


df["cohort"] = df.apply(cohort, axis=1)
P("records by cohort:", df.groupby("cohort").size().to_dict())
P("records by cohort x status:", df.groupby(["cohort", "status"]).size().to_dict())
P("privacy modes per dataset in extension cohort:",
  df[df.cohort == "extension"].groupby("dataset").privacy.unique().apply(sorted).to_dict())

ok = df[df.status == "ok"].copy()
P("n_train range:", ok.n_train.min(), ok.n_train.max(), " n_test range:", ok.n_test.min(), ok.n_test.max())

# ------------------------------------------------------------ 2. calib == loss?
d = (ok.loss_auc - ok.calib_auc).abs()
P("max |loss_auc - calib_auc| over runs:", float(d.max()))

# ------------------------------------------------------------ 3. primary-grid pooled means
prim = ok[ok.cohort == "primary"]
M = ["gene_mean_corr", "hvg_corr", "detection_auc", "loss_auc", "nn_auc", "worst_auc",
     "worst_adv", "train_sec", "peak_mem_mb", "epsilon"]
pooled = prim.groupby(["model", "privacy"])[M].mean()
pooled["n_runs"] = prim.groupby(["model", "privacy"]).size()
pooled["n_datasets"] = prim.groupby(["model", "privacy"]).dataset.nunique()
# alternative: max over attacks of attack-wise means
pooled["max_of_attack_means"] = prim.groupby(["model", "privacy"])[["loss_auc", "nn_auc"]].mean().max(axis=1)
pooled["detectability_mean_per_run"] = prim.assign(
    D=np.maximum(prim.detection_auc, 1 - prim.detection_auc)).groupby(["model", "privacy"]).D.mean()
pooled.round(4).to_csv(os.path.join(OUT, "primary_pooled.csv"))
pd.set_option("display.width", 220)
P("\nPRIMARY GRID pooled means (5 core datasets x 5 seeds, clip=1, noise=1):")
P(pooled[["n_runs", "gene_mean_corr", "hvg_corr", "detection_auc", "detectability_mean_per_run",
          "loss_auc", "nn_auc", "worst_auc", "max_of_attack_means", "worst_adv", "train_sec",
          "peak_mem_mb", "epsilon"]].round(3).to_string())

# which attack is the per-run worst
prim_w = prim.assign(worst_is=np.where(prim.nn_auc >= prim.loss_auc, "nn", "loss"))
P("\nworst attack by model/privacy:", prim_w.groupby(["model", "privacy"]).worst_is
  .value_counts().unstack(fill_value=0).to_dict("index"))

# ------------------------------------------------------------ 4. clip vs none, dataset level
rows = []
for m in ["GAN", "VAE", "Diffusion", "Transformer"]:
    for priv in ["clip", "adaptive", "dp"]:
        a = prim[(prim.model == m) & (prim.privacy == "none")].groupby("dataset").worst_auc.mean()
        b = prim[(prim.model == m) & (prim.privacy == priv)].groupby("dataset").worst_auc.mean()
        j = pd.concat([a.rename("none"), b.rename(priv)], axis=1).dropna()
        if j.empty:
            continue
        diff = j[priv] - j["none"]
        # seed-level paired (dependent units; reported for comparison only)
        sa = prim[(prim.model == m) & (prim.privacy == "none")].set_index(["dataset", "seed"]).worst_auc
        sb = prim[(prim.model == m) & (prim.privacy == priv)].set_index(["dataset", "seed"]).worst_auc
        js = pd.concat([sa.rename("a"), sb.rename("b")], axis=1).dropna()
        def _w(*a):
            try:
                return wilcoxon(*a).pvalue
            except ValueError:
                return np.nan  # all differences zero
        p_seed = _w(js.b, js.a) if len(js) >= 6 else np.nan
        p_ds = _w(diff) if len(diff) >= 5 else np.nan
        n_identical = int((js.b == js.a).sum())
        sign = binomtest(int((diff > 0).sum()), len(diff), 0.5).pvalue
        for ds, v in diff.items():
            rows.append({"model": m, "privacy": priv, "dataset": ds, "delta_worst_auc": v})
        P(f"{m:11s} {priv:8s} mean delta {diff.mean():+.4f}  datasets up/total {int((diff>0).sum())}/{len(diff)}"
          f"  range [{diff.min():+.3f},{diff.max():+.3f}]  p_dataset(n={len(diff)})={p_ds:.4f}"
          f"  p_seedpairs(n={len(js)})={p_seed:.4g}  sign_p={sign:.3f}  identical_runs={n_identical}/{len(js)}")
pd.DataFrame(rows).to_csv(os.path.join(OUT, "paired_deltas_by_dataset.csv"), index=False)

# pooled-over-models Wilcoxon as in aggregate.py
P("\naggregate.py-style Wilcoxon (pairs over model x dataset x seed):")
base = prim[prim.privacy == "none"].set_index(["model", "dataset", "seed"]).worst_auc
for priv in ["clip", "adaptive", "dp"]:
    x = prim[prim.privacy == priv].set_index(["model", "dataset", "seed"]).worst_auc
    j = pd.concat([base.rename("b"), x.rename("x")], axis=1).dropna()
    P(f"  {priv}: n_pairs={len(j)} mean delta={(j.x-j.b).mean():+.4f} p={wilcoxon(j.b, j.x, zero_method='zsplit').pvalue:.3g}")

# ------------------------------------------------------------ 5. per-dataset ranges
P("\nTransformer worst_auc by dataset (seed mean), per privacy, primary grid:")
P(prim[prim.model == "Transformer"].pivot_table(index="dataset", columns="privacy",
                                                 values="worst_auc").round(3).to_string())
ext = ok[(ok["clip"] == 1.0) & (ok["noise"] == 1.0)]
P("\nAll datasets (clip=1,noise=1), worst_auc seed-mean by model x privacy, range over datasets:")
rng = ext.groupby(["model", "privacy", "dataset"]).worst_auc.mean().groupby(["model", "privacy"]).agg(
    ["min", "max", "std", "count"])
P(rng.round(3).to_string())
rng.round(4).to_csv(os.path.join(OUT, "dataset_ranges.csv"))

# seed range, Transformer none, per dataset
sr = prim[(prim.model == "Transformer") & (prim.privacy == "none")].groupby("dataset").worst_auc.agg(
    lambda s: s.max() - s.min())
P("\nTransformer none: per-dataset seed range of worst_auc:", sr.round(3).to_dict())
P("DP seed SD max over (model,dataset), primary:",
  round(prim[prim.privacy == "dp"].groupby(["model", "dataset"]).worst_auc.std().max(), 4))

# ------------------------------------------------------------ 6. epsilon
dp = ok[ok.privacy == "dp"]
P("\nepsilon by noise (all DP runs):",
  dp.groupby("noise").epsilon.describe()[["count", "min", "50%", "max"]].round(2).to_string())
P("epsilon, primary DP runs (noise=1) by dataset:",
  prim[prim.privacy == "dp"].groupby("dataset").epsilon.mean().round(2).to_dict())

# ------------------------------------------------------------ 7. size vs DP leakage
c = ok[(ok.privacy == "dp") & (ok["clip"] == 1.0) & (ok["noise"] == 1.0) & (ok.model != "Diffusion")]
cg = c.groupby(["model", "dataset"]).agg(n_train=("n_train", "mean"), auc=("worst_auc", "mean")).reset_index()
r, p = pearsonr(np.log(cg.n_train), cg.auc)
P(f"\nlog n_train vs DP worst_auc, (model,dataset) units, 3 non-diffusion models: r={r:.3f} p={p:.3g} n={len(cg)}")
r2, p2 = pearsonr(np.log(c.n_train), c.worst_auc)
P(f"same at run level: r={r2:.3f} p={p2:.3g} n={len(c)}")
cn = ok[(ok.privacy == "none") & (ok["clip"] == 1.0) & (ok["noise"] == 1.0) & (ok.model != "Diffusion")]
cgn = cn.groupby(["model", "dataset"]).agg(n_train=("n_train", "mean"), auc=("worst_auc", "mean")).reset_index()
r3, p3 = pearsonr(np.log(cgn.n_train), cgn.auc)
P(f"no protection, (model,dataset) units: r={r3:.3f} p={p3:.3g} n={len(cgn)}")

# ------------------------------------------------------------ 8. detection below 0.5
P("\nruns with detection_auc < 0.5 by model/privacy:",
  ok[ok.detection_auc < 0.5].groupby(["model", "privacy"]).size().to_dict())
df.to_csv(os.path.join(OUT, "all_runs_with_cohort.csv"), index=False)
