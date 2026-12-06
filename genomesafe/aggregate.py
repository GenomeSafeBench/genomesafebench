"""Aggregate per-run JSON records into master tables with seed statistics.

  python -m genomesafe.aggregate --runs results/runs --out results
"""
import argparse
import glob
import json
import os
import numpy as np
import pandas as pd

UTIL = ["gene_mean_corr", "hvg_corr", "wasserstein_pc", "detection_auc", "corr_dist"]
PRIV = ["loss_auc", "calib_auc", "nn_auc", "worst_auc", "worst_adv"]
EFF = ["train_sec", "synth_sec", "peak_mem_mb", "epsilon"]
METRICS = UTIL + PRIV + EFF


def load_runs(runs_dir):
    rows = []
    for fp in glob.glob(os.path.join(runs_dir, "*.json")):
        with open(fp) as f:
            rows.append(json.load(f))
    return pd.DataFrame(rows)


def summarize(df):
    """Mean +/- std over seeds per (model, dataset, privacy, clip, noise)."""
    keys = ["model", "dataset", "privacy", "clip", "noise"]
    ok = df[df["status"] == "ok"].copy()
    agg = {}
    for m in METRICS:
        if m in ok.columns:
            agg[m] = ["mean", "std", "count"]
    g = ok.groupby(keys).agg(agg)
    g.columns = ["_".join(c) for c in g.columns]
    g = g.reset_index()
    # failure rate per config
    fr = df.groupby(keys)["status"].apply(lambda s: (s != "ok").mean()).reset_index()
    fr.columns = keys + ["failure_rate"]
    return g.merge(fr, on=keys, how="outer")


def canonical(df):
    """Keep the default operating point (clip=1, noise=1) so DP-sensitivity rows
    don't create duplicate (model,dataset,seed) keys or pollute cross-model means."""
    return df[(df["clip"] == 1.0) & (df["noise"] == 1.0)]


def wilcoxon_vs_baseline(df, metric="worst_auc"):
    """Paired Wilcoxon: each privacy mode vs 'none', paired over (model,dataset,seed)."""
    from scipy.stats import wilcoxon
    ok = canonical(df[df["status"] == "ok"])
    base = ok[ok["privacy"] == "none"].set_index(["model", "dataset", "seed"])[metric]
    out = []
    for priv in ["clip", "adaptive", "dp"]:
        sub = ok[ok["privacy"] == priv].set_index(["model", "dataset", "seed"])[metric]
        j = pd.concat([base.rename("base"), sub.rename("x")], axis=1).dropna()
        if len(j) >= 6:
            try:
                stat, p = wilcoxon(j["base"], j["x"])
            except Exception:
                stat, p = np.nan, np.nan
            d = (j["x"] - j["base"]).mean()
            out.append({"privacy": priv, "metric": metric, "n_pairs": len(j),
                        "mean_delta": d, "wilcoxon_p": p})
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="results/runs")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    df = load_runs(args.runs)
    if df.empty:
        print("no runs found"); return
    df.to_csv(os.path.join(args.out, "all_runs.csv"), index=False)
    summ = summarize(df)
    summ.to_csv(os.path.join(args.out, "summary.csv"), index=False)
    for metric in ["worst_auc", "gene_mean_corr"]:
        w = wilcoxon_vs_baseline(df, metric)
        if not w.empty:
            w.to_csv(os.path.join(args.out, f"wilcoxon_{metric}.csv"), index=False)
    n_ok = (df["status"] == "ok").sum()
    print(f"runs={len(df)} ok={n_ok} failed={len(df)-n_ok}")
    print(f"configs summarized: {len(summ)}")
    print("wrote all_runs.csv, summary.csv, wilcoxon_*.csv")


if __name__ == "__main__":
    main()
