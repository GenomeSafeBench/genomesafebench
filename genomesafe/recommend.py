"""Rule-based model recommender + decision matrix over the benchmark summary.

The recommender maps deployment constraints -> a ranked model/privacy choice,
using the aggregated benchmark as evidence. This is the deployment-decision
contribution: constraints in, defensible configuration out.
"""
import argparse
import numpy as np
import pandas as pd

# utility metric: higher gene_mean_corr better; privacy: lower worst_auc better.


def _score(row, priority):
    util = row.get("gene_mean_corr_mean", np.nan)
    leak = row.get("worst_auc_mean", np.nan)          # 0.5 ideal
    priv = 1.0 - abs(leak - 0.5) * 2 if np.isfinite(leak) else np.nan  # 1 ideal
    if priority == "privacy":
        return 0.75 * priv + 0.25 * util
    if priority == "utility":
        return 0.75 * util + 0.25 * priv
    return 0.5 * util + 0.5 * priv


def recommend(summary, priority="balanced", max_epsilon=None,
              max_train_sec=None, max_mem_mb=None, min_utility=None, dataset=None):
    df = summary.copy()
    if {"clip", "noise"}.issubset(df.columns):
        df = df[(df["clip"] == 1.0) & (df["noise"] == 1.0)]  # canonical operating point
    if dataset:
        df = df[df["dataset"] == dataset]
    # aggregate across datasets if not filtered
    if not dataset:
        keys = ["model", "privacy"]
        num = df.select_dtypes("number").columns
        df = df.groupby(keys)[list(num)].mean().reset_index()
    if max_epsilon is not None and "epsilon_mean" in df:
        df = df[(df["privacy"] != "dp") | (df["epsilon_mean"] <= max_epsilon)]
    if max_train_sec is not None and "train_sec_mean" in df:
        df = df[df["train_sec_mean"] <= max_train_sec]
    if max_mem_mb is not None and "peak_mem_mb_mean" in df:
        df = df[df["peak_mem_mb_mean"] <= max_mem_mb]
    if min_utility is not None and "gene_mean_corr_mean" in df:
        df = df[df["gene_mean_corr_mean"] >= min_utility]
    if df.empty:
        return None, df
    df["fit_score"] = df.apply(lambda r: _score(r, priority), axis=1)
    df = df.sort_values("fit_score", ascending=False)
    return df.iloc[0], df


def decision_matrix(summary):
    """Best (model, privacy) per deployment scenario."""
    scenarios = [
        ("Highest fidelity", dict(priority="utility")),
        ("Strongest privacy", dict(priority="privacy")),
        ("Best balanced", dict(priority="balanced")),
        ("Low compute (<=2s train)", dict(priority="balanced", max_train_sec=2.0)),
        ("Low memory (<=1.5GB)", dict(priority="balanced", max_mem_mb=1500)),
        ("Formal DP (eps<=10)", dict(priority="privacy", max_epsilon=10)),
    ]
    rows = []
    for name, kw in scenarios:
        best, _ = recommend(summary, **kw)
        if best is not None:
            rows.append({
                "scenario": name,
                "model": best["model"], "privacy": best["privacy"],
                "gene_mean_corr": round(best.get("gene_mean_corr_mean", np.nan), 3),
                "worst_auc": round(best.get("worst_auc_mean", np.nan), 3),
                "train_sec": round(best.get("train_sec_mean", np.nan), 1),
                "peak_mem_mb": round(best.get("peak_mem_mb_mean", np.nan), 0),
            })
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", default="results/summary.csv")
    ap.add_argument("--out", default="results/decision_matrix.csv")
    args = ap.parse_args()
    summary = pd.read_csv(args.summary)
    dm = decision_matrix(summary)
    dm.to_csv(args.out, index=False)
    print(dm.to_string(index=False))


if __name__ == "__main__":
    main()
