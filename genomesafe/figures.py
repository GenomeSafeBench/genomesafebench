"""Generate paper figures from aggregated benchmark tables.

  python -m genomesafe.figures --summary results/summary.csv \
      --runs results/all_runs.csv --out figs
"""
import argparse
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

MODELS = ["GAN", "VAE", "Diffusion", "Transformer"]
PRIV = ["none", "clip", "adaptive", "dp"]
MARK = {"none": "o", "clip": "s", "adaptive": "^", "dp": "D"}


def _mean_over_ds(summary):
    # canonical operating point only (clip=1, noise=1); DP sensitivity handled separately
    s = summary[(summary["clip"] == 1.0) & (summary["noise"] == 1.0)]
    num = s.select_dtypes("number").columns
    return s.groupby(["model", "privacy"])[list(num)].mean().reset_index()


def pareto(summary, out):
    g = _mean_over_ds(summary)
    fig, ax = plt.subplots(figsize=(7, 5.5))
    cmap = {m: c for m, c in zip(MODELS, plt.cm.tab10.colors)}
    for _, r in g.iterrows():
        ax.scatter(r["worst_auc_mean"], r["gene_mean_corr_mean"], s=160,
                   c=[cmap.get(r["model"], "gray")], marker=MARK.get(r["privacy"], "o"),
                   edgecolors="k", alpha=.85)
        ax.annotate(f"{r['model'][:4]}/{r['privacy'][:3]}",
                    (r["worst_auc_mean"], r["gene_mean_corr_mean"]),
                    fontsize=7, xytext=(4, 3), textcoords="offset points")
    ax.axvline(0.5, ls="--", c="gray", alpha=.6)
    ax.set_xlabel("Worst-case MIA AUC  (0.5 = private →)")
    ax.set_ylabel("Gene-mean correlation  (↑ = higher fidelity)")
    ax.set_title("Privacy–Utility Pareto Frontier")
    ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(os.path.join(out, "pareto.png"), dpi=150)
    plt.close(fig)


def heatmaps(summary, out):
    g = _mean_over_ds(summary)
    for metric, title in [("gene_mean_corr_mean", "Fidelity (gene-mean corr)"),
                          ("worst_auc_mean", "Leakage (worst MIA AUC)"),
                          ("failure_rate", "Failure rate")]:
        if metric not in g: continue
        piv = g.pivot(index="model", columns="privacy", values=metric)
        piv = piv.reindex(index=[m for m in MODELS if m in piv.index],
                          columns=[p for p in PRIV if p in piv.columns])
        fig, ax = plt.subplots(figsize=(5.5, 4))
        im = ax.imshow(piv.values, cmap="viridis", aspect="auto")
        ax.set_xticks(range(len(piv.columns))); ax.set_xticklabels(piv.columns)
        ax.set_yticks(range(len(piv.index))); ax.set_yticklabels(piv.index)
        for i in range(piv.shape[0]):
            for j in range(piv.shape[1]):
                v = piv.values[i, j]
                if np.isfinite(v):
                    ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                            color="w", fontsize=9)
        ax.set_title(title); fig.colorbar(im, ax=ax)
        fig.tight_layout()
        fig.savefig(os.path.join(out, f"heat_{metric}.png"), dpi=150)
        plt.close(fig)


def efficiency(summary, out):
    g = _mean_over_ds(summary)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, col, ttl in [(axes[0], "train_sec_mean", "Training time (s)"),
                         (axes[1], "peak_mem_mb_mean", "Peak GPU mem (MB)")]:
        if col not in g: continue
        piv = g.pivot(index="model", columns="privacy", values=col)
        piv = piv.reindex(index=[m for m in MODELS if m in piv.index],
                          columns=[p for p in PRIV if p in piv.columns])
        piv.plot(kind="bar", ax=ax, rot=0); ax.set_title(ttl); ax.grid(alpha=.3, axis="y")
    fig.tight_layout(); fig.savefig(os.path.join(out, "efficiency.png"), dpi=150)
    plt.close(fig)


def dp_sensitivity(runs, out):
    ok = runs[(runs["status"] == "ok") & (runs["privacy"] == "dp")]
    if ok.empty: return
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, x in zip(axes, ["noise", "clip"]):
        for m in MODELS:
            s = ok[ok["model"] == m].groupby(x)[["worst_auc", "gene_mean_corr"]].mean()
            if s.empty: continue
            ax.plot(s.index, s["worst_auc"], marker="o", label=f"{m} leak")
        ax.set_xlabel(x); ax.set_ylabel("worst MIA AUC"); ax.grid(alpha=.3)
        ax.axhline(0.5, ls="--", c="gray"); ax.legend(fontsize=7)
    axes[0].set_title("DP noise sensitivity"); axes[1].set_title("DP clip sensitivity")
    fig.tight_layout(); fig.savefig(os.path.join(out, "dp_sensitivity.png"), dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", default="results/summary.csv")
    ap.add_argument("--runs", default="results/all_runs.csv")
    ap.add_argument("--out", default="figs")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    summary = pd.read_csv(args.summary)
    runs = pd.read_csv(args.runs)
    pareto(summary, args.out); heatmaps(summary, args.out)
    efficiency(summary, args.out); dp_sensitivity(runs, args.out)
    print("figures written to", args.out)


if __name__ == "__main__":
    main()
