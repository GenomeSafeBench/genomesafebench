"""Generate LaTeX tables for the paper from aggregated benchmark CSVs.

Writes paper/tables/{dataset_table,main_table,failure_table,decision_matrix,
attack_table,efficiency_table}.tex
"""
import argparse
import os
import numpy as np
import pandas as pd

MODELS = ["GAN", "VAE", "Diffusion", "Transformer"]
PRIV = ["none", "clip", "adaptive", "dp"]
PRIV_LABEL = {"none": "None", "clip": "Clip", "adaptive": "Adapt", "dp": "DP-SGD"}


def _fmt(m, s, nd=3):
    if not np.isfinite(m):
        return "--"
    if np.isfinite(s):
        return f"{m:.{nd}f}\\,$\\pm$\\,{s:.{nd}f}"
    return f"{m:.{nd}f}"


def dataset_table(census, out):
    df = pd.read_csv(census)
    lines = [r"\begin{table}[t]\centering\small",
             r"\caption{The 13 single-cell genomap datasets in GenomeSafeBench.}",
             r"\label{tab:datasets}",
             r"\begin{tabular}{lrrr}\toprule",
             r"Dataset & Cells & Features & Cell types \\\midrule"]
    for _, r in df.iterrows():
        lines.append(f"{r['dataset'].replace('_',chr(92)+'_')} & {int(r['cells'])} & "
                     f"{int(r['features'])} & {int(r['classes'])} \\\\")
    lines += [r"\bottomrule\end{tabular}\end{table}"]
    _w(out, "dataset_table", lines)


def main_table(summary, out):
    df = pd.read_csv(summary)
    df = df[(df["clip"] == 1.0) & (df["noise"] == 1.0)]   # canonical operating point
    num = df.select_dtypes("number").columns
    g = df.groupby(["model", "privacy"])[list(num)].mean().reset_index()
    lines = [r"\begin{table*}[t]\centering\small",
             r"\caption{Privacy--utility--efficiency by architecture and privacy "
             r"mode (mean over 5 datasets $\times$ 5 seeds). Fidelity: gene-mean "
             r"correlation ($\uparrow$). Privacy: worst-case MIA AUC "
             r"($0.5$ ideal). Cost: train seconds, peak GPU MB.}",
             r"\label{tab:main}",
             r"\begin{tabular}{llccccc}\toprule",
             r"Model & Privacy & Gene corr $\uparrow$ & HVG corr $\uparrow$ & "
             r"Detect AUC & Worst MIA AUC & Train (s) \\\midrule"]
    for m in MODELS:
        for p in PRIV:
            r = g[(g.model == m) & (g.privacy == p)]
            if r.empty:
                continue
            r = r.iloc[0]
            def gm(c): return r[c] if c in r else np.nan
            lines.append(
                f"{m} & {PRIV_LABEL[p]} & "
                f"{_fmt(gm('gene_mean_corr_mean'), gm('gene_mean_corr_std'))} & "
                f"{_fmt(gm('hvg_corr_mean'), gm('hvg_corr_std'))} & "
                f"{_fmt(gm('detection_auc_mean'), gm('detection_auc_std'))} & "
                f"{_fmt(gm('worst_auc_mean'), gm('worst_auc_std'))} & "
                f"{gm('train_sec_mean'):.1f} \\\\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines += [r"\end{tabular}\end{table*}"]
    _w(out, "main_table", lines)


def failure_table(all_runs, out):
    df = pd.read_csv(all_runs)
    fails = df[df["status"] != "ok"]
    lines = [r"\begin{table}[t]\centering\small",
             r"\caption{Failure modes surfaced by the sweep and their resolutions.}",
             r"\label{tab:failure}",
             r"\begin{tabular}{llr}\toprule",
             r"Model / mode & Failure signature & \# \\\midrule"]
    if fails.empty:
        lines.append(r"\multicolumn{3}{c}{No unresolved failures after fixes.} \\")
    else:
        grp = fails.groupby(["model", "privacy", "error"]).size().reset_index(name="n")
        for _, r in grp.sort_values("n", ascending=False).head(12).iterrows():
            err = str(r["error"])[:48].replace("_", r"\_").replace("&", r"\&")
            lines.append(f"{r['model']}/{r['privacy']} & {err} & {int(r['n'])} \\\\")
    lines += [r"\bottomrule\end{tabular}\end{table}"]
    _w(out, "failure_table", lines)


def decision_matrix_table(dm_csv, out):
    df = pd.read_csv(dm_csv)
    lines = [r"\begin{table}[t]\centering\small",
             r"\caption{Constraint-conditioned recommendations from the "
             r"GenomeSafeBench recommender.}",
             r"\label{tab:decision}",
             r"\begin{tabular}{lllcc}\toprule",
             r"Scenario & Model & Privacy & Gene corr & Worst AUC \\\midrule"]
    for _, r in df.iterrows():
        lines.append(f"{r['scenario']} & {r['model']} & {r['privacy']} & "
                     f"{r['gene_mean_corr']:.3f} & {r['worst_auc']:.3f} \\\\")
    lines += [r"\bottomrule\end{tabular}\end{table}"]
    _w(out, "decision_matrix", lines)


def _w(out, name, lines):
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, name + ".tex"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("wrote", name + ".tex")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="paper/tables")
    args = ap.parse_args()
    R = args.results
    if os.path.exists(f"{R}/dataset_census.csv"):
        dataset_table(f"{R}/dataset_census.csv", args.out)
    if os.path.exists(f"{R}/summary.csv"):
        main_table(f"{R}/summary.csv", args.out)
    if os.path.exists(f"{R}/all_runs.csv"):
        failure_table(f"{R}/all_runs.csv", args.out)
    if os.path.exists(f"{R}/decision_matrix.csv"):
        decision_matrix_table(f"{R}/decision_matrix.csv", args.out)


if __name__ == "__main__":
    main()
