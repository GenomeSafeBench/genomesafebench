"""Build GenomeSafeBench SAFE@AAAI-27 figures and the main table from saved runs.

Input : analysis/output/all_runs_with_cohort.csv (written by analysis/reanalyse_runs.py
        from the per-run records in results/). No training, sampling, attack or
        inference is run here.
Output: figures/{pdf,svg,png}/fig{2,3,4}_*, analysis/output/{main_table,dataset_table}.tex
Run   : python analysis/reanalyse_runs.py && python analysis/build_figures.py
"""
import os
import shutil
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from scipy.stats import pearsonr  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Muted versions of the Okabe-Ito hues (orange, blue, bluish green, grey).
ARCH_COLOR = {"GAN": "#C99A5B", "VAE": "#5F82A8", "Transformer": "#6E9E8A", "Diffusion": "#A6A6A6"}
EDGE = "#4a4a4a"
MODE_MARKER = {"none": "o", "clip": "^", "adaptive": "v", "dp": "s"}
MODE_LABEL = {"none": "No protection", "clip": "Gradient clipping", "dp": "DP-SGD"}
GREY = "#8a8a8a"
COL_W, TEXT_W = 3.3, 7.0
MODELS = ["GAN", "VAE", "Transformer"]

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8.5,
    "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "legend.fontsize": 7.2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "pdf.fonttype": 42, "svg.fonttype": "none", "savefig.dpi": 300,
})


def panel_label(ax, letter, x=-0.18, y=1.04):
    ax.text(x, y, f"({letter})", transform=ax.transAxes, fontsize=9,
            fontweight="bold", va="bottom", ha="left")


def save(fig, name):
    for ext in ("pdf", "svg", "png"):
        os.makedirs(os.path.join(ROOT, "figures", ext), exist_ok=True)
        fig.savefig(os.path.join(ROOT, "figures", ext, f"{name}.{ext}"),
                    bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


df = pd.read_csv(os.path.join(ROOT, "analysis", "output", "all_runs_with_cohort.csv"))
ok = df[df.status == "ok"].copy()
prim = ok[ok.cohort == "primary"]
canon = ok[(ok["clip"] == 1.0) & (ok["noise"] == 1.0)]
pds = prim.groupby(["model", "privacy", "dataset"]).mean(numeric_only=True).reset_index()


def mean_sd(model, priv, col):
    s = pds[(pds.model == model) & (pds.privacy == priv)][col]
    return s.mean(), s.std(ddof=1)


def box_group(ax, data_by_pos, color, fade):
    """Boxplot in the Fig. 4 style: muted fill, lighter for unprotected runs."""
    for pos, v, f in data_by_pos:
        ax.boxplot(v, positions=[pos], widths=0.6, patch_artist=True, showfliers=False,
                   boxprops=dict(facecolor=color, alpha=f, lw=0.4, edgecolor=EDGE),
                   medianprops=dict(color=EDGE, lw=0.8), whiskerprops=dict(lw=0.5, color=EDGE),
                   capprops=dict(lw=0.5, color=EDGE))


def fig2():
    fig, axes = plt.subplots(1, 3, figsize=(TEXT_W, 2.15),
                             gridspec_kw={"width_ratios": [1.55, 0.8, 1.0], "wspace": 0.5})
    ALL = ["GAN", "VAE", "Transformer", "Diffusion"]
    # (a) worst-attack AUC per run, by generator and mechanism; gene-mean r above each group
    ax = axes[0]
    pos, lab, k = [], [], 0
    for m in ALL:
        items = []
        for p, f in (("none", 0.45), ("clip", 0.45), ("dp", 0.9)):
            items.append((k, prim[(prim.model == m) & (prim.privacy == p)].worst_auc, f))
            pos.append(k)
            lab.append({"none": "N", "clip": "C", "dp": "DP"}[p])
            k += 1
        box_group(ax, items, ARCH_COLOR[m], None)
        r = prim[(prim.model == m) & (prim.privacy == "none")].gene_mean_corr.mean()
        ax.text(k - 2, 1.0, {"Transformer": "Trans.", "Diffusion": "Diff."}.get(m, m),
                ha="center", fontsize=6.6, color=EDGE, fontweight="bold")
        ax.text(k - 2, 0.955, f"$r$ = {r:.3f}" if r > 0.1 else f"$r$ = {r:.2f}",
                ha="center", fontsize=6.0, color=EDGE)
        k += 0.5
    ax.axhline(0.5, color=GREY, lw=0.7, ls=(0, (4, 3)))
    ax.set_xticks(pos)
    ax.set_xticklabels(lab, fontsize=6.3)
    ax.set_ylim(0.45, 1.04)
    ax.set_ylabel("Worst-attack AUC (per run)")
    panel_label(ax, "a", x=-0.2, y=1.03)

    # (b) slope chart: model-access vs release-only AUC, no protection
    ax = axes[1]
    none = prim[prim.privacy == "none"]
    yl = {}
    for m in ALL:
        s = none[none.model == m]
        y = [s.loss_auc.mean(), s.nn_auc.mean()]
        ax.plot([0, 1], y, color=ARCH_COLOR[m], lw=1.2, marker="o", ms=3.5)
        yl[m] = y
    # direct labels on the left end, nudged apart where lines start close together
    left = {"Transformer": 0.0, "GAN": 0.006, "Diffusion": -0.006, "VAE": 0.0}
    for m in ALL:
        ax.text(-0.08, yl[m][0] + left[m], {"Transformer": "Trans.", "Diffusion": "Diff."}.get(m, m),
                ha="right", va="center", fontsize=6.3, color=EDGE)
    ax.axhline(0.5, color=GREY, lw=0.7, ls=(0, (4, 3)))
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Model\naccess", "Release\nonly"], fontsize=6.6)
    ax.set_xlim(-0.6, 1.2)
    ax.set_ylim(0.48, 0.73)
    ax.set_ylabel("Attack AUC (no protection)")
    panel_label(ax, "b", x=-0.62, y=1.03)

    # (c) matched change from no protection: bars = mean over 5 datasets, dots = datasets
    ax = axes[2]
    for i, m in enumerate(ALL):
        a = pds[(pds.model == m) & (pds.privacy == "none")].set_index("dataset").worst_auc
        for priv, dx, f in (("clip", -0.19, 0.45), ("adaptive", 0.19, 0.9)):
            b = pds[(pds.model == m) & (pds.privacy == priv)].set_index("dataset").worst_auc
            d = (b - a).dropna()
            ax.bar(i + dx, d.mean(), width=0.36, color=ARCH_COLOR[m], alpha=f, lw=0.4, edgecolor=EDGE)
            jit = np.linspace(-0.08, 0.08, len(d))
            ax.scatter(i + dx + jit, d, s=5, color=EDGE, lw=0, zorder=3)
    ax.axhline(0, color=EDGE, lw=0.6)
    ax.set_xticks(range(4))
    ax.set_xticklabels(["GAN", "VAE", "Trans.", "Diff."], fontsize=6.6)
    ax.set_ylim(-0.032, 0.032)
    ax.set_ylabel("Matched change in worst AUC")
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color="#9a9a9a", alpha=0.45, label="Clipping"),
                       plt.Rectangle((0, 0), 1, 1, color="#9a9a9a", alpha=0.9, label="Adaptive"),
                       Line2D([], [], marker="o", ls="", color=EDGE, ms=2.2, label="One dataset")],
              loc="upper right", fontsize=5.8, frameon=False, handlelength=1.0, handletextpad=0.3,
              borderaxespad=0.0)
    panel_label(ax, "c", x=-0.42, y=1.03)
    save(fig, "fig2_fidelity_leakage")


def fig3():
    from matplotlib.colors import LinearSegmentedColormap
    fig, axes = plt.subplots(2, 1, figsize=(COL_W, 4.4),
                             gridspec_kw={"height_ratios": [1.65, 1], "hspace": 0.5})
    c = canon[canon.privacy.isin(["none", "dp"]) & canon.model.isin(MODELS)]
    g = c.groupby(["model", "privacy", "dataset"]).agg(auc=("worst_auc", "mean"),
                                                       n=("n_train", "mean")).reset_index()
    n_lab = g.groupby("dataset").n.mean()
    order = n_lab.sort_values().index.tolist()
    # (a) heatmap: rows = datasets (smallest first), columns = generator x mechanism
    ax = axes[0]
    cols = [(m, p) for m in MODELS for p in ("none", "dp")]
    M = np.array([[g[(g.model == m) & (g.privacy == p) & (g.dataset == d)].auc.mean() for m, p in cols]
                  for d in order])
    cmap = LinearSegmentedColormap.from_list("muted", ["#f7f7f5", "#c9d3dc", "#7f97ad", "#4f6a84"])
    ax.imshow(M, cmap=cmap, vmin=0.5, vmax=0.95, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            ax.text(j, i, "--" if np.isnan(v) else f"{v:.2f}".lstrip("0"), ha="center", va="center",
                    fontsize=6.0, color="white" if v > 0.78 else "#2b2b2b")
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(["None", "DP"] * 3, fontsize=6.3)
    for j, m in enumerate(MODELS):
        ax.text(2 * j + 0.5, -1.15, {"Transformer": "Transformer"}.get(m, m), ha="center",
                fontsize=6.8, color=EDGE, fontweight="bold")
    for x in (1.5, 3.5):
        ax.axvline(x, color="white", lw=2)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([f"{d.replace('_', ' ')} ({int(round(n_lab[d])):,})" for d in order], fontsize=6.4)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    panel_label(ax, "a", x=-0.47, y=1.06)

    # (b) mean worst-attack AUC by training-set size group, Fig. 4 line style
    ax = axes[1]
    grp = {"wang": 0, "xin": 1, "muraro": 2, "segerstolpe": 2}
    g["grp"] = g.dataset.map(lambda d: grp.get(d, 3))
    labels = ["366\n(1)", "1,194\n(1)", "1,700\n(2)", "4,800\n(7)"]
    for m in MODELS:
        for p, ls, filled in (("none", "-", True), ("dp", (0, (3, 2)), False)):
            y = g[(g.model == m) & (g.privacy == p)].groupby("grp").auc.mean().reindex(range(4))
            ax.plot(range(4), y.values, color=ARCH_COLOR[m], ls=ls, lw=1.0, marker="o", ms=3.2,
                    mfc=ARCH_COLOR[m] if filled else "white", mec=ARCH_COLOR[m])
    ax.axhline(0.5, color=GREY, lw=0.7, ls=(0, (4, 3)))
    ax.set_xticks(range(4))
    ax.set_xticklabels(labels, fontsize=6.3)
    ax.set_xlabel("Training cells per run (datasets)")
    ax.set_ylabel("Worst-attack AUC")
    ax.set_ylim(0.47, 0.96)
    rs = []
    for p in ("none", "dp"):
        s = g[g.privacy == p]
        rs.append(pearsonr(np.log(s.n), s.auc)[0])
    hs = [Line2D([], [], color=ARCH_COLOR[m], lw=1.2, label={"Transformer": "Trans."}.get(m, m)) for m in MODELS]
    hs += [Line2D([], [], color=EDGE, ls="-", lw=1.0, label=f"None ($r$ = {rs[0]:.2f})"),
           Line2D([], [], color=EDGE, ls=(0, (3, 2)), lw=1.0, label=f"DP-SGD ($r$ = {rs[1]:.2f})")]
    ax.legend(handles=hs, loc="upper right", fontsize=5.8, frameon=False, ncol=2, handlelength=1.6,
              columnspacing=0.8, handletextpad=0.3, borderaxespad=0.0)
    panel_label(ax, "b", x=-0.25, y=1.03)
    save(fig, "fig3_consistency_coverage")


def fig4():
    fig, axes = plt.subplots(1, 3, figsize=(TEXT_W, 2.25),
                             gridspec_kw={"width_ratios": [1.15, 1.0, 1.25], "wspace": 0.55})
    short = {"Transformer": "Trans."}
    # (a) dumbbell: fidelity without protection (filled) to DP-SGD (hollow), clipping as a tick
    ax = axes[0]
    rows = []
    for m in MODELS:
        for col, lab in (("gene_mean_corr", "gene mean"), ("hvg_corr", "HVG")):
            rows.append((m, col, f"{short.get(m, m)}, {lab}"))
    for i, (m, col, _) in enumerate(rows):
        y = len(rows) - 1 - i
        a, c_, d = (mean_sd(m, p, col)[0] for p in ("none", "clip", "dp"))
        ax.annotate("", xy=(d, y), xytext=(a, y),
                    arrowprops=dict(arrowstyle="-|>", color=ARCH_COLOR[m], lw=1.0, shrinkA=2.5, shrinkB=2.5,
                                    mutation_scale=6))
        ax.plot(a, y, "o", ms=4, color=ARCH_COLOR[m], mec=EDGE, mew=0.4)
        ax.plot(c_, y, "|", ms=6, color=EDGE, mew=0.8)
        ax.plot(d, y, "o", ms=4, mfc="white", mec=ARCH_COLOR[m], mew=1.0)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[2] for r in rows][::-1], fontsize=6.3)
    ax.set_xlim(0.38, 1.03)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlabel("Correlation with training cells")
    ax.grid(axis="x", lw=0.3, color="#e3e3e3")
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color="#9a9a9a", mec=EDGE, mew=0.4, ms=4, label="None"),
                       Line2D([], [], marker="|", ls="", color=EDGE, ms=6, mew=0.8, label="Clip"),
                       Line2D([], [], marker="o", ls="", mfc="white", mec="#7a7a7a", ms=4, label="DP-SGD")],
              loc="lower left", fontsize=5.8, frameon=False, handletextpad=0.2, borderaxespad=0.1)
    panel_label(ax, "a", x=-0.62, y=1.03)

    # (b) strip plot of per-run detection AUC with mean bars
    ax = axes[1]
    rng = np.random.default_rng(0)
    pos, lab, k = [], [], 0
    for m in MODELS:
        for p, f in (("none", 0.45), ("dp", 0.95)):
            v = prim[(prim.model == m) & (prim.privacy == p)].detection_auc.values
            x = k + rng.uniform(-0.18, 0.18, len(v))
            ax.scatter(x, v, s=5, color=ARCH_COLOR[m], alpha=f, lw=0)
            ax.plot([k - 0.28, k + 0.28], [v.mean()] * 2, color=EDGE, lw=1.0)
            pos.append(k)
            lab.append("N" if p == "none" else "DP")
            k += 1
        ax.text(k - 1.5, 1.07, short.get(m, m), ha="center", fontsize=6.6, color=EDGE, fontweight="bold")
        k += 0.6
    ax.axhline(0.5, color=GREY, lw=0.7, ls=(0, (4, 3)))
    ax.set_xticks(pos)
    ax.set_xticklabels(lab, fontsize=6.3)
    ax.set_ylim(0.25, 1.12)
    ax.set_ylabel("Detection AUC (per run)")
    panel_label(ax, "b", x=-0.33, y=1.03)

    # (c) trade-off along the noise sweep: HVG fidelity vs worst-attack AUC
    ax = axes[2]
    sw = ok[(ok.privacy == "dp") & ok.dataset.isin(["xin", "baron"]) & (ok["clip"] == 1.0)]
    sig = [0.2, 0.5, 1.0, 2.0, 4.0]
    eps = sw.groupby("noise").epsilon.median().reindex(sig)
    for m in MODELS:
        s = sw[sw.model == m].groupby("noise")[["hvg_corr", "worst_auc"]].mean().reindex(sig)
        b = canon[(canon.privacy == "none") & (canon.model == m) & canon.dataset.isin(["xin", "baron"])]
        bx, by = b.hvg_corr.mean(), b.worst_auc.mean()
        ax.plot([bx, s.hvg_corr.iloc[0]], [by, s.worst_auc.iloc[0]], color=ARCH_COLOR[m], lw=0.8, ls=(0, (2, 2)))
        ax.plot(s.hvg_corr, s.worst_auc, color=ARCH_COLOR[m], lw=1.1, marker="o", ms=3, mfc="white",
                mec=ARCH_COLOR[m])
        ax.plot(bx, by, "o", ms=4.5, color=ARCH_COLOR[m], mec=EDGE, mew=0.4)
        ax.text(bx - 0.03, by, short.get(m, m), ha="right", va="center", fontsize=6.2, color=EDGE)
        if m == "Transformer":
            for j, sg in enumerate(sig):
                e_ = eps[sg]
                el = "$\\infty$" if not np.isfinite(e_) else (f"{e_:.0f}" if e_ >= 10 else f"{e_:.1f}")
                ax.text(s.hvg_corr.iloc[j], s.worst_auc.iloc[j] - 0.009, f"{sg:g}\n({el})", ha="center",
                        va="top", fontsize=5.3, color=EDGE, linespacing=0.9)
    ax.axhline(0.5, color=GREY, lw=0.7, ls=(0, (4, 3)))
    ax.set_xlabel("HVG correlation")
    ax.set_ylabel("Worst-attack AUC")
    ax.set_xlim(0.3, 1.04)
    ax.set_ylim(0.455, 0.79)
    ax.text(0.31, 0.775, "Labels: $\\sigma$ ($\\varepsilon$)\nFilled: no protection", fontsize=5.6,
            va="top", color=EDGE)
    panel_label(ax, "c", x=-0.3, y=1.03)
    save(fig, "fig4_dp_cost_detectability")


def main_table():
    def f(v):
        return f"$-${abs(v):.3f}" if v < 0 else f"{v:.3f}"
    lines = [r"\begin{tabular}{llccccccc}", r"\toprule",
             r"Model & Mech. & Gene $r$ & HVG $r$ & Det. & Loss & NN & Worst & Adv. \\", r"\midrule"]
    for i, m in enumerate(["GAN", "VAE", "Transformer", "Diffusion"]):
        if i:
            lines.append(r"\midrule")
        for p, pl in (("none", "None"), ("clip", "Clip"), ("dp", "DP")):
            s = prim[(prim.model == m) & (prim.privacy == p)]
            w, wsd = mean_sd(m, p, "worst_auc")
            name = {"Transformer": "Trans.", "Diffusion": "Diff."}.get(m, m)
            lines.append(" & ".join([name, pl, f(s.gene_mean_corr.mean()), f(s.hvg_corr.mean()),
                                     f(s.detection_auc.mean()), f(s.loss_auc.mean()), f(s.nn_auc.mean()),
                                     f"{w:.3f}\\,({wsd:.3f})", f(s.worst_adv.mean())]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(ROOT, "analysis", "output", "main_table.tex"), "w").write(
        "% Generated by analysis/build_figures.py from saved runs. Do not edit by hand.\n"
        + "\n".join(lines) + "\n")


def dataset_table():
    """Datasets with census counts and unprotected attack AUC per dataset (seed mean)."""
    cen = pd.read_csv(os.path.join(ROOT, "results", "dataset_census.csv")).set_index("dataset")
    c = canon[canon.privacy == "none"]
    g = c.groupby(["dataset", "model"])[["loss_auc", "nn_auc"]].mean().unstack("model")
    ntr = canon.groupby("dataset").n_train.mean()
    prim_ds = set(prim.dataset)
    # Datasets without completed runs (pancreas, tabula muris) are left out.
    order = [d for d in cen.cells.sort_values().index if d in ntr.index]
    ms = ["GAN", "VAE", "Transformer"]
    lines = [r"\begin{tabular}{lrrrrcccccc}", r"\toprule",
             r"& & & & & \multicolumn{3}{c}{Loss AUC} & \multicolumn{3}{c}{NN AUC} \\",
             r"\cmidrule(lr){6-8}\cmidrule(lr){9-11}",
             r"Dataset & Cells & Feat. & Types & $n_{\mathrm{tr}}$ & GAN & VAE & Trans. & GAN & VAE & Trans. \\",
             r"\midrule"]
    for ds in order:
        name = ds.replace("_", " ") + ("$^{*}$" if ds in prim_ds else "")
        row = [name, f"{cen.cells[ds]:,}", f"{cen.features[ds]:,}", f"{cen.classes[ds]}"]
        if ds in ntr.index:
            row.append(f"{int(round(ntr[ds])):,}")
            vals = [g["loss_auc"][m][ds] for m in ms] + [g["nn_auc"][m][ds] for m in ms]
            lo, nn = vals[:3], vals[3:]
            cells = []
            for grp in (lo, nn):
                mx = max(grp)
                cells += [(r"\textbf{%.3f}" % v) if v == mx else f"{v:.3f}" for v in grp]
            row += cells
        else:
            row += ["--"] + [r"\multicolumn{6}{c}{No completed runs}"]
        lines.append(" & ".join(row) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(ROOT, "analysis", "output", "dataset_table.tex"), "w").write(
        "% Generated by analysis/build_figures.py from saved runs. Do not edit by hand.\n"
        + "\n".join(lines) + "\n")


if __name__ == "__main__":
    fig2()
    fig3()
    fig4()
    main_table()
    dataset_table()
    print("figures and main_table.tex written", file=sys.stderr)
