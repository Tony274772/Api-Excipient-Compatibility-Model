"""Figure 3 - The published labels are confounded with their source.

(a) ROC for the four structure-free baselines, with ARES overlaid
(b) drug molecular weight by label      (c) rows per drug by label
(d) the 533 drugs ordered by incompatible fraction
"""

import matplotlib.pyplot as plt
import numpy as np

import common as C
import style as S


def build():
    S.use_paper_style()
    mt = C.molecule_table()
    drugs = mt[mt.role == "API"].copy()

    fig = plt.figure(figsize=(S.COL2, 4.3))
    gs = fig.add_gridspec(2, 3, hspace=0.62, wspace=0.42,
                          left=0.075, right=0.975, top=0.90, bottom=0.11)

    # ---------------------------------------------------------------- (a) ROC
    ax = fig.add_subplot(gs[:, 0])
    base = C.structure_free_baselines()
    for (name, (y, s)), col in zip(base.items(), S.CATEGORICAL):
        fpr, tpr, auc = C.roc_curve_(y, s)
        ax.plot(fpr, tpr, color=col, linewidth=1.3, label=f"{name} ({auc:.3f})")
    # the model itself, averaged over its five seeds
    preds = C.ablation_val_preds("full")
    if preds:
        p0 = list(preds.values())[0]
        mean_p = np.mean([df.probability.values for df in preds.values()], axis=0)
        fpr, tpr, auc = C.roc_curve_(p0.label.values, mean_p)
        ax.plot(fpr, tpr, color=S.INK, linewidth=1.8, zorder=5,
                label=f"ARES, 5-seed ensemble ({auc:.3f})")
    ax.plot([0, 1], [0, 1], color=S.GRID, linewidth=0.8, linestyle="--", zorder=0)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_aspect("equal")
    S.grid_y(ax, alpha=0.6)
    ax.legend(loc="lower right", fontsize=5.6, handlelength=1.3,
              borderpad=0.2, labelspacing=0.3)
    ax.set_title("Baselines: leave-one-out over all 3,544 pairs;\nnone reads any structure",
                 fontsize=6.8, color=S.INK_MUTED, pad=4)
    S.panel_label(ax, "a", dx=-0.22)

    # ------------------------------------------------- drug-level label groups
    ever = drugs[drugs.incompatible > 0]
    never = drugs[drugs.incompatible == 0]

    # ---------------------------------------------------------------- (b) MW
    ax = fig.add_subplot(gs[0, 1])
    parts = ax.violinplot([never.mol_wt.dropna(), ever.mol_wt.dropna()],
                          showextrema=False, showmedians=True, widths=0.8)
    for pc, col in zip(parts["bodies"], [S.COMPATIBLE, S.INCOMPATIBLE]):
        pc.set_facecolor(col)
        pc.set_alpha(0.55)
        pc.set_edgecolor(col)
    parts["cmedians"].set_color(S.INK)
    parts["cmedians"].set_linewidth(1.1)
    ax.set_xticks([1, 2])
    ax.set_xticklabels([f"never\n(n={len(never)})", f"ever\n(n={len(ever)})"],
                       fontsize=6.3)
    ax.set_ylabel("Drug MW (Da)")
    S.grid_y(ax, alpha=0.6)
    S.panel_label(ax, "b", dx=-0.34)

    # ---------------------------------------------------------------- (c) rows per drug
    ax = fig.add_subplot(gs[0, 2])
    parts = ax.violinplot([never.rows, ever.rows], showextrema=False,
                          showmedians=True, widths=0.8)
    for pc, col in zip(parts["bodies"], [S.COMPATIBLE, S.INCOMPATIBLE]):
        pc.set_facecolor(col)
        pc.set_alpha(0.55)
        pc.set_edgecolor(col)
    parts["cmedians"].set_color(S.INK)
    parts["cmedians"].set_linewidth(1.1)
    ax.set_xticks([1, 2])
    ax.set_xticklabels(["never", "ever"], fontsize=6.3)
    ax.set_ylabel("Pairs per drug")
    ax.set_yscale("log")
    S.grid_y(ax, alpha=0.6)
    ax.text(0.5, 1.04, f"median {never.rows.median():.0f} vs {ever.rows.median():.0f}",
            transform=ax.transAxes, ha="center", fontsize=6.2, color=S.INK_MUTED)
    S.panel_label(ax, "c", dx=-0.34)

    # ---------------------------------------------------------------- (d) bimodality
    ax = fig.add_subplot(gs[1, 1:])
    f = np.sort(drugs.inc_frac.values)
    x = np.arange(len(f))
    both = int(((drugs.inc_frac > 0) & (drugs.inc_frac < 1)).sum())
    all0 = int((drugs.inc_frac == 0).sum())
    all1 = int((drugs.inc_frac == 1).sum())
    ax.fill_between(x, 0, f, color=S.BLUE, alpha=0.30, linewidth=0)
    ax.plot(x, f, color=S.BLUE, linewidth=1.3)
    ax.set_xlabel("Drugs, ordered by incompatible fraction")
    ax.set_ylabel("Incompatible fraction")
    ax.set_ylim(-0.03, 1.03)
    S.grid_y(ax, alpha=0.6)
    ax.annotate(f"{all0} drugs entirely compatible", xy=(all0 * 0.5, 0.02),
                xytext=(5, 0.42), fontsize=6.3, color=S.INK,
                arrowprops=dict(arrowstyle="-", color=S.INK_MUTED, lw=0.6))
    ax.annotate(f"{all1} entirely incompatible", xy=(len(f) - all1 / 2, 0.99),
                xytext=(len(f) * 0.52, 0.72), fontsize=6.3, color=S.INK, ha="right",
                arrowprops=dict(arrowstyle="-", color=S.INK_MUTED, lw=0.6))
    ax.text(0.5, 1.05, f"only {both} of {len(drugs)} drugs carry both labels",
            transform=ax.transAxes, ha="center", fontsize=6.8,
            color=S.INCOMPATIBLE, fontweight="bold")
    S.panel_label(ax, "d", dx=-0.115)

    return fig


if __name__ == "__main__":
    S.save(build(), "fig03_confounding")
