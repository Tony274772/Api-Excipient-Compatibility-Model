"""Figure 7 - The 22-pair external set as an instrument.

(a) validation against external PR-AUC for all 110 configurations
(b) within-configuration seed spread against between-configuration spread
(c) per-pair predicted probability for the 22 pairs across the five seeds
"""

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

import common as C
import style as S


def build():
    S.use_paper_style()
    m = C.grid_cell_means()
    ho = C.grid_heldout()

    fig = plt.figure(figsize=(S.COL2, 5.1))
    gs = fig.add_gridspec(2, 2, hspace=0.52, wspace=0.30,
                          height_ratios=[1, 1.15],
                          left=0.085, right=0.975, top=0.92, bottom=0.085)

    # ---------------------------------------------------------------- (a) val vs external
    ax = fig.add_subplot(gs[0, 0])
    hm = ho.groupby("cell").heldout_pr_auc.mean()
    common = [c for c in m.index if c in hm.index]
    xv = m.loc[common, "pr"].values
    yv = hm.loc[common].values
    rho, p = stats.spearmanr(xv, yv)
    ax.plot(xv, yv, "o", color=S.BLUE, ms=3, alpha=0.6, markeredgewidth=0)
    sl, ic = np.polyfit(xv, yv, 1)
    xs = np.linspace(xv.min(), xv.max(), 20)
    ax.plot(xs, sl * xs + ic, color=S.INK, linewidth=1.1, zorder=4)
    for name, lab in (("dmpnn__x_maccs", "ARES"), ("maccs", "MACCS alone")):
        if name in common:
            i = common.index(name)
            ax.plot(xv[i], yv[i], "o", color=S.VERMILION, ms=5, zorder=5)
            ax.annotate(lab, (xv[i], yv[i]), textcoords="offset points",
                        xytext=(5, 4), fontsize=6.2, color=S.VERMILION,
                        fontweight="bold")
    ax.set_xlabel("Validation PR-AUC")
    ax.set_ylabel("External PR-AUC (22 pairs)")
    S.grid_y(ax, alpha=0.6)
    ax.text(0.03, 0.95, f"Spearman $\\rho$ = {rho:+.3f}  (p = {p:.3f})\n"
                        f"{len(common)} configurations",
            transform=ax.transAxes, fontsize=6.3, va="top", color=S.INK)
    S.panel_label(ax, "a", dx=-0.21)

    # ---------------------------------------------------------------- (b) noise vs signal
    ax = fig.add_subplot(gs[0, 1])
    within = ho.groupby("cell").heldout_pr_auc.std().dropna()
    between = hm.std()
    ax.hist(within, bins=22, color=S.BLUE, alpha=0.65, linewidth=0,
            label="within a configuration\n(across its 5 seeds)")
    ax.axvline(within.median(), color=S.BLUE, linewidth=1.4)
    ax.axvline(between, color=S.VERMILION, linewidth=1.6)
    ax.set_xlabel("SD of external PR-AUC")
    ax.set_ylabel("Configurations")
    S.grid_y(ax, alpha=0.6)
    ax.annotate(f"between configurations\n{between:.4f}",
                xy=(between, ax.get_ylim()[1] * 0.70),
                xytext=(between * 1.18, ax.get_ylim()[1] * 0.86),
                fontsize=6.2, color=S.VERMILION, fontweight="bold",
                arrowprops=dict(arrowstyle="-", color=S.VERMILION, lw=0.6))
    ax.annotate(f"median within\n{within.median():.4f}",
                xy=(within.median(), ax.get_ylim()[1] * 0.45),
                xytext=(within.median() * 1.25, ax.get_ylim()[1] * 0.52),
                fontsize=6.2, color=S.BLUE, fontweight="bold",
                arrowprops=dict(arrowstyle="-", color=S.BLUE, lw=0.6))
    ax.text(0.5, 1.04, "seed noise exceeds the spread between models",
            transform=ax.transAxes, ha="center", fontsize=6.6,
            color=S.INK, fontweight="bold")
    S.panel_label(ax, "b", dx=-0.21)

    # ---------------------------------------------------------------- (c) per pair
    ax = fig.add_subplot(gs[1, :])
    hp = C.ablation_heldout_preds("full")
    seeds = sorted(hp)
    base = hp[seeds[0]]
    P = np.vstack([hp[s].probability.values for s in seeds])
    ens = P.mean(axis=0)
    thr = np.mean([0.754])  # ensemble threshold from the collected summary
    order = np.argsort(ens)
    labels = [f"{a[:17]} + {b[:19]}" for a, b in
              zip(base.Api_name, base.Excipient_name)]
    yv = np.arange(len(order))
    for i, o in enumerate(order):
        ax.plot(P[:, o], [i] * P.shape[0], "o", color=S.REPLICATE, ms=3,
                zorder=2)
    truth = base.label.values[order]
    ens_o = ens[order]
    pred_o = (ens_o >= thr).astype(int)
    wrong = pred_o != truth
    ax.scatter(ens_o[~wrong], yv[~wrong], marker="D", s=22,
               color=[S.INCOMPATIBLE if t else S.COMPATIBLE
                      for t in truth[~wrong]], zorder=4, edgecolor=S.SURFACE,
               linewidth=0.6)
    ax.scatter(ens_o[wrong], yv[wrong], marker="D", s=30, facecolor="none",
               edgecolor=S.INK, linewidth=1.3, zorder=5)
    ax.axvline(thr, color=S.INK, linewidth=1.0, linestyle="--", zorder=1)
    ax.set_yticks(yv)
    ax.set_yticklabels([labels[o] for o in order], fontsize=5.8)
    for i, o in enumerate(order):
        ax.get_yticklabels()[i].set_color(
            S.INCOMPATIBLE if base.label.values[o] else S.COMPATIBLE)
    ax.set_xlabel("Predicted probability (grey = individual seeds, "
                  "diamond = 5-seed ensemble)")
    ax.set_xlim(-0.03, 1.03)
    S.grid_x(ax, alpha=0.6)
    ax.text(thr + 0.012, len(order) - 0.6, f"ensemble threshold {thr:.3f}",
            fontsize=6, color=S.INK)
    for i in np.where(wrong)[0]:
        ax.annotate("ensemble error", (ens_o[i], i), textcoords="offset points",
                    xytext=(10, 0), fontsize=6.2, color=S.INK, va="center",
                    fontweight="bold")
    ax.text(0.0, 1.015, "label colour: incompatible / compatible",
            transform=ax.transAxes, fontsize=6.2, color=S.INK_MUTED)
    S.panel_label(ax, "c", dx=-0.235, dy=1.01)

    return fig


if __name__ == "__main__":
    S.save(build(), "fig07_external")
