"""Figure 1 - Composition of the 3,544-pair corpus.

(a) pairs per drug and per excipient      (c) drug molecular weight by label
(b) 20 most frequent excipients           (d) label balance
"""

import matplotlib.pyplot as plt
import numpy as np

import common as C
import style as S


def build():
    S.use_paper_style()
    corpus = C.raw_corpus()
    mt = C.molecule_table()
    drugs = mt[mt.role == "API"]
    exc = mt[mt.role == "Excipient"]

    fig = plt.figure(figsize=(S.COL2, 5.0))
    gs = fig.add_gridspec(3, 2, hspace=0.62, wspace=0.62,
                          width_ratios=[1, 1.05],
                          height_ratios=[1, 1, 0.30],
                          left=0.085, right=0.965, top=0.90, bottom=0.085)

    # ---------------------------------------------------------------- (a) concentration
    ax = fig.add_subplot(gs[0, 0])
    bins = np.logspace(0, np.log10(max(drugs.rows.max(), exc.rows.max())) + 0.05, 22)
    ax.hist(drugs.rows, bins=bins, color=S.BLUE, alpha=0.75, label="Drugs")
    ax.hist(exc.rows, bins=bins, histtype="step", color=S.VERMILION,
            linewidth=1.4, label="Excipients")
    ax.set_xscale("log")
    ax.set_xlabel("Pairs per molecule")
    ax.set_ylabel("Molecules")
    S.grid_y(ax)
    # Direct labels: identity never rests on colour alone.
    ax.text(0.95, 0.88, f"Drugs (n={len(drugs)})", transform=ax.transAxes,
            ha="right", color=S.BLUE, fontsize=7, fontweight="bold")
    ax.text(0.95, 0.76, f"Excipients (n={len(exc)})", transform=ax.transAxes,
            ha="right", color=S.VERMILION, fontsize=7, fontweight="bold")
    med_d, med_e = drugs.rows.median(), exc.rows.median()
    ax.text(0.95, 0.60, f"median {med_d:.0f} vs {med_e:.0f}", transform=ax.transAxes,
            ha="right", color=S.INK_MUTED, fontsize=6.5)
    S.panel_label(ax, "a")

    # ---------------------------------------------------------------- (b) top excipients
    ax = fig.add_subplot(gs[:, 1])
    top = exc.nlargest(20, "rows").sort_values("rows")
    # Magnitude = bar length; incompatible fraction = ONE hue, light -> dark.
    norm = plt.Normalize(0, max(top.inc_frac.max(), 0.001))
    colors = S.SEQ(norm(top.inc_frac.values))
    ax.barh(np.arange(len(top)), top.rows.values, color=colors,
            edgecolor=S.SURFACE, linewidth=0.8, height=0.78)
    ax.set_yticks(np.arange(len(top)))
    ax.set_yticklabels([(n[:21] + "..." if len(n) > 24 else n) for n in top.name],
                       fontsize=6.2)
    ax.set_xlabel("Pairs in corpus")
    S.grid_x(ax)
    for i, (r, f) in enumerate(zip(top.rows.values, top.inc_frac.values)):
        ax.text(r + 0.6, i, f"{f:.0%}", va="center", fontsize=6,
                color=S.INK_MUTED)
    ax.set_xlim(0, top.rows.max() * 1.16)
    sm = plt.cm.ScalarMappable(cmap=S.SEQ, norm=norm)
    cb = fig.colorbar(sm, ax=ax, orientation="horizontal", pad=0.085,
                      fraction=0.045, aspect=34)
    cb.set_label("Incompatible fraction (bar fill)", fontsize=6.5)
    cb.ax.tick_params(labelsize=6)
    cb.outline.set_visible(False)
    ax.set_title("Twenty most frequent excipients", fontsize=7.5,
                 color=S.INK_MUTED, pad=4)
    S.panel_label(ax, "b", dx=-0.42, dy=1.015)

    # ---------------------------------------------------------------- (c) drug MW by label
    ax = fig.add_subplot(gs[1, 0])
    # A drug's label here is whether it EVER appears as incompatible, which is the
    # quantity panel (d) of Figure 3 expands on.
    ever = drugs[drugs.incompatible > 0].mol_wt.dropna()
    never = drugs[drugs.incompatible == 0].mol_wt.dropna()
    bins = np.linspace(0, 900, 26)
    ax.hist(never, bins=bins, color=S.COMPATIBLE, alpha=0.70,
            label="never incompatible")
    ax.hist(ever, bins=bins, histtype="step", color=S.INCOMPATIBLE,
            linewidth=1.4, label="ever incompatible")
    ax.set_xlabel("Drug molecular weight (Da)")
    ax.set_ylabel("Drugs")
    S.grid_y(ax)
    ax.legend(loc="upper right", fontsize=6.3, handlelength=1.1)
    ax.text(0.97, 0.52, f"median {never.median():.0f} vs {ever.median():.0f} Da",
            transform=ax.transAxes, ha="right", fontsize=6.5, color=S.INK_MUTED)
    S.panel_label(ax, "c")

    # ---------------------------------------------------------------- (d) label balance
    # A two-value split is a single stacked bar, not a pie.
    ax = fig.add_subplot(gs[2, 0])
    n = len(corpus)
    n_pos = int(corpus.label.sum())
    n_neg = n - n_pos
    ax.barh([0], [n_neg], color=S.COMPATIBLE, height=0.8)
    # 2 px surface gap between adjacent fills
    ax.barh([0], [n_pos], left=[n_neg], color=S.INCOMPATIBLE, height=0.8,
            edgecolor=S.SURFACE, linewidth=1.6)
    ax.set_xlim(0, n)
    ax.axis("off")
    ax.set_ylim(-0.75, 0.75)
    ax.text(n_neg / 2, 0, f"compatible  {n_neg:,}  ({n_neg/n:.1%})", ha="center",
            va="center", fontsize=6.6, color=S.SURFACE, fontweight="bold")
    ax.text(n * 0.995, -0.72, f"incompatible {n_pos:,} ({n_pos/n:.1%})",
            ha="right", va="top", fontsize=6.6, color=S.INCOMPATIBLE,
            fontweight="bold")
    ax.text(-0.155, 0.72, "(d)", fontsize=9, fontweight="bold", va="bottom",
            color=S.INK, transform=ax.transAxes)
    ax.text(0.0, 1.05, f"Label balance, all {n:,} published pairs",
            transform=ax.transAxes, ha="left", fontsize=7, color=S.INK_MUTED)

    return fig


if __name__ == "__main__":
    S.save(build(), "fig01_corpus")
