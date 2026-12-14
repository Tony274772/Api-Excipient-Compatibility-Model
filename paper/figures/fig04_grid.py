"""Figure 4 - The representation grid: 110 configurations, 550 runs.

(a) primary x secondary heatmap, diverging about the floor
(b) all 110 cells ranked, with the floor and the detectable band
(c) the nine single representations against the floor, per seed
(d) shuffled controls against their real counterparts
"""

import matplotlib.pyplot as plt
import numpy as np

import common as C
import style as S

REPS = ["maccs", "morgan", "pubchemfp", "mol2vec", "chemberta", "molformer",
        "dmpnn", "gat", "gin"]
NICE = {"maccs": "MACCS", "morgan": "Morgan", "pubchemfp": "PubChem",
        "mol2vec": "mol2vec", "chemberta": "ChemBERTa", "molformer": "MoLFormer",
        "dmpnn": "D-MPNN", "gat": "GAT", "gin": "GIN"}
DETECTABLE = 0.022   # pre-registered, 5 seeds


def build():
    S.use_paper_style()
    per_seed = C.grid_per_seed()
    m = C.grid_cell_means()
    floor = m.loc["floor", "pr"]

    pv = per_seed.pivot_table(index="cell", columns="seed", values="val_pr_auc")

    fig = plt.figure(figsize=(S.COL2, 6.6))
    gs = fig.add_gridspec(3, 2, hspace=0.55, wspace=0.30,
                          height_ratios=[1.25, 0.95, 0.95],
                          left=0.09, right=0.97, top=0.94, bottom=0.07)

    # ---------------------------------------------------------------- (a) heatmap
    ax = fig.add_subplot(gs[0, :])
    cols = ["none"] + REPS
    M = np.full((len(REPS), len(cols)), np.nan)
    for i, p in enumerate(REPS):
        for j, s in enumerate(cols):
            cell = p if s == "none" else f"{p}__x_{s}"
            if cell in m.index:
                M[i, j] = m.loc[cell, "pr"]
    # Polarity about the floor: two hues, NEUTRAL GREY midpoint at the floor itself.
    span = np.nanmax(np.abs(M - floor))
    im = ax.imshow(M, cmap=S.DIV, vmin=floor - span, vmax=floor + span,
                   aspect="auto")
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(["none"] + [NICE[r] for r in REPS], rotation=38,
                       ha="right", fontsize=6.5)
    ax.set_yticks(range(len(REPS)))
    ax.set_yticklabels([NICE[r] for r in REPS], fontsize=6.5)
    ax.set_xlabel("Secondary description", fontsize=7.5)
    ax.set_ylabel("Primary description", fontsize=7.5)
    for i in range(len(REPS)):
        for j in range(len(cols)):
            if np.isnan(M[i, j]):
                ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1,
                                           facecolor="#f4f4f4", edgecolor=S.SURFACE,
                                           linewidth=1.2, zorder=2))
            else:
                ax.text(j, i, f"{M[i, j]:.3f}", ha="center", va="center",
                        fontsize=5.4, color=S.INK, zorder=3)
    ax.set_xticks(np.arange(-.5, len(cols), 1), minor=True)
    ax.set_yticks(np.arange(-.5, len(REPS), 1), minor=True)
    ax.grid(which="minor", color=S.SURFACE, linewidth=1.2)
    ax.tick_params(which="minor", length=0)
    cb = fig.colorbar(im, ax=ax, pad=0.012, fraction=0.022, aspect=22)
    cb.set_label("Validation PR-AUC", fontsize=6.5)
    cb.ax.tick_params(labelsize=6)
    cb.outline.set_visible(False)
    cb.ax.axhline(floor, color=S.INK, linewidth=1.0)
    cb.ax.text(1.9, floor, "floor", transform=cb.ax.get_yaxis_transform(),
               fontsize=6, va="center", color=S.INK)
    ax.set_title("Grey midpoint = the no-description floor; the diagonal is undefined",
                 fontsize=6.8, color=S.INK_MUTED, pad=4)
    S.panel_label(ax, "a", dx=-0.075, dy=1.10)

    # ---------------------------------------------------------------- (b) ranked
    ax = fig.add_subplot(gs[1, :])
    r = m.sort_values("pr", ascending=False)
    x = np.arange(len(r))
    is_shuf = r.index.str.contains("shuf")
    ax.axhspan(floor - DETECTABLE, floor + DETECTABLE, color=S.GRID, alpha=0.55,
               zorder=0, linewidth=0)
    ax.axhline(floor, color=S.INK_MUTED, linewidth=0.9, linestyle="--", zorder=1)
    ax.errorbar(x[~is_shuf], r.pr.values[~is_shuf], yerr=r.pr_sd.values[~is_shuf],
                fmt="o", ms=2.2, color=S.BLUE, ecolor="#b9d4e7", elinewidth=0.7,
                capsize=0, zorder=3, label="configurations")
    ax.errorbar(x[is_shuf], r.pr.values[is_shuf], yerr=r.pr_sd.values[is_shuf],
                fmt="o", ms=2.6, color=S.CONTROL, ecolor="#e3c3d4", elinewidth=0.7,
                capsize=0, zorder=4, label="shuffled controls")
    ax.set_xlabel("Configuration, ranked by validation PR-AUC")
    ax.set_ylabel("Validation PR-AUC")
    S.grid_y(ax, alpha=0.6)
    ax.set_xlim(-2, len(r) + 1)
    # Direct labels rather than colour alone
    k = list(r.index).index("dmpnn__x_maccs")
    ax.annotate("ARES (D-MPNN x MACCS)", xy=(k, r.pr.values[k]),
                xytext=(k + 13, r.pr.max() - 0.004), fontsize=6.3, color=S.INK,
                arrowprops=dict(arrowstyle="-", color=S.INK_MUTED, lw=0.6))
    ax.text(len(r) - 1, floor + DETECTABLE + 0.003,
            f"floor {floor:.3f} $\\pm$ {DETECTABLE} detectable", ha="right",
            fontsize=6.2, color=S.INK_MUTED)
    ax.text(0.985, 0.08, "shuffled controls", transform=ax.transAxes, ha="right",
            fontsize=6.3, color=S.CONTROL, fontweight="bold")
    S.panel_label(ax, "b", dx=-0.075)

    # ---------------------------------------------------------------- (c) singles vs floor
    ax = fig.add_subplot(gs[2, 0])
    fl = pv.loc["floor"]
    order = [r_ for r_ in REPS if r_ in pv.index]
    order.sort(key=lambda z: (pv.loc[z] - fl).mean())
    for i, rep in enumerate(order):
        d = (pv.loc[rep] - fl).values
        ax.plot(d, [i] * len(d), "o", color=S.REPLICATE, ms=3, zorder=2)
        ax.plot(d.mean(), i, "D", color=S.ACCENT, ms=4.5, zorder=3)
    ax.axvline(0, color=S.INK_MUTED, linewidth=0.8)
    ax.axvspan(-DETECTABLE, DETECTABLE, color=S.GRID, alpha=0.55, linewidth=0,
               zorder=0)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([NICE[r_] for r_ in order], fontsize=6.5)
    ax.set_xlabel("$\\Delta$ validation PR-AUC vs floor")
    S.grid_x(ax, alpha=0.6)
    ax.text(0.97, 0.06, "grey band = detectable\nat 5 seeds", transform=ax.transAxes,
            ha="right", fontsize=6, color=S.INK_MUTED)
    ax.text(0.97, 0.93, "$\\diamond$ mean   $\\circ$ seed", transform=ax.transAxes,
            ha="right", fontsize=6, color=S.INK_MUTED)
    S.panel_label(ax, "c", dx=-0.30)

    # ---------------------------------------------------------------- (d) shuffled controls
    ax = fig.add_subplot(gs[2, 1])
    rows = []
    for cell in m.index:
        if "__x_shuf_" in cell:
            primary, shuf = cell.split("__x_")
            real = shuf.replace("shuf_", "")
            counterpart = f"{primary}__x_{real}"
            if counterpart in m.index:
                rows.append((primary, real, m.loc[counterpart, "pr"],
                             m.loc[cell, "pr"]))
    rows.sort(key=lambda z: z[2])
    y = np.arange(len(rows))
    real_v = np.array([z[2] for z in rows])
    shuf_v = np.array([z[3] for z in rows])
    ax.hlines(y, shuf_v, real_v, color=S.GRID, linewidth=1.4, zorder=1)
    ax.plot(real_v, y, "o", color=S.ACCENT, ms=3.6, zorder=3)
    ax.plot(shuf_v, y, "o", color=S.CONTROL, ms=3.6, zorder=3)
    ax.axvline(floor, color=S.INK_MUTED, linewidth=0.8, linestyle="--")
    ax.set_yticks(y)
    ax.set_yticklabels([f"{NICE[a]} $\\times$ {NICE[b]}" for a, b, _, _ in rows],
                       fontsize=5.6)
    ax.set_xlabel("Validation PR-AUC")
    S.grid_x(ax, alpha=0.6)
    ax.text(0.03, 1.03, "real", transform=ax.transAxes, fontsize=6.5,
            color=S.ACCENT, fontweight="bold")
    ax.text(0.22, 1.03, "shuffled", transform=ax.transAxes, fontsize=6.5,
            color=S.CONTROL, fontweight="bold")
    ax.text(0.99, 1.03, "dashed = floor", transform=ax.transAxes, fontsize=6,
            color=S.INK_MUTED, ha="right")
    S.panel_label(ax, "d", dx=-0.42)

    return fig


if __name__ == "__main__":
    S.save(build(), "fig04_grid")
