"""Figure 5 - ARES on the validation split.

(a) precision-recall, five seeds with the ensemble overlaid
(b) ROC with the drug-identity baseline for reference
(c) reliability diagram

PANEL (d) OF THE DRAFT CAPTION IS NOT DRAWN. It asks for the learned prior trust
weight w and the distribution of the prior term's contribution to the logit. Both
are read off the trained weights, and checkpoints/ablations_dmpnn_maccs/ holds no
best_model.pt locally - only the 1-epoch smoke run, which is meaningless. Pull the
real checkpoints from the DGX and this panel can be added; it is left out rather
than approximated.
"""

import matplotlib.pyplot as plt
import numpy as np

import common as C
import style as S


def build():
    S.use_paper_style()
    preds = C.ablation_val_preds("full")
    if not preds:
        raise SystemExit("no validation predictions found")
    seeds = sorted(preds)
    y = preds[seeds[0]].label.values
    P = np.vstack([preds[s].probability.values for s in seeds])
    ens = P.mean(axis=0)

    fig = plt.figure(figsize=(S.COL2, 2.5))
    gs = fig.add_gridspec(1, 3, wspace=0.34, left=0.07, right=0.985,
                          top=0.86, bottom=0.17)

    # ---------------------------------------------------------------- (a) PR
    ax = fig.add_subplot(gs[0, 0])
    for i, s in enumerate(seeds):
        rec, pre, ap = C.pr_curve(y, P[i])
        ax.plot(rec, pre, color=S.REPLICATE, linewidth=0.9, zorder=2,
                label="individual seeds" if i == 0 else None)
    rec, pre, ap_e = C.pr_curve(y, ens)
    ax.plot(rec, pre, color=S.ACCENT, linewidth=1.8, zorder=4,
            label=f"5-seed ensemble ({ap_e:.3f})")
    ax.axhline(y.mean(), color=S.INK_MUTED, linewidth=0.8, linestyle="--",
               zorder=1)
    ax.text(0.98, y.mean() + 0.02, f"prevalence {y.mean():.3f}", ha="right",
            fontsize=6, color=S.INK_MUTED)
    aps = [C.pr_curve(y, P[i])[2] for i in range(len(seeds))]
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_ylim(0, 1.02)
    S.grid_y(ax, alpha=0.6)
    ax.legend(loc="lower left", fontsize=6, handlelength=1.2, borderpad=0.2,
              bbox_to_anchor=(-0.02, 0.10))
    ax.text(0.97, 0.97, f"seeds {min(aps):.3f}-{max(aps):.3f}",
            transform=ax.transAxes, fontsize=6, color=S.INK_MUTED,
            ha="right", va="top")
    S.panel_label(ax, "a", dx=-0.21)

    # ---------------------------------------------------------------- (b) ROC
    ax = fig.add_subplot(gs[0, 1])
    for i, s in enumerate(seeds):
        fpr, tpr, _ = C.roc_curve_(y, P[i])
        ax.plot(fpr, tpr, color=S.REPLICATE, linewidth=0.9, zorder=2)
    fpr, tpr, auc_e = C.roc_curve_(y, ens)
    ax.plot(fpr, tpr, color=S.ACCENT, linewidth=1.8, zorder=4,
            label=f"ARES ensemble ({auc_e:.3f})")
    bl = C.structure_free_baselines("val")["Drug identity (LOO rate)"]
    fb, tb, ab = C.roc_curve_(*bl)
    ax.plot(fb, tb, color=S.VERMILION, linewidth=1.3, linestyle="-", zorder=3,
            label=f"drug identity only ({ab:.3f})")
    ax.plot([0, 1], [0, 1], color=S.GRID, linewidth=0.8, linestyle="--", zorder=0)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_aspect("equal")
    S.grid_y(ax, alpha=0.6)
    ax.legend(loc="lower right", fontsize=6, handlelength=1.2, borderpad=0.2)
    S.panel_label(ax, "b", dx=-0.21)

    # ---------------------------------------------------------------- (c) reliability
    ax = fig.add_subplot(gs[0, 2])
    edges = np.linspace(0, 1, 11)
    idx = np.digitize(ens, edges) - 1
    idx = np.clip(idx, 0, 9)
    xs, ys, ns = [], [], []
    for b in range(10):
        m = idx == b
        if m.sum() >= 5:
            xs.append(ens[m].mean())
            ys.append(y[m].mean())
            ns.append(int(m.sum()))
    ax.plot([0, 1], [0, 1], color=S.GRID, linewidth=0.8, linestyle="--", zorder=0)
    ax.plot(xs, ys, "-o", color=S.ACCENT, linewidth=1.3, ms=4, zorder=3)
    for j, (xi, yi, ni) in enumerate(zip(xs, ys, ns)):
        ax.annotate(f"{ni}", (xi, yi), textcoords="offset points",
                    xytext=(4, -8) if j % 2 == 0 else (-4, 6),
                    ha="left" if j % 2 == 0 else "right",
                    fontsize=5.4, color=S.INK_MUTED)
    ax.set_xlabel("Predicted probability")
    ax.set_ylabel("Observed frequency")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_aspect("equal")
    S.grid_y(ax, alpha=0.6)
    ax.text(0.03, 0.92, "bins with $\\geq$5 pairs;\nlabel = pairs in bin",
            transform=ax.transAxes, fontsize=5.8, color=S.INK_MUTED, va="top")
    S.panel_label(ax, "c", dx=-0.21)

    return fig


if __name__ == "__main__":
    print("  NOTE: panel (d) needs checkpoints/ablations_dmpnn_maccs/*/best_model.pt "
          "(not present locally) - omitted, not approximated.")
    S.save(build(), "fig05_final_model")
