"""Figure S1 - Per-seed training curves for the final model."""

import matplotlib.pyplot as plt
import numpy as np

import common as C
import style as S


def build():
    S.use_paper_style()
    hist = C.training_history("full")
    seeds = sorted(hist)

    fig, axes = plt.subplots(1, 2, figsize=(S.COL15, 2.2))
    fig.subplots_adjust(wspace=0.32, left=0.095, right=0.98, top=0.88, bottom=0.19)

    ax = axes[0]
    for s in seeds:
        ax.plot(np.arange(1, len(hist[s]["train_loss"]) + 1),
                hist[s]["train_loss"], color=S.REPLICATE, linewidth=0.9)
    L = min(len(hist[s]["train_loss"]) for s in seeds)
    mean = np.mean([hist[s]["train_loss"][:L] for s in seeds], axis=0)
    ax.plot(np.arange(1, L + 1), mean, color=S.ACCENT, linewidth=1.7)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Training loss")
    S.grid_y(ax, alpha=0.6)
    ax.text(0.97, 0.9, "grey = seeds 42-46\nblue = mean", transform=ax.transAxes,
            ha="right", va="top", fontsize=6.2, color=S.INK_MUTED)
    S.panel_label(ax, "a", dx=-0.17)

    ax = axes[1]
    for s in seeds:
        v = hist[s]["val_pr_auc"]
        ax.plot(np.arange(1, len(v) + 1), v, color=S.REPLICATE, linewidth=0.9)
        ax.plot(int(np.argmax(v)) + 1, max(v), "o", color=S.VERMILION, ms=3.5,
                zorder=4)
    L = min(len(hist[s]["val_pr_auc"]) for s in seeds)
    mean = np.mean([hist[s]["val_pr_auc"][:L] for s in seeds], axis=0)
    ax.plot(np.arange(1, L + 1), mean, color=S.ACCENT, linewidth=1.7, zorder=3)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation PR-AUC")
    S.grid_y(ax, alpha=0.6)
    ax.text(0.97, 0.12, "red = best epoch restored", transform=ax.transAxes,
            ha="right", fontsize=6.2, color=S.VERMILION)
    S.panel_label(ax, "b", dx=-0.17)

    return fig


if __name__ == "__main__":
    S.save(build(), "figS1_training")
