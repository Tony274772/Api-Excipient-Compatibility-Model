"""Figure 2 - The ARES architecture.

A schematic, not a data plot: the only numbers are the parameter counts, which are
read from the ablation study's own run_info.json rather than typed in.

    left    the five description blocks per molecule
    middle  the two towers and the bidirectional cross-attention
    right   the prior-gated bilinear head, prior entering as an additive term
"""

import json
import os

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

import common as C
import style as S


def _params():
    """Trainable totals straight from the run and the ablation table, so the
    annotations cannot drift away from the model that was actually trained."""
    info = os.path.join(C.ABL_RUNS, "full_seed42", "run_info.json")
    total = None
    if os.path.exists(info):
        with open(info) as f:
            d = json.load(f)
        for k in ("trainable_params", "params_trainable", "n_trainable", "params"):
            if k in d:
                total = int(d[k])
                break
    s = C.ablation_summary().set_index("ablation")
    if total is None:
        total = int(s.loc["full", "trainable_params"])
    # the graph branch = what no_dmpnn removes
    graph = int(abs(s.loc["no_dmpnn", "delta_params"])) if "no_dmpnn" in s.index else None
    attn = int(abs(s.loc["no_cross_attn", "delta_params"])) if "no_cross_attn" in s.index else None
    maccs = int(abs(s.loc["no_secondary", "delta_params"])) if "no_secondary" in s.index else None
    return total, graph, attn, maccs


def box(ax, x, y, w, h, label, sub=None, fc="#ffffff", ec=S.INK_MUTED, fs=6.4,
        lw=0.8, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.006,rounding_size=0.012",
                                facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3))
    ax.text(x + w / 2, y + h / 2 + (0.012 if sub else 0), label, ha="center",
            va="center", fontsize=fs, color=S.INK, zorder=4,
            fontweight="bold" if bold else "normal")
    if sub:
        ax.text(x + w / 2, y + h / 2 - 0.026, sub, ha="center", va="center",
                fontsize=5.3, color=S.INK_MUTED, zorder=4)


def arrow(ax, p, q, color=S.INK_MUTED, lw=0.9, style="-|>", rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, color=color,
                                 linewidth=lw, mutation_scale=7, zorder=2,
                                 connectionstyle=f"arc3,rad={rad}",
                                 shrinkA=1.5, shrinkB=1.5))


def build():
    S.use_paper_style()
    total, graph, attn, maccs = _params()

    fig, ax = plt.subplots(figsize=(S.COL2, 3.5))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # ---------------------------------------------------------------- columns
    ax.text(0.105, 0.975, "Description blocks", ha="center", fontsize=7.2,
            fontweight="bold", color=S.INK)
    ax.text(0.455, 0.975, "Towers and cross-attention", ha="center", fontsize=7.2,
            fontweight="bold", color=S.INK)
    ax.text(0.845, 0.975, "Prior-gated bilinear head", ha="center", fontsize=7.2,
            fontweight="bold", color=S.INK)
    for xd in (0.235, 0.665):
        ax.plot([xd, xd], [0.045, 0.945], color=S.GRID, linewidth=0.7,
                linestyle=(0, (3, 3)), zorder=0)

    # ---------------------------------------------------------------- left: blocks
    blocks = [
        ("D-MPNN graph embedding", "CheMeleon, frozen - 2048-d", S.BLUE),
        ("MACCS keys", "167 bits", S.GREEN),
        ("RDKit descriptors", "12 values, z-scored", S.ORANGE),
        ("Chemistry flags", "18 binary", S.ORANGE),
        ("Salt context", "8 values", S.ORANGE),
    ]
    y0, bh, gap = 0.80, 0.088, 0.038
    for i, (name, sub, col) in enumerate(blocks):
        y = y0 - i * (bh + gap)
        box(ax, 0.012, y, 0.205, bh, name, sub, fc=col + "20", ec=col)
        arrow(ax, (0.217, y + bh / 2), (0.272, 0.50), color=col, lw=0.7, rad=-0.12)
    ax.text(0.105, y0 + bh + 0.028, "per molecule (API and excipient)",
            ha="center", fontsize=5.8, color=S.INK_MUTED, style="italic")

    # ---------------------------------------------------------------- middle: towers
    box(ax, 0.272, 0.615, 0.155, 0.12, "API tower", "concat -> MLP -> 64-d",
        fc="#f4f8fb", ec=S.BLUE, bold=True)
    box(ax, 0.272, 0.265, 0.155, 0.12, "Excipient tower", "shared design, own weights",
        fc="#f4f8fb", ec=S.BLUE, bold=True)

    box(ax, 0.470, 0.430, 0.170, 0.145,
        "Bidirectional\ncross-attention",
        f"{attn:,} params" if attn else None, fc="#fdf4ea", ec=S.VERMILION,
        bold=True)
    arrow(ax, (0.427, 0.675), (0.470, 0.545), color=S.VERMILION, rad=-0.18)
    arrow(ax, (0.427, 0.325), (0.470, 0.455), color=S.VERMILION, rad=0.18)
    arrow(ax, (0.555, 0.575), (0.555, 0.735), color=S.VERMILION, rad=0.0)
    ax.text(0.566, 0.660, "CLS pooling\n-> 128-d struct", fontsize=5.6,
            color=S.INK_MUTED, va="center")
    ax.text(0.470, 0.395, f"graph branch + attention\n{graph:,} params"
            if graph else "", ha="left", va="top", fontsize=5.8,
            color=S.VERMILION)

    # ---------------------------------------------------------------- right: head
    box(ax, 0.690, 0.700, 0.290, 0.095, "Gate", "on the bilinear term",
        fc="#f3f8f6", ec=S.GREEN)
    box(ax, 0.690, 0.545, 0.290, 0.105, "Rank-16 bilinear term", "U, V over the two towers",
        fc="#f3f8f6", ec=S.GREEN)
    box(ax, 0.690, 0.390, 0.290, 0.105, "MLP", "4x64 tower + gated + prior + mech",
        fc="#f3f8f6", ec=S.GREEN)
    # The prior is NOT in series after the MLP: it is added straight into the
    # logit, so it sits beside the chain and arrows into z on its own.
    box(ax, 0.690, 0.205, 0.150, 0.115,
        "Excipient prior $p$", "5 values", fc="#fdf6e8", ec=S.ORANGE, bold=True)
    box(ax, 0.690, 0.058, 0.290, 0.090,
        "$z = r + b + w\\cdot\\mathrm{logit}(p)$", "incompatibility logit",
        fc="#ffffff", ec=S.INK, lw=1.3, bold=True)

    arrow(ax, (0.640, 0.520), (0.690, 0.598))   # towers -> bilinear
    arrow(ax, (0.835, 0.700), (0.835, 0.655), style="-|>")
    arrow(ax, (0.835, 0.545), (0.835, 0.500), style="-|>")
    # MLP -> z, down the right-hand side, skipping the prior entirely
    arrow(ax, (0.930, 0.390), (0.930, 0.152), style="-|>", color=S.GREEN, lw=1.1)
    ax.text(0.940, 0.270, "$r$", fontsize=6.4, color=S.GREEN, va="center")
    arrow(ax, (0.765, 0.205), (0.765, 0.152), style="-|>", color=S.ORANGE, lw=1.3)
    ax.text(0.776, 0.178, "$w\\cdot\\mathrm{logit}(p)$", fontsize=5.8,
            color=S.ORANGE, va="center")
    ax.text(0.855, 0.262, "the prior bypasses\nthe MLP entirely", fontsize=5.6,
            color=S.ORANGE, ha="left", va="center", style="italic")

    # ---------------------------------------------------------------- footer
    ax.text(0.5, 0.012,
            f"{total:,} trainable parameters   |   "
            f"graph branch and cross-attention {graph:,}   |   "
            f"MACCS branch {maccs:,}   |   frozen CheMeleon backbone adds "
            f"8.7 M non-trainable",
            ha="center", fontsize=6.0, color=S.INK_MUTED)

    return fig


if __name__ == "__main__":
    S.save(build(), "fig02_architecture")
