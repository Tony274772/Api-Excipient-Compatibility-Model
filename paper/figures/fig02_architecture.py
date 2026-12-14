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
        lw=0.8, bold=False, fs_sub=5.3):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.006,rounding_size=0.012",
                                facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3))
    ax.text(x + w / 2, y + h / 2 + (0.012 if sub else 0), label, ha="center",
            va="center", fontsize=fs, color=S.INK, zorder=4,
            fontweight="bold" if bold else "normal")
    if sub:
        ax.text(x + w / 2, y + h / 2 - 0.026, sub, ha="center", va="center",
                fontsize=fs_sub, color=S.INK_MUTED, zorder=4)


def arrow(ax, p, q, color=S.INK_MUTED, lw=0.9, style="-|>", rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, color=color,
                                 linewidth=lw, mutation_scale=7, zorder=2,
                                 connectionstyle=f"arc3,rad={rad}",
                                 shrinkA=1.5, shrinkB=1.5))


def build():
    S.use_paper_style()
    total, graph, attn, maccs = _params()

    fig, ax = plt.subplots(figsize=(S.COL2, 3.95))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # ---------------------------------------------------------------- columns
    for x, t in ((0.130, "Description blocks"),
                 (0.455, "Towers and cross-attention"),
                 (0.832, "Prior-gated bilinear head")):
        ax.text(x, 0.962, t, ha="center", fontsize=7.2, fontweight="bold",
                color=S.INK)
    for xd in (0.300, 0.655):
        ax.plot([xd, xd], [0.055, 0.935], color=S.GRID, linewidth=0.7,
                linestyle=(0, (3, 3)), zorder=0)

    # ---------------------------------------------------------- left: blocks
    blocks = [
        ("D-MPNN graph embedding", "CheMeleon, frozen \u00b7 2048-d", S.BLUE),
        ("MACCS keys", "167 bits", S.GREEN),
        ("RDKit descriptors", "12 values, z-scored", S.ORANGE),
        ("Chemistry flags", "18 binary", S.ORANGE),
        ("Salt context", "8 values", S.ORANGE),
    ]
    bx, bw, bh, step, y0 = 0.012, 0.205, 0.082, 0.112, 0.800
    rail = 0.256
    cys = []
    for i, (name, sub, col) in enumerate(blocks):
        y = y0 - i * step
        cy = y + bh / 2
        cys.append(cy)
        box(ax, bx, y, bw, bh, name, sub, fc=col + "20", ec=col)
        # feeder into the shared rail: a plain line, no arrowhead into space
        ax.plot([bx + bw, rail], [cy, cy], color=col, linewidth=0.8, zorder=2)
        ax.plot([rail], [cy], marker="o", ms=2.1, color=col, zorder=4)
    ax.plot([rail, rail], [min(cys), max(cys)], color=S.INK_MUTED,
            linewidth=1.1, zorder=2)
    ax.text(bx + bw / 2, y0 + bh + 0.030, "computed for each molecule",
            ha="center", fontsize=5.9, color=S.INK_MUTED, style="italic")

    # ------------------------------------------------- middle: towers + attn
    tx, tw, th = 0.330, 0.185, 0.118
    api_y, exc_y = 0.700, 0.300
    tcx = tx + tw / 2
    box(ax, tx, api_y, tw, th, "API tower", "concat \u2192 MLP \u2192 64-d",
        fc="#eef5fa", ec=S.BLUE, bold=True)
    box(ax, tx, exc_y, tw, th, "Excipient tower", "same design, own weights",
        fc="#eef5fa", ec=S.BLUE, bold=True)

    # the rail feeds BOTH towers - this is what the five arrows used to miss
    mid = (min(cys) + max(cys)) / 2
    arrow(ax, (rail, mid), (tx, api_y + th / 2), color=S.INK_MUTED, lw=0.9,
          rad=-0.28)
    arrow(ax, (rail, mid), (tx, exc_y + th / 2), color=S.INK_MUTED, lw=0.9,
          rad=0.28)

    ax_y, ax_h = 0.478, 0.132
    box(ax, tx + 0.022, ax_y, tw - 0.044, ax_h,
        "Bidirectional\ncross-attention",
        ("%s params" % format(attn, ",")) if attn else None,
        fc="#fdf1e6", ec=S.VERMILION, bold=True)
    # genuinely two-headed: the towers exchange, neither feeds the other
    arrow(ax, (tcx, ax_y + ax_h), (tcx, api_y), color=S.VERMILION, lw=1.1,
          style="<|-|>")
    arrow(ax, (tcx, ax_y), (tcx, exc_y + th), color=S.VERMILION, lw=1.1,
          style="<|-|>")
    ax.text(tx + tw - 0.014, ax_y + ax_h / 2, "CLS\npooling",
            fontsize=5.6, color=S.VERMILION, va="center", ha="left")

    # ------------------------------------------------- merge into the head
    jx, jy = 0.600, 0.545
    for sy, r in ((api_y + th / 2, 0.22), (exc_y + th / 2, -0.22)):
        ax.add_patch(FancyArrowPatch((tx + tw, sy), (jx, jy), arrowstyle="-",
                                     color=S.BLUE, linewidth=1.0, zorder=2,
                                     connectionstyle="arc3,rad=%s" % r,
                                     shrinkA=1.5, shrinkB=0))
    ax.plot([jx], [jy], marker="o", ms=3.0, color=S.BLUE, zorder=4)
    ax.text(jx - 0.004, jy + 0.030, "$u,\\;v$", fontsize=6.6, color=S.BLUE,
            ha="right", va="bottom")

    # ---------------------------------------------------------- right: head
    hx, hw = 0.672, 0.316
    hcx = hx + hw / 2
    bil_y, bil_h = 0.762, 0.095
    gate_y, gate_h = 0.618, 0.090
    mlp_y, mlp_h = 0.452, 0.108
    pri_y, pri_h = 0.252, 0.108
    z_y, z_h = 0.082, 0.096

    box(ax, hx, bil_y, hw, bil_h, "Rank-16 bilinear term",
        "$U,V$ over the two tower embeddings", fc="#eff7f4", ec=S.GREEN)
    box(ax, hx, gate_y, hw, gate_h, "Per-pair gate", "46 inputs, scales the "
        "bilinear term", fc="#eff7f4", ec=S.GREEN)
    box(ax, hx, mlp_y, hw, mlp_h, "MLP \u2192 pair term $r$",
        "$u,v,u\\odot v,|u-v|$, gated bilinear,\nprior, 5 mechanism flags",
        fc="#eff7f4", ec=S.GREEN, fs_sub=5.0)
    box(ax, hx, pri_y, 0.150, pri_h, "Excipient prior $p$", "5 values",
        fc="#fdf5e7", ec=S.ORANGE, bold=True)
    box(ax, hx, z_y, hw, z_h,
        "$z = r + b + w\\cdot\\mathrm{logit}(p)$", "incompatibility logit",
        fc="#ffffff", ec=S.INK, lw=1.4, bold=True)

    arrow(ax, (jx, jy), (hx, bil_y + bil_h / 2), color=S.BLUE, lw=1.0,
          rad=-0.25)
    arrow(ax, (jx, jy), (hx, mlp_y + mlp_h / 2), color=S.BLUE, lw=1.0,
          rad=0.18)
    arrow(ax, (hcx, bil_y), (hcx, gate_y + gate_h), color=S.GREEN, lw=1.0)
    arrow(ax, (hcx, gate_y), (hcx, mlp_y + mlp_h), color=S.GREEN, lw=1.0)

    # r: down the right-hand side, clear of the prior box
    rx = hx + hw - 0.030
    arrow(ax, (rx, mlp_y), (rx, z_y + z_h), color=S.GREEN, lw=1.3)
    ax.text(rx - 0.010, mlp_y - 0.030, "$r$", fontsize=7,
            color=S.GREEN, va="top", ha="right")

    # the prior goes BOTH into the MLP and straight into the logit
    px = hx + 0.075
    arrow(ax, (px - 0.030, pri_y + pri_h), (px - 0.030, mlp_y), color=S.ORANGE,
          lw=0.8)
    arrow(ax, (px + 0.030, pri_y), (px + 0.030, z_y + z_h), color=S.ORANGE,
          lw=1.5)
    ax.text(px + 0.044, (pri_y + z_y + z_h) / 2,
            "$w\\cdot\\mathrm{logit}(p)$", fontsize=6.2, color=S.ORANGE,
            va="center")
    ax.text(hx + 0.160, pri_y + pri_h / 2,
            "the prior also\nfeeds the MLP;\n$w$ is learned",
            fontsize=5.5, color=S.ORANGE, ha="left", va="center",
            style="italic")

    # ---------------------------------------------------------------- footer
    ax.text(0.5, 0.022,
            "%s trainable parameters   |   graph branch and cross-attention "
            "%s   |   MACCS branch %s   |   frozen CheMeleon backbone adds "
            "8.7 M non-trainable"
            % (format(total, ","), format(graph, ","), format(maccs, ",")),
            ha="center", fontsize=6.0, color=S.INK_MUTED)

    return fig


if __name__ == "__main__":
    S.save(build(), "fig02_architecture")
