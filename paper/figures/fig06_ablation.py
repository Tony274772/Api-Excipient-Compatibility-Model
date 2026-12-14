"""Figure 6 - Ablation of the final model: paired effects on validation PR-AUC.

Forest plot of delta validation PR-AUC with 95% confidence intervals for all 24
ablations, grouped by what each removes, with the +/-0.022 detectable band shaded.

NOTE ON THE SPEC: the draft caption asks for the parameter change "on a second
axis". A second y-scale on the same panel is the most misread construction in
charting, so the change is given as an annotated column instead - same
information, no implied correspondence between two scales.
"""

import matplotlib.pyplot as plt
import numpy as np

import common as C
import style as S

DETECTABLE = 0.022

GROUPS = [
    ("Head", ["no_w", "prior1", "prior1+no_w", "no_prior", "no_gate",
              "no_bilinear", "no_mech", "mech_v2"]),
    ("Tower features", ["no_salt", "no_flags", "no_flags_api", "no_flags_exc",
                        "no_flags_metal", "no_flags_metal+no_salt", "no_desc"]),
    ("Prior lookup", ["prior1+no_family"]),
    ("Structural description", ["no_secondary", "no_dmpnn", "no_cross_attn",
                                "pool_gated", "dmpnn_parent"]),
    ("Combined designs", ["design_a", "design_b"]),
    ("Control", ["shuf_maccs"]),
]
GROUP_COLOR = {"Head": S.BLUE, "Tower features": S.GREEN, "Prior lookup": S.ORANGE,
               "Structural description": S.VERMILION, "Combined designs": S.INK_MUTED,
               "Control": S.PURPLE}


def build():
    S.use_paper_style()
    d = C.ablation_summary().set_index("ablation")

    rows, ylabels, colors, boundaries = [], [], [], []
    y = 0
    for gname, members in GROUPS:
        members = [m for m in members if m in d.index]
        if not members:
            continue
        sub = d.loc[members].sort_values("delta_pr_auc")
        boundaries.append((y, y + len(sub) - 1, gname))
        for name, r in sub.iterrows():
            rows.append((y, name, r))
            lab = name.replace("_", " ")
            if r.reference not in ("full", "", None) and not \
                    (isinstance(r.reference, float) and np.isnan(r.reference)):
                lab += f"  (vs {r.reference})"
            ylabels.append(lab)
            colors.append(GROUP_COLOR[gname])
            y += 1
        y += 1.7   # gap between groups (room for the horizontal group label)

    fig = plt.figure(figsize=(S.COL2, 6.2))
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 0.30], wspace=0.04,
                          left=0.285, right=0.965, top=0.93, bottom=0.085)

    # ---------------------------------------------------------------- forest
    ax = fig.add_subplot(gs[0, 0])
    ax.axvspan(-DETECTABLE, DETECTABLE, color=S.GRID, alpha=0.55, linewidth=0,
               zorder=0)
    ax.axvline(0, color=S.INK_MUTED, linewidth=0.9, zorder=1)

    for (yy, name, r), col in zip(rows, colors):
        lo, hi = r.ci95_low, r.ci95_high
        if np.isfinite(lo) and np.isfinite(hi):
            ax.plot([lo, hi], [yy, yy], color=col, linewidth=1.1, alpha=0.85,
                    zorder=2, solid_capstyle="round")
        ax.plot(r.delta_pr_auc, yy, "o", color=col, ms=4.2, zorder=3,
                markeredgecolor=S.SURFACE, markeredgewidth=0.6)

    ax.set_yticks([r[0] for r in rows])
    ax.set_yticklabels(ylabels, fontsize=6.3)
    ax.invert_yaxis()
    ax.set_xlabel("$\\Delta$ validation PR-AUC vs the full model (paired, 5 seeds)")
    S.grid_x(ax, alpha=0.6)
    ax.set_ylim(max(r[0] for r in rows) + 1.2, -1.2)

    # group brackets
    xmin = ax.get_xlim()[0]
    for lo_y, hi_y, gname in boundaries:
        # Horizontal, at the top of each group: rotated margin labels collide
        # whenever a group has only one or two members.
        ax.text(-0.325, lo_y - 0.78, gname, transform=ax.get_yaxis_transform(),
                va="center", ha="left", fontsize=6.6,
                color=GROUP_COLOR[gname], fontweight="bold")
        ax.plot([-0.335, -0.335], [lo_y - 0.35, hi_y + 0.35],
                transform=ax.get_yaxis_transform(), clip_on=False,
                color=GROUP_COLOR[gname], linewidth=1.4)

    ax.text(0.5, 1.025, "grey band = the 0.022 difference detectable with five seeds; "
                        "nothing is significant after Benjamini-Hochberg",
            transform=ax.transAxes, ha="center", fontsize=6.4, color=S.INK_MUTED)

    # ---------------------------------------------------------------- param column
    axp = fig.add_subplot(gs[0, 1], sharey=ax)
    axp.axis("off")
    axp.text(0.08, -1.0, "$\\Delta$ params", fontsize=6.6, fontweight="bold",
             color=S.INK, va="center")
    axp.text(0.80, -1.0, "$p_{BH}$", fontsize=6.6, fontweight="bold",
             color=S.INK, va="center")
    for yy, name, r in rows:
        dp = r.delta_params
        txt = "0" if dp == 0 else (f"{dp/1000:+.1f}k" if abs(dp) < 1e6
                                   else f"{dp/1e6:+.2f}M")
        axp.text(0.08, yy, txt, fontsize=6.1, va="center",
                 color=S.INK if dp <= 0 else S.INK_MUTED)
        pbh = r.p_bh
        axp.text(0.80, yy, "-" if not np.isfinite(pbh) else f"{pbh:.2f}",
                 fontsize=6.1, va="center", color=S.INK_MUTED)
    axp.set_xlim(0, 1)

    return fig


if __name__ == "__main__":
    S.save(build(), "fig06_ablation")
