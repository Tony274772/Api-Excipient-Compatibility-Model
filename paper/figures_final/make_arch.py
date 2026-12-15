"""ARES architecture diagram, drawn in the reference pipeline-figure style.

Every dimension is taken from the implementation:
  tower  : 128 (cross-attended D-MPNN CLS) + 32 (MACCS) + 24 (desc) + 16 (flags) + 8 (salt) = 208 -> 96
  head   : 96+96+96+96 + 16 (gated bilinear) + 5 (prior) + 5 (mechanism) = 410 -> 128 -> 48 -> 1
  gate   : 5 + 18 + 18 + 5 = 46 -> 32 -> 16
  trust  : 5 -> 8 -> 1
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Circle
import numpy as np

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figs", "fig02_architecture.png")

# ---- palette (ARES validated hues + pastel tints) -------------------------
NAVY   = "#1F3354"
INK    = "#1F2933"
MUTED  = "#5A6472"
GREY   = "#8A93A3"

BLUE,   BLUE_T   = "#2F6FA8", "#E8F0F8"
CORAL,  CORAL_T  = "#E2644A", "#FDEDE9"
TEAL,   TEAL_T   = "#2A9D8F", "#E6F5F2"
AMBER,  AMBER_T  = "#E8A33D", "#FDF3E4"
PURPLE, PURPLE_T = "#7E6BB0", "#EFEBF7"
SLATE_T = "#F1F4F8"

W, H = 1500.0, 980.0
fig = plt.figure(figsize=(12.4, 8.10))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.set_axis_off()
fig.patch.set_facecolor("white")

FONT = {"family": "sans-serif"}
plt.rcParams["font.sans-serif"] = ["Arial", "Helvetica", "DejaVu Sans"]


# ---- helpers --------------------------------------------------------------
def rbox(x, y, w, h, fc="white", ec=GREY, lw=1.0, r=8, z=2, ls="solid", alpha=1.0):
    p = FancyBboxPatch((x + r, y + r), w - 2 * r, h - 2 * r,
                       boxstyle=f"round,pad={r},rounding_size={r}",
                       linewidth=lw, edgecolor=ec, facecolor=fc, zorder=z,
                       linestyle=ls, alpha=alpha, mutation_aspect=1)
    ax.add_patch(p); return p


def txt(x, y, s, size=9, color=INK, weight="normal", ha="left", va="center",
        style="normal", z=5, family="sans-serif"):
    return ax.text(x, y, s, fontsize=size, color=color, fontweight=weight, ha=ha, va=va,
                   style=style, zorder=z, family=family)


def container(x, y, w, h, title, tcolor=NAVY):
    rbox(x, y, w, h, fc="white", ec="#C3CBD6", lw=1.1, r=14, z=1, ls=(0, (5, 4)))
    txt(x + w / 2, y + h - 20, title, size=10.5, color=tcolor, weight="bold",
        ha="center", style="italic", z=6)


def header(x, y, w, h, letter, title):
    rbox(x, y, w, h, fc=NAVY, ec=NAVY, lw=0, r=9, z=4)
    cy = y + h / 2
    ax.add_patch(Circle((x + 20, cy), 10.5, facecolor="white", edgecolor="none", zorder=6))
    txt(x + 20, cy, letter, size=10, color=NAVY, weight="bold", ha="center", z=7)
    txt(x + 40, cy, title, size=11, color="white", weight="bold", z=7)


def squares(x, y, n, s=9, gap=2.5, color=BLUE, ec=None, z=6):
    for i in range(n):
        ax.add_patch(Rectangle((x + i * (s + gap), y), s, s, facecolor=color,
                               edgecolor=ec or color, linewidth=0.5, zorder=z))
    return x + n * (s + gap) - gap


def arrow(x1, y1, x2, y2, color=MUTED, lw=1.2, z=3, style="-|>", rad=0.0, ls="solid"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style,
                                 mutation_scale=11, linewidth=lw, color=color,
                                 zorder=z, linestyle=ls,
                                 connectionstyle=f"arc3,rad={rad}",
                                 shrinkA=0, shrinkB=0))


def pill(x, y, w, h, s, fc, ec, size=9.5, weight="bold"):
    rbox(x, y, w, h, fc=fc, ec=ec, lw=1.2, r=h / 2, z=4)
    txt(x + w / 2, y + h / 2, s, size=size, color=INK, weight=weight, ha="center", z=6)


# ===========================================================================
# A. Data and model input
# ===========================================================================
AX, AW = 20, 300
container(AX, 55, AW, 890, "Data and model input")
header(AX + 12, 872, AW - 24, 40, "A", "Input")

# dataset card
rbox(AX + 14, 762, AW - 28, 108, fc=BLUE_T, ec=BLUE, lw=1.1, r=9, z=3)
txt(AX + 28, 848, "Dataset", size=10, weight="bold", color=NAVY)
txt(AX + 28, 824, "3,544", size=17, weight="bold", color=NAVY)
txt(AX + 122, 820, "API–excipient pairs", size=8.5, color=MUTED)
bx, bw = AX + 28, AW - 56
ax.add_patch(Rectangle((bx, 796), bw * 0.903, 9, facecolor=TEAL, edgecolor="none", zorder=5))
ax.add_patch(Rectangle((bx + bw * 0.903, 796), bw * 0.097, 9, facecolor=CORAL,
                       edgecolor="none", zorder=5))
ax.add_patch(Rectangle((bx, 775), 8, 8, facecolor=TEAL, edgecolor="none", zorder=5))
txt(bx + 13, 779, "3,200 compatible", size=7.8, color=MUTED)
ax.add_patch(Rectangle((bx + 124, 775), 8, 8, facecolor=CORAL, edgecolor="none", zorder=5))
txt(bx + 137, 779, "344 incompatible", size=7.8, color=MUTED)

# split card
rbox(AX + 14, 646, AW - 28, 100, fc=SLATE_T, ec="#B9C2CE", lw=1.0, r=9, z=3)
txt(AX + 28, 724, "API-cluster split", size=10, weight="bold", color=NAVY)
txt(AX + 28, 702, "Butina on Morgan r=2, distance 0.15", size=7.6, color=MUTED)
txt(AX + 28, 681, "Train", size=8.6, color=INK)
txt(AX + 108, 681, "2,770", size=8.6, weight="bold", color=NAVY)
ax.add_patch(Rectangle((AX + 152, 677), 102, 8, facecolor=NAVY, edgecolor="none", zorder=5))
txt(AX + 28, 661, "Validation", size=8.6, color=INK)
txt(AX + 108, 661, "774", size=8.6, weight="bold", color=NAVY)
ax.add_patch(Rectangle((AX + 152, 657), 28, 8, facecolor="#9FB0C6", edgecolor="none", zorder=5))

# external card
rbox(AX + 14, 556, AW - 28, 76, fc=AMBER_T, ec=AMBER, lw=1.1, r=9, z=3)
txt(AX + 28, 612, "External test set", size=10, weight="bold", color=NAVY)
txt(AX + 28, 590, "22 pairs", size=12, weight="bold", color=NAVY)
txt(AX + 28, 571, "no role in training, early stopping\nor threshold selection",
    size=7.4, color=MUTED, style="italic", va="center")

# inputs
pill(AX + 20, 494, 70, 26, "API", CORAL_T, CORAL, size=9)
txt(AX + 100, 507, "Primaquine", size=10, weight="bold", color=INK)
rbox(AX + 20, 456, AW - 40, 32, fc="white", ec="#CFD6E0", lw=0.9, r=6, z=3)
txt(AX + 30, 472, "CC(CCCO)NC1=C2C(=CC(=C1)OC)C=CC=N2", size=7.2, color=MUTED,
    family="monospace")

ax.add_patch(Circle((AX + AW / 2, 436), 11, facecolor="white", edgecolor=GREY,
                    linewidth=1.1, zorder=5))
txt(AX + AW / 2, 436, "+", size=12, color=MUTED, ha="center", z=6)

pill(AX + 20, 390, 92, 26, "Excipient", TEAL_T, TEAL, size=9)
txt(AX + 122, 403, "Lactose", size=10, weight="bold", color=INK)
rbox(AX + 20, 340, AW - 40, 44, fc="white", ec="#CFD6E0", lw=0.9, r=6, z=3)
txt(AX + 30, 362, "C(C1C(C(C(C(O1)OC2C(OC(C(C2O)O)O)\nCO)O)O)O)O", size=7.2, color=MUTED,
    family="monospace", va="center")
txt(AX + 20, 320, "Model input: API SMILES + excipient SMILES", size=7.6, color=MUTED,
    style="italic")

# legend
txt(AX + 20, 292, "Feature blocks", size=9.5, weight="bold", color=NAVY)
LEG = [("D-MPNN graph embedding (128)", PURPLE),
       ("MACCS keys, 167 → 32", BLUE),
       ("RDKit descriptors, 12 → 24", CORAL),
       ("Chemistry flags, 18 → 16", TEAL),
       ("Salt context (8)", GREY),
       ("Excipient prior (5)", AMBER),
       ("Mechanism flags (5)", "#C77D3A")]
for i, (lab, c) in enumerate(LEG):
    yy = 268 - i * 21
    ax.add_patch(Rectangle((AX + 22, yy - 4.5), 11, 9, facecolor=c, edgecolor="none", zorder=5))
    txt(AX + 40, yy, lab, size=8.2, color=INK)

# ===========================================================================
# B. Molecular feature encoding
# ===========================================================================
BX, BW = 334, 456
container(BX, 55, BW, 890, "Molecular feature encoding")
header(BX + 12, 872, BW - 24, 40, "B", "Two towers, separate weights")

ROWS = [("D-MPNN graph embedding", "frozen CheMeleon → 128", PURPLE, PURPLE_T, "128"),
        ("MACCS keys", "167 structural keys", BLUE, BLUE_T, "32"),
        ("RDKit descriptors", "12 physicochemical", CORAL, CORAL_T, "24"),
        ("Chemistry flags", "18 binary SMARTS", TEAL, TEAL_T, "16"),
        ("Salt context", "8 counts and charges", GREY, SLATE_T, "8")]


def tower(x, y, w, label, lab_fc, lab_ec):
    """Five feature rows + mixer; returns the y centre of the 96-D output bar."""
    rh, gap = 44, 7
    th = len(ROWS) * rh + (len(ROWS) - 1) * gap + 46
    rbox(x, y, w, th, fc="#FBFCFD", ec="#CFD6E0", lw=1.0, r=10, z=2)
    pill(x + 12, y + th - 34, 104, 24, label, lab_fc, lab_ec, size=8.8)
    top = y + th - 46
    for i, (name, sub, c, ct, dim) in enumerate(ROWS):
        ry = top - (i + 1) * rh - i * gap
        rbox(x + 12, ry, w - 96, rh, fc=ct, ec=c, lw=1.0, r=7, z=3)
        squares(x + 22, ry + rh / 2 - 4.5, 3, s=9, gap=2.5, color=c)
        txt(x + 62, ry + rh / 2 + 7, name, size=8.6, weight="bold", color=INK)
        txt(x + 62, ry + rh / 2 - 7, sub, size=7.3, color=MUTED)
        rbox(x + w - 80, ry + rh / 2 - 11, 30, 22, fc="white", ec=c, lw=1.0, r=5, z=4)
        txt(x + w - 65, ry + rh / 2, dim, size=8.2, weight="bold", color=c, ha="center")
        arrow(x + w - 50, ry + rh / 2, x + w - 30, ry + rh / 2, color="#AEB7C4", lw=0.9)
    # concat spine + mixer
    ax.add_patch(Rectangle((x + w - 30, y + 12), 2.2, th - 70, facecolor="#AEB7C4",
                           edgecolor="none", zorder=3))
    return x + w - 29, y + 12, th


# API tower
t1x, t1y, t1h = tower(BX + 14, 560, BW - 118, "API tower", CORAL_T, CORAL)
# Excipient tower
t2x, t2y, t2h = tower(BX + 14, 118, BW - 118, "Excipient tower", TEAL_T, TEAL)

txt(BX + BW / 2 - 30, 546, "same architecture, separate untied weights", size=7.8,
    color=MUTED, style="italic", ha="center")

# mixers and 96-D bars
for (tx, ty, th, lab) in ((t1x, t1y, t1h, "API"), (t2x, t2y, t2h, "Excipient")):
    cy = ty + (th - 70) / 2
    rbox(BX + BW - 96, cy - 26, 44, 52, fc=NAVY, ec=NAVY, lw=0, r=7, z=4)
    txt(BX + BW - 74, cy + 8, "Mix /", size=8.2, color="white", weight="bold", ha="center", z=6)
    txt(BX + BW - 74, cy - 6, "project", size=8.2, color="white", weight="bold", ha="center", z=6)
    txt(BX + BW - 74, cy - 19, "208→96", size=6.8, color="#A9B8CC", ha="center", z=6)
    arrow(tx + 2, cy, BX + BW - 96, cy, color="#AEB7C4", lw=1.1)
    arrow(BX + BW - 52, cy, BX + BW - 34, cy, color="#AEB7C4", lw=1.1)
    rbox(BX + BW - 34, cy - 55, 20, 110, fc="#DDE6F0", ec=BLUE, lw=1.0, r=5, z=4)
    ax.text(BX + BW - 24, cy, f"{lab}  96-D", fontsize=7.6, color=NAVY, rotation=90,
            ha="center", va="center", zorder=6, fontweight="bold")

# cross-attention band
rbox(BX + 14, 462, BW - 28, 74, fc="#F3F0FA", ec=PURPLE, lw=1.2, r=9, z=3)
txt(BX + 28, 516, "Bidirectional cross-attention", size=9.4, weight="bold", color=NAVY)
txt(BX + 28, 497, "each molecule's projected node states attend to the other's;", size=7.6,
    color=MUTED)
txt(BX + 28, 481, "8 heads · $d_k$ = 128/8 = 16 · CLS position pools the result",
    size=7.6, color=MUTED)
arrow(BX + 150, 560, BX + 150, 536, color=PURPLE, lw=1.2, style="<|-|>")
arrow(BX + 150, 462, BX + 150, 438, color=PURPLE, lw=1.2, style="<|-|>")

# ===========================================================================
# C. Prior-gated bilinear head
# ===========================================================================
CX, CW = 800, 378
container(CX, 55, CW, 890, "Prior-gated bilinear (PGB) head")
header(CX + 12, 872, CW - 24, 40, "C", "Pair interaction and prior")

# --- 1) pair description
txt(CX + 18, 862, "1)  Pair description", size=9.4, weight="bold", color=NAVY)
PD = [("h_API ‖ h_EXC", "concatenation", "192", BLUE, BLUE_T),
      ("h_API $\\odot$ h_EXC", "elementwise product", "96", BLUE, BLUE_T),
      ("|h_API − h_EXC|", "absolute difference", "96", BLUE, BLUE_T)]
for i, (name, sub, dim, c, ct) in enumerate(PD):
    ry = 800 - i * 46
    rbox(CX + 18, ry, 212, 40, fc=ct, ec=c, lw=1.0, r=7, z=3)
    txt(CX + 30, ry + 25, name, size=8.6, weight="bold", color=INK)
    txt(CX + 30, ry + 11, sub, size=7.2, color=MUTED)
    rbox(CX + 238, ry + 9, 32, 22, fc="white", ec=c, lw=1.0, r=5, z=4)
    txt(CX + 254, ry + 20, dim, size=8.2, weight="bold", color=c, ha="center")

# bilinear
rbox(CX + 18, 606, 212, 56, fc=PURPLE_T, ec=PURPLE, lw=1.1, r=7, z=3)
txt(CX + 30, 646, "Low-rank bilinear", size=8.8, weight="bold", color=INK)
txt(CX + 30, 631, "b = (U h_API) $\\odot$ (V h_EXC)", size=7.4, color=MUTED)
txt(CX + 30, 617, "U, V : 16 × 96, bias-free", size=7.2, color=MUTED)
rbox(CX + 238, 623, 32, 22, fc="white", ec=PURPLE, lw=1.0, r=5, z=4)
txt(CX + 254, 634, "16", size=8.2, weight="bold", color=PURPLE, ha="center")

# prior + mechanism
rbox(CX + 18, 548, 212, 50, fc=AMBER_T, ec=AMBER, lw=1.1, r=7, z=3)
txt(CX + 30, 584, "Excipient prior vector", size=8.6, weight="bold", color=INK)
txt(CX + 30, 570, "p_exact, p_delta, p_family,", size=7.0, color=MUTED)
txt(CX + 30, 559, "log n, unseen", size=7.0, color=MUTED)
rbox(CX + 238, 562, 32, 22, fc="white", ec=AMBER, lw=1.0, r=5, z=4)
txt(CX + 254, 573, "5", size=8.2, weight="bold", color=AMBER, ha="center")

rbox(CX + 18, 500, 212, 42, fc="#FBEFE2", ec="#C77D3A", lw=1.1, r=7, z=3)
txt(CX + 30, 527, "Mechanism flags", size=8.6, weight="bold", color=INK)
txt(CX + 30, 512, "5 pair-level SMARTS rules", size=7.2, color=MUTED)
rbox(CX + 238, 510, 32, 22, fc="white", ec="#C77D3A", lw=1.0, r=5, z=4)
txt(CX + 254, 521, "5", size=8.2, weight="bold", color="#C77D3A", ha="center")

# concat spine -> 410
rbox(CX + 288, 500, 26, 340, fc="#E9EEF5", ec=NAVY, lw=1.1, r=6, z=4)
ax.text(CX + 301, 670, "concatenate   410-D", fontsize=8, color=NAVY, rotation=90,
        ha="center", va="center", zorder=6, fontweight="bold")
for ry in (820, 774, 728, 634, 573, 521):
    arrow(CX + 270, ry, CX + 288, ry, color="#AEB7C4", lw=0.9)

# --- 2) gate
txt(CX + 18, 476, "2)  Prior-informed gating", size=9.4, weight="bold", color=NAVY)
rbox(CX + 18, 350, 250, 116, fc="#FDF6EA", ec=AMBER, lw=1.1, r=8, z=3)
txt(CX + 30, 448, "Gate context", size=8.8, weight="bold", color=INK)
GITEMS = [("5", "excipient prior", AMBER), ("18", "API chemistry flags", TEAL),
          ("18", "excipient chemistry flags", TEAL), ("5", "mechanism flags", "#C77D3A")]
for i, (n, lab, c) in enumerate(GITEMS):
    yy = 430 - i * 16
    rbox(CX + 30, yy - 6, 22, 13, fc="white", ec=c, lw=0.9, r=3, z=4)
    txt(CX + 41, yy, n, size=6.8, weight="bold", color=c, ha="center", z=6)
    txt(CX + 58, yy, lab, size=7.4, color=MUTED)
txt(CX + 30, 364, "46 → 32 → 16,  σ", size=8, weight="bold", color=NAVY)
rbox(CX + 288, 398, 26, 40, fc="#FDF3E4", ec=AMBER, lw=1.1, r=5, z=4)
ax.text(CX + 301, 418, "gate 16", fontsize=6.8, color="#9A6B1E", rotation=90,
        ha="center", va="center", zorder=6, fontweight="bold")
arrow(CX + 268, 418, CX + 288, 418, color=AMBER, lw=1.1)
arrow(CX + 301, 438, CX + 301, 500, color=AMBER, lw=1.1)
txt(CX + 318, 468, "gates the\nbilinear term", size=6.9, color="#9A6B1E",
    style="italic", va="center")

# --- 3) prediction
txt(CX + 18, 340, "3)  Prediction", size=9.4, weight="bold", color=NAVY)
rbox(CX + 18, 262, 160, 62, fc=NAVY, ec=NAVY, lw=0, r=8, z=4)
txt(CX + 98, 303, "MLP", size=10.5, color="white", weight="bold", ha="center", z=6)
txt(CX + 98, 283, "410 → 128 → 48 → 1", size=8.6, color="#B9C7DA", ha="center", z=6)
txt(CX + 98, 269, "pair term  r", size=7.4, color="#8FA3BD", ha="center", style="italic", z=6)
arrow(CX + 301, 500, CX + 301, 330, color="#AEB7C4", lw=1.1)
arrow(CX + 301, 330, CX + 184, 330, color="#AEB7C4", lw=1.1, style="-")
arrow(CX + 184, 330, CX + 184, 293, color="#AEB7C4", lw=1.1)
arrow(CX + 184, 293, CX + 178, 293, color="#AEB7C4", lw=1.1)

rbox(CX + 196, 262, 172, 62, fc=AMBER_T, ec=AMBER, lw=1.1, r=8, z=4)
txt(CX + 282, 305, "Prior trust weight", size=8.6, weight="bold", color=INK, ha="center")
txt(CX + 282, 288, "w = σ(5 → 8 → 1)", size=8.2, color=NAVY, ha="center")
txt(CX + 282, 272, "learned trust in the prior", size=7.1, color=MUTED, ha="center",
    style="italic")

rbox(CX + 18, 182, 350, 64, fc="#EEF2F7", ec=NAVY, lw=1.2, r=8, z=4)
txt(CX + 193, 224, "z  =  r  +  w · logit(p)  +  b", size=12, weight="bold",
    color=NAVY, ha="center")
txt(CX + 193, 199, "b initialised at 1.2 × the training log-odds", size=7.4,
    color=MUTED, ha="center", style="italic")
arrow(CX + 98, 262, CX + 98, 246, color="#AEB7C4", lw=1.1)
arrow(CX + 282, 262, CX + 282, 246, color="#AEB7C4", lw=1.1)

rbox(CX + 104, 108, 178, 52, fc=CORAL_T, ec=CORAL, lw=1.2, r=8, z=4)
txt(CX + 193, 134, "P(incompatible) = $\\sigma$(z)", size=10, weight="bold", color=INK, ha="center")
arrow(CX + 193, 182, CX + 193, 160, color="#AEB7C4", lw=1.1)

txt(CX + 18, 86, "1,366,011 trainable parameters · 8.7 M frozen in the pretrained backbone",
    size=7.4, color=MUTED, style="italic")

# ===========================================================================
# D. Prediction and evaluation
# ===========================================================================
DX, DW = 1208, 272
container(DX, 55, DW, 890, "Decision and evaluation")
header(DX + 12, 872, DW - 24, 40, "D", "Output")

# incompatible box
rbox(DX + 14, 782, DW - 28, 86, fc=CORAL_T, ec=CORAL, lw=1.2, r=9, z=3)
ax.add_patch(Circle((DX + 36, 845), 9, facecolor=CORAL, edgecolor="none", zorder=5))
txt(DX + 36, 845, "!", size=9, color="white", weight="bold", ha="center", z=6)
txt(DX + 52, 845, "Potential incompatibility", size=9.2, weight="bold", color=CORAL)
txt(DX + 28, 822, "$\\hat{p}$ ≥ 0.754 — prioritise this pair for", size=7.8, color=MUTED)
txt(DX + 28, 806, "experimental compatibility testing", size=7.8, color=MUTED)

# sigmoid inset
sx, sy, sw, sh = DX + 30, 620, DW - 76, 130
rbox(sx - 12, sy - 14, sw + 34, sh + 34, fc="white", ec="#CFD6E0", lw=1.0, r=8, z=3)
zz = np.linspace(-6, 6, 300)
pp = 1 / (1 + np.exp(-zz))
ax.plot(sx + (zz + 6) / 12 * sw, sy + pp * sh, color=NAVY, lw=1.8, zorder=6)
thr = 0.754
ax.add_patch(Rectangle((sx, sy + thr * sh), sw, (1 - thr) * sh, facecolor=CORAL_T,
                       edgecolor="none", zorder=4))
ax.add_patch(Rectangle((sx, sy), sw, thr * sh, facecolor=TEAL_T, edgecolor="none", zorder=4))
ax.plot([sx, sx + sw], [sy + thr * sh] * 2, color=NAVY, lw=1.0, ls=(0, (4, 3)), zorder=7)
txt(sx + sw - 4, sy + thr * sh + 9, "t = 0.754", size=7.6, color=NAVY, weight="bold", ha="right", z=8)
ax.plot([sx, sx], [sy, sy + sh], color="#AEB7C4", lw=0.9, zorder=5)
txt(sx - 6, sy + sh, "1", size=7, color=MUTED, ha="right", z=6)
txt(sx - 6, sy, "0", size=7, color=MUTED, ha="right", z=6)
txt(sx + sw, sy - 9, "z", size=7.5, color=MUTED, ha="right", style="italic", z=6)
arrow(sx + sw / 2, sy + sh + 20, sx + sw / 2, 782, color=CORAL, lw=1.1)
arrow(sx + sw / 2, sy - 14, sx + sw / 2, 548, color=TEAL, lw=1.1)

# compatible box
rbox(DX + 14, 486, DW - 28, 62, fc=TEAL_T, ec=TEAL, lw=1.2, r=9, z=3)
ax.add_patch(Circle((DX + 36, 523), 9, facecolor=TEAL, edgecolor="none", zorder=5))
ax.plot([DX + 32, DX + 35.5, DX + 41], [523, 518.5, 527.5], color="white", lw=1.7,
        solid_capstyle="round", zorder=7)
txt(DX + 52, 523, "Compatible", size=9.2, weight="bold", color=TEAL)
txt(DX + 28, 502, "lower predicted risk", size=7.8, color=MUTED)

# evaluation table
rbox(DX + 14, 150, DW - 28, 312, fc="white", ec="#CFD6E0", lw=1.0, r=9, z=3)
txt(DX + 28, 440, "Evaluation", size=9.6, weight="bold", color=NAVY)
txt(DX + 28, 420, "five-seed probability ensemble", size=7.2, color=MUTED, style="italic")
c1, c2 = DX + 150, DX + 228
txt(c1, 396, "Validation", size=7.8, weight="bold", color=NAVY, ha="center")
txt(c1, 384, "(774)", size=6.8, color=MUTED, ha="center")
txt(c2, 396, "External", size=7.8, weight="bold", color=NAVY, ha="center")
txt(c2, 384, "(22)", size=6.8, color=MUTED, ha="center")
ax.plot([DX + 26, DX + DW - 26], [374, 374], color="#D5DCE5", lw=0.9, zorder=5)
METRICS = [("MCC", "0.6929", "0.8281"), ("PR-AUC", "0.7416", "0.9407"),
           ("ROC-AUC", "0.9477", "0.9333"), ("F1", "0.7107", "0.8889"),
           ("TNR", "0.9858", "1.0000"), ("Correct", "739/774", "20/22")]
for i, (m, a, b) in enumerate(METRICS):
    yy = 354 - i * 26
    txt(DX + 28, yy, m, size=8.2, color=INK)
    txt(c1, yy, a, size=8.2, color=INK, ha="center")
    txt(c2, yy, b, size=8.2, weight="bold", color=NAVY, ha="center")
    if i < len(METRICS) - 1:
        ax.plot([DX + 26, DX + DW - 26], [yy - 13, yy - 13], color="#EDF1F5", lw=0.8, zorder=5)
txt(DX + 28, 176, "Threshold fixed on validation at TNR ≥ 0.97;\n"
                  "the external set is absent from training.",
    size=7, color=MUTED, style="italic", va="center")

# ---- inter-panel arrows ---------------------------------------------------
arrow(AX + AW, 500, BX, 500, color=GREY, lw=1.4)
arrow(BX + BW, 500, CX, 500, color=GREY, lw=1.4)
ex = CX + CW + 9
arrow(CX + CW, 134, ex, 134, color=GREY, lw=1.4, style="-")
arrow(ex, 134, ex, 686, color=GREY, lw=1.4, style="-")
arrow(ex, 686, DX + 14, 686, color=GREY, lw=1.4)

os.makedirs(os.path.dirname(OUT), exist_ok=True)
fig.savefig(OUT, dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.04)
plt.close(fig)
print("wrote", OUT)
