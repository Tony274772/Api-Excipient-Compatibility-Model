"""ARES architecture — pastel pipeline diagram (architecture only).

Dimensions taken from the implementation:
  tower : 128 (cross-attended CLS) + 32 (MACCS) + 24 (desc) + 16 (flags) + 8 (salt) = 208 -> 96
  head  : 96+96+96+96 + 16 (gated bilinear) + 5 (prior) + 5 (mechanism) = 410 -> 128 -> 48 -> 1
  gate  : 5 + 18 + 18 + 5 = 46 -> 32 -> 16
  trust : 5 -> 8 -> 1
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Circle, Polygon

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fig_arch.png")

PEACH,  PEACH_E  = "#FBDCC6", "#E2925F"
PINK,   PINK_E   = "#FADEE4", "#DE7D96"
MINT,   MINT_E   = "#D4F0E4", "#49AE8A"
LAV,    LAV_E    = "#E6DFF6", "#8F72C9"
SKY,    SKY_E    = "#DCEBFA", "#5F9FD8"
BUTTER, BUTTER_E = "#FDF3D4", "#D4AC33"
STONE_E = "#A9B3BF"
INK, SOFT, LINE = "#2B2B2B", "#5E6672", "#3A3A3A"
MATRIX_COLS = ["#F6C9A8", "#F4B3C2", "#CFC2EE", "#AFD4F2", "#A9E0C8", "#F8E3A8",
               "#E9BFE0", "#BFE6DE"]

W, H = 1660.0, 1010.0
fig = plt.figure(figsize=(13.7, 8.34))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.set_axis_off()
fig.patch.set_facecolor("white")
plt.rcParams["font.sans-serif"] = ["Arial", "Helvetica", "DejaVu Sans"]


# ---- primitives -----------------------------------------------------------
def rbox(x, y, w, h, fc="white", ec=STONE_E, lw=1.1, r=10, z=2):
    ax.add_patch(FancyBboxPatch((x + r, y + r), w - 2 * r, h - 2 * r,
                                boxstyle=f"round,pad={r},rounding_size={r}",
                                linewidth=lw, edgecolor=ec, facecolor=fc,
                                zorder=z, mutation_aspect=1))


def pill(x, y, w, h, s, fc=PEACH, ec=PEACH_E, size=11, z=4):
    rbox(x, y, w, h, fc=fc, ec=ec, lw=1.3, r=h / 2, z=z)
    ax.text(x + w / 2, y + h / 2, s, fontsize=size, color=INK, fontweight="bold",
            ha="center", va="center", zorder=z + 2)


def label(x, y, s, size=9.5, color=INK, weight="normal", ha="left", va="center",
          style="normal", z=6, family="sans-serif"):
    ax.text(x, y, s, fontsize=size, color=color, fontweight=weight, ha=ha, va=va,
            style=style, zorder=z, family=family)


def caption(x, y, s, size=10.5):
    ax.text(x, y, s, fontsize=size, color=INK, ha="center", va="top",
            style="italic", family="serif", zorder=6)


def strip(x, y, n, s=13, gap=3, color=SKY, ec=None):
    for i in range(n):
        ax.add_patch(Rectangle((x + i * (s + gap), y), s, s, facecolor=color,
                               edgecolor=ec or color, linewidth=0.8, zorder=5))
    return x + n * (s + gap) - gap


def vstrip(x, y, n, s=15, gap=3, colors=None):
    for i in range(n):
        c = colors[i % len(colors)] if colors else SKY
        ax.add_patch(Rectangle((x, y + i * (s + gap)), s, s, facecolor=c,
                               edgecolor="white", linewidth=0.9, zorder=5))
    return y + n * (s + gap) - gap


def matrix(x, y, nc, nr, s=19, gap=3, seed=0):
    r = np.random.default_rng(seed)
    for i in range(nr):
        for j in range(nc):
            ax.add_patch(Rectangle((x + j * (s + gap), y + i * (s + gap)), s, s,
                                   facecolor=MATRIX_COLS[r.integers(0, len(MATRIX_COLS))],
                                   edgecolor="white", linewidth=0.9, zorder=5))
    return x + nc * (s + gap) - gap, y + nr * (s + gap) - gap


def arrow(x1, y1, x2, y2, color=LINE, lw=1.1, ms=9, cs=None, z=7):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                 mutation_scale=ms, linewidth=lw, color=color,
                                 zorder=z, shrinkA=0, shrinkB=0,
                                 connectionstyle=cs or "arc3,rad=0"))


def elbow(x1, y1, x2, y2, first="h", rad=12, **kw):
    cs = (f"angle,angleA=0,angleB=90,rad={rad}" if first == "h"
          else f"angle,angleA=90,angleB=0,rad={rad}")
    arrow(x1, y1, x2, y2, cs=cs, **kw)


def odot(cx, cy, r=11):
    ax.add_patch(Circle((cx, cy), r, facecolor="white", edgecolor=LAV_E, linewidth=1.3, zorder=8))
    ax.add_patch(Circle((cx, cy), 3.4, facecolor=LAV_E, edgecolor="none", zorder=9))


# ===========================================================================
# 1  Inputs
# ===========================================================================
pill(36, 920, 204, 42, "API  SMILES", size=11.5)
label(138, 906, "CC(CCCO)NC1=C2C(=CC(=C1)OC)C=CC=N2", size=6.5, color=SOFT,
      ha="center", family="monospace")
pill(36, 836, 204, 42, "Excipient  SMILES", size=11.5)
label(138, 822, "C(C1C(C(C(C(O1)OC2...)O)O)O)O", size=6.5, color=SOFT,
      ha="center", family="monospace")

rbox(36, 686, 204, 104, fc="white", ec=PINK_E, lw=1.3, r=12)
label(138, 766, "fragments", size=10, weight="bold", ha="center")
rbox(54, 714, 104, 34, fc=PINK, ec=PINK_E, lw=1.1, r=8, z=3)
label(106, 731, "parent", size=9, ha="center")
ax.add_patch(Circle((198, 731), 17, facecolor=PEACH, edgecolor=PEACH_E, linewidth=1.2, zorder=3))
ax.text(198, 731, "$\\mathrm{Cl}^{-}$", fontsize=9, color=INK, ha="center", va="center", zorder=5)
label(138, 700, "each block is computed over all fragments", size=7.2, color=SOFT,
      ha="center", style="italic")
caption(138, 676, "salt-aware parsing")

arrow(104, 920, 104, 794, cs="arc3,rad=0")
arrow(172, 836, 172, 794, cs="arc3,rad=0")

# ===========================================================================
# 2  Molecular tower
# ===========================================================================
TX, TY, TW, TH = 280, 560, 730, 415
rbox(TX, TY, TW, TH, fc="#FCFDFE", ec=SKY_E, lw=1.4, r=16, z=1)
label(TX + 24, TY + 387, "Molecular tower", size=12.5, weight="bold")
label(TX + 24, TY + 366, "run twice — API and excipient, same layout, untied weights",
      size=8.4, color=SOFT, style="italic")

# molecular graph
gx, gy = 322, 800
nodes = [(0, 52), (42, 86), (92, 68), (106, 18), (58, 0), (14, 12), (136, 96)]
for a, b in [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0), (2, 6)]:
    ax.plot([gx + nodes[a][0], gx + nodes[b][0]], [gy + nodes[a][1], gy + nodes[b][1]],
            color=LINE, lw=1.3, zorder=4, solid_capstyle="round")
for (nx, ny) in nodes:
    ax.add_patch(Circle((gx + nx, gy + ny), 12, facecolor=PINK, edgecolor=PINK_E,
                        linewidth=1.3, zorder=5))
caption(gx + 62, 786, "molecular graph")

# directed message passing
mx, my = 500, 822
label(mx + 118, my + 84, "directed message passing", size=9.8, weight="bold", ha="center")
for i in range(3):
    bx = mx + i * 82
    rbox(bx, my, 64, 46, fc=LAV, ec=LAV_E, lw=1.2, r=9, z=4)
    label(bx + 32, my + 23, f"t{i+1}", size=9.5, ha="center")
    if i < 2:
        arrow(bx + 64, my + 23, bx + 82, my + 23, lw=1.0, ms=8)
label(mx + 118, my - 16, "frozen CheMeleon weights", size=7.6, color=SOFT,
      ha="center", style="italic")
arrow(gx + 150, gy + 92, mx - 8, my + 30, cs="arc3,rad=-0.14")

# atom states
nmx, nmy = 790, 806
mxe, mye = matrix(nmx, nmy, 4, 4, s=17, gap=3, seed=3)
arrow(mx + 246, my + 23, nmx - 10, nmy + 40, cs="arc3,rad=0.12")
caption(nmx + 37, 798, "atom states")

# fixed blocks
BLOCKS = [("MACCS keys", "167 structural keys", SKY, SKY_E, "32", 11),
          ("RDKit descriptors", "12 physicochemical", PINK, PINK_E, "24", 8),
          ("Chemistry flags", "18 binary SMARTS", MINT, MINT_E, "16", 9),
          ("Salt context", "8 counts and charges", BUTTER, BUTTER_E, "8", 6)]
for i, (name, sub, fc, ec, dim, n) in enumerate(BLOCKS):
    by = 730 - i * 42
    label(312, by + 12, name, size=9.4, weight="bold")
    label(312, by - 2, sub, size=7.3, color=SOFT)
    end = strip(462, by - 2, n, s=12, gap=3, color=fc, ec=ec)
    arrow(end + 8, by + 4, end + 26, by + 4, lw=1.0, ms=8)
    rbox(end + 30, by - 9, 38, 26, fc="white", ec=ec, lw=1.1, r=6, z=4)
    label(end + 49, by + 4, dim, size=8.8, weight="bold", color=ec, ha="center")

# concat spine
csx = 714
label(csx - 24, 792, "concatenate", size=9.4, weight="bold", ha="right")
vstrip(csx, 586, 10, s=15, gap=3,
       colors=[LAV, LAV, SKY, SKY, PINK, PINK, MINT, MINT, BUTTER, "#E8EDF2"])
label(csx + 28, 700, "208", size=10, weight="bold")
for i in range(4):
    by = 730 - i * 42
    arrow(696, by + 4, csx - 4, by + 4, lw=1.0, ms=8)
elbow(nmx - 4, nmy + 8, csx + 8, 768, first="h", rad=9, lw=1.0, ms=8)

rbox(778, 648, 92, 60, fc=LAV, ec=LAV_E, lw=1.3, r=10, z=4)
label(824, 687, "Mix /", size=9.8, weight="bold", ha="center")
label(824, 669, "project", size=9.8, weight="bold", ha="center")
arrow(csx + 20, 678, 774, 678, lw=1.1)
arrow(870, 678, 898, 678, lw=1.1)
vstrip(902, 644, 4, s=16, gap=3, colors=[MINT])
label(930, 678, "96", size=10, weight="bold")
caption(916, 630, "tower embedding")

# ===========================================================================
# 3  Cross-attention
# ===========================================================================
AX_, AY_, AW_, AH_ = 1050, 620, 572, 355
rbox(AX_, AY_, AW_, AH_, fc="#FCFBFE", ec=LAV_E, lw=1.4, r=16, z=1)
label(AX_ + 24, AY_ + 327, "Bidirectional cross-attention", size=12.5, weight="bold")
label(AX_ + 24, AY_ + 306, "API atom states attend to the excipient's, and the reverse",
      size=8.4, color=SOFT, style="italic")

amx, amy = 1082, 700
ame, amye = matrix(amx, amy, 6, 6, s=19, gap=3, seed=17)
caption(amx + 65, 690, "attention maps · 8 heads")

rbox(1272, 742, 132, 52, fc=MINT, ec=MINT_E, lw=1.3, r=10, z=4)
label(1338, 768, "CLS pooling", size=9.8, weight="bold", ha="center")
arrow(ame + 12, amy + 62, 1268, 768, cs="arc3,rad=0.12")

for i, (sub, col) in enumerate([("API", PEACH), ("EXC", MINT)]):
    ox = 1452 + i * 74
    vstrip(ox, 724, 5, s=16, gap=3, colors=[col])
    ax.text(ox + 8, 716, f"$h_{{\\mathrm{{{sub}}}}}$", fontsize=11, color=INK,
            ha="center", va="top", zorder=6)
    label(ox + 8, 828, "96", size=9.2, weight="bold", ha="center")
    arrow(1408, 768, ox - 8, 768, lw=1.0, ms=8)
caption(1497, 694, "two pair embeddings")

arrow(TX + TW, 800, AX_ - 4, 800, lw=1.3)

# ===========================================================================
# 4  Pair interaction
# ===========================================================================
PX, PY, PW, PH = 280, 90, 620, 450
rbox(PX, PY, PW, PH, fc="#FFFCFD", ec=PINK_E, lw=1.4, r=16, z=1)
label(PX + 24, PY + 422, "Pair interaction", size=12.5, weight="bold")

PAIR = [("$h_{\\mathrm{API}}\\;\\|\\;h_{\\mathrm{EXC}}$", "concatenation", "192", 436),
        ("$h_{\\mathrm{API}}\\odot h_{\\mathrm{EXC}}$", "elementwise product", "96", 372),
        ("$|h_{\\mathrm{API}}-h_{\\mathrm{EXC}}|$", "absolute difference", "96", 308)]
for expr, sub, dim, py in PAIR:
    rbox(310, py, 250, 52, fc=SKY, ec=SKY_E, lw=1.2, r=9, z=3)
    ax.text(326, py + 33, expr, fontsize=10.5, color=INK, va="center", zorder=6)
    label(326, py + 15, sub, size=7.4, color=SOFT)
    rbox(574, py + 13, 40, 26, fc="white", ec=SKY_E, lw=1.1, r=6, z=4)
    label(594, py + 26, dim, size=8.8, weight="bold", color=SKY_E, ha="center")

# low-rank bilinear
blx, bly = 310, 180
rbox(blx, bly, 304, 110, fc=LAV, ec=LAV_E, lw=1.2, r=10, z=3)
label(blx + 16, bly + 88, "low-rank bilinear", size=9.8, weight="bold")
label(blx + 16, bly + 71, "U, V : 16 × 96, bias-free", size=7.3, color=SOFT)
for nm, yy in [("U", bly + 48), ("V", bly + 20)]:
    ax.add_patch(Polygon([[blx + 22, yy - 13], [blx + 64, yy], [blx + 22, yy + 13]],
                         closed=True, facecolor="white", edgecolor=LAV_E,
                         linewidth=1.2, zorder=5))
    label(blx + 36, yy, nm, size=9.5, weight="bold", ha="center")
odot(blx + 94, bly + 34)
arrow(blx + 64, bly + 48, blx + 86, bly + 40, lw=1.0, ms=8)
arrow(blx + 64, bly + 20, blx + 86, bly + 28, lw=1.0, ms=8)
arrow(blx + 106, bly + 34, blx + 134, bly + 34, lw=1.0, ms=8)
strip(blx + 140, bly + 27, 5, s=14, gap=3, color=BUTTER, ec=BUTTER_E)
label(blx + 236, bly + 34, "rank 16", size=9, weight="bold")

# prior + mechanism chips
rbox(310, 116, 142, 40, fc=BUTTER, ec=BUTTER_E, lw=1.2, r=9, z=3)
label(381, 136, "prior   5", size=9, weight="bold", ha="center")
rbox(466, 116, 148, 40, fc=PEACH, ec=PEACH_E, lw=1.2, r=9, z=3)
label(540, 136, "mechanism   5", size=9, weight="bold", ha="center")

# gate
gxx, gyy = 640, 116
rbox(gxx, gyy, 240, 216, fc=BUTTER, ec=BUTTER_E, lw=1.2, r=10, z=3)
label(gxx + 18, gyy + 190, "gate", size=10, weight="bold")
for i, (n, lab) in enumerate([("5", "excipient prior"), ("18", "API flags"),
                              ("18", "excipient flags"), ("5", "mechanism flags")]):
    yy = gyy + 162 - i * 26
    rbox(gxx + 18, yy - 10, 32, 20, fc="white", ec=BUTTER_E, lw=1.0, r=5, z=4)
    label(gxx + 34, yy, n, size=7.9, weight="bold", color="#8F7418", ha="center")
    label(gxx + 58, yy, lab, size=8.3)
label(gxx + 18, gyy + 38, "46 → 32 → 16,  σ", size=9.6, weight="bold")
label(gxx + 18, gyy + 18, "scales the bilinear term", size=7.6, color=SOFT, style="italic")
arrow(gxx - 4, gyy + 118, blx + 310, gyy + 118, lw=1.1)
caption(PX + PW / 2, PY - 14, "pair description  ·  410 values")

elbow(1497, AY_ - 4, 620, PY + PH + 4, first="v", rad=14, lw=1.3)

# ===========================================================================
# 5  Prior-gated head
# ===========================================================================
HX, HY, HW, HH = 940, 60, 682, 480
rbox(HX, HY, HW, HH, fc="#FDFCFA", ec=BUTTER_E, lw=1.4, r=16, z=1)
label(HX + 24, HY + 452, "Prior-gated head", size=12.5, weight="bold")

vx = 978
vstrip(vx, 196, 11, s=15, gap=3, colors=[SKY, SKY, SKY, PINK, PINK, MINT, MINT,
                                         LAV, LAV, BUTTER, PEACH])
label(vx + 8, 412, "410", size=10, weight="bold", ha="center")
caption(vx + 8, 186, "pair vector")
arrow(900, 300, vx - 12, 300, lw=1.3)

rbox(1070, 268, 206, 78, fc=LAV, ec=LAV_E, lw=1.3, r=11, z=4)
label(1173, 320, "MLP", size=11.5, weight="bold", ha="center")
label(1173, 299, "410 → 128 → 48 → 1", size=9.4, ha="center")
label(1173, 282, "pair term  r", size=7.8, color=SOFT, ha="center", style="italic")
arrow(vx + 24, 307, 1066, 307, lw=1.1)

rbox(1330, 268, 258, 78, fc=PEACH, ec=PEACH_E, lw=1.3, r=11, z=4)
label(1459, 324, "prior trust weight", size=10, weight="bold", ha="center")
ax.text(1459, 303, "$w=\\sigma(5\\rightarrow 8\\rightarrow 1)$", fontsize=10.5,
        color=INK, ha="center", va="center", zorder=6)
label(1459, 283, "learned from the prior vector", size=7.6, color=SOFT,
      ha="center", style="italic")

rbox(1330, 376, 258, 86, fc=BUTTER, ec=BUTTER_E, lw=1.2, r=10, z=4)
label(1459, 442, "excipient prior vector", size=9.6, weight="bold", ha="center")
strip(1385, 404, 5, s=15, gap=4, color="white", ec=BUTTER_E)
label(1459, 390, "exact · delta · family · log n · unseen", size=7.3,
      color=SOFT, ha="center", style="italic")
arrow(1459, 372, 1459, 350, lw=1.0, ms=8)

rbox(1000, 156, 580, 84, fc="white", ec=STONE_E, lw=1.3, r=12, z=4)
ax.text(1290, 196, "$z \\;=\\; r \\;+\\; w\\cdot\\mathrm{logit}(p)\\;+\\;b$",
        fontsize=17, color=INK, ha="center", va="center", zorder=6)
label(1290, 170, "p is the excipient's smoothed incompatibility prior;  b a learned bias",
      size=7.8, color=SOFT, ha="center", style="italic")
arrow(1173, 264, 1173, 244, lw=1.1)
arrow(1459, 264, 1459, 244, lw=1.1)

pill(1140, 82, 300, 52, "P(incompatible)  =  σ(z)", size=12.5)
arrow(1290, 152, 1290, 138, lw=1.2)

fig.savefig(OUT, dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.06)
plt.close(fig)
print("wrote", OUT)
