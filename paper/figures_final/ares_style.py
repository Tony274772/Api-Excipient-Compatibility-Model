"""One validated palette for every ARES paper figure.

Categorical order BLUE -> CORAL -> TEAL -> AMBER, fixed, never cycled.
Validated with the dataviz validator (light mode, #ffffff surface):
  lightness band PASS | chroma floor PASS | CVD separation PASS (worst dE 10.9 protan)
  normal-vision floor PASS (worst dE 24.0) | contrast WARN on AMBER -> AMBER series are
  always directly labelled, so identity is never carried by colour alone.
NAVY is furniture/ink (headers, frames, text), never a categorical series.
"""
import os
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

BLUE = "#2F6FA8"
CORAL = "#E2644A"
TEAL = "#2A9D8F"
AMBER = "#E8A33D"
CATEGORICAL = [BLUE, CORAL, TEAL, AMBER]

NAVY = "#1F3354"      # ink: headings, table header bands, frames
INK = "#1F2933"
INK_MUTED = "#5A6472"
GRID = "#DCE1E8"
REF = "#8A93A3"       # reference lines, neutral bars
SURFACE = "#FFFFFF"

# row tints for the reference-table figures (same hues, high lightness)
TINTS = ["#EAF1F8", "#FDEEEA", "#E8F5F2", "#FDF4E6"]

SEQ = LinearSegmentedColormap.from_list(
    "ares_seq", ["#F1F6FB", "#D3E2F0", "#A6C5E0", "#6B9CC8", "#3C7CB0", "#2F6FA8", "#1C4A70"])
DIV = LinearSegmentedColormap.from_list(
    "ares_div", ["#A33A24", "#D98A75", "#EFE2DD", "#EEEEEE", "#D5E6E3", "#5FB8AC", "#1F7A70"])


def use_style():
    mpl.rcParams.update({
        "figure.dpi": 110,
        "savefig.dpi": 400,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.015,
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8.5,
        "axes.titlesize": 9,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.5,
        "axes.edgecolor": INK_MUTED,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": INK_MUTED,
        "ytick.color": INK_MUTED,
        "axes.linewidth": 0.7,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "legend.frameon": False,
        "lines.linewidth": 1.6,
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "pdf.fonttype": 42,
    })


def grid_x(ax):
    ax.xaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def grid_y(ax):
    ax.yaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def panel(ax, letter, dx=-0.13, dy=1.03):
    ax.text(dx, dy, f"({letter})", transform=ax.transAxes, fontsize=9.5,
            fontweight="bold", va="bottom", ha="left", color=NAVY)


def save(fig, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    print("  wrote", os.path.basename(path))
