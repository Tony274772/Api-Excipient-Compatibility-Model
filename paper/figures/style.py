"""Shared style for the ARES paper figures.

Print-first: Elsevier column widths, 8 pt sans text, vector PDF + 600 dpi PNG.

Colour rules followed here (and why):
  * Categorical hues are the Okabe-Ito colour-blind-safe set, assigned in a FIXED
    order and never cycled. Validated: lightness band, chroma floor, deutan/tritan
    adjacent separation (worst dE 11.0), normal-vision floor (worst dE 16.4).
    ORANGE sits at 2.25:1 against white, so every series using it is directly
    labelled - identity is never carried by colour alone.
  * Magnitude uses ONE hue, light -> dark (never a rainbow).
  * Polarity uses two hues with a NEUTRAL GREY midpoint.
  * Replicates (the five seeds) are not identities: they share one recessive grey
    and the quantity of interest is drawn on top in an accent colour.
"""

import os

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

# --------------------------------------------------------------------------- paths
FIG_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(FIG_DIR, "out")
PROJECT_ROOT = os.path.dirname(os.path.dirname(FIG_DIR))

# --------------------------------------------------------------------------- widths (mm -> in)
COL1 = 90 / 25.4      # Elsevier single column
COL15 = 140 / 25.4    # 1.5 column
COL2 = 190 / 25.4     # double column

# --------------------------------------------------------------------------- categorical
# Fixed order. Never cycled; a 6th series means faceting, not a new hue.
BLUE = "#0072B2"
ORANGE = "#E69F00"
GREEN = "#009E73"
VERMILION = "#D55E00"
PURPLE = "#CC79A7"
CATEGORICAL = [BLUE, ORANGE, GREEN, VERMILION, PURPLE]

# Semantic roles used repeatedly across figures
COMPATIBLE = BLUE
INCOMPATIBLE = VERMILION
ACCENT = BLUE          # the quantity of interest
CONTROL = PURPLE       # shuffled / negative controls

# Text and furniture inks. Values and labels wear these, never a series colour.
INK = "#1a1a1a"
INK_MUTED = "#5c5c5c"
GRID = "#d8d8d8"
REPLICATE = "#b4b4b4"  # the five seeds, de-emphasised
SURFACE = "#ffffff"

# --------------------------------------------------------------------------- ramps
# Sequential: one hue, light -> dark, lightness monotonic.
SEQ = LinearSegmentedColormap.from_list("ares_seq", ["#f2f7fb", "#cfe0ee", "#9cc3dd", "#5b9bc7", "#2a79ac", "#0072B2", "#004c77"])
# Diverging: two hues, NEUTRAL GREY midpoint (never a hue at the middle).
DIV = LinearSegmentedColormap.from_list("ares_div", ["#8c3b00", "#d59055", "#e8dcd2", "#eeeeee", "#d3dde6", "#5b9bc7", "#00517f"])


def use_paper_style():
    mpl.rcParams.update({
        "figure.dpi": 120,
        "savefig.dpi": 600,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8,
        "axes.titlesize": 8,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "axes.edgecolor": INK_MUTED,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": INK_MUTED,
        "ytick.color": INK_MUTED,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "grid.color": GRID,
        "grid.linewidth": 0.5,
        "legend.frameon": False,
        "lines.linewidth": 1.4,
        "lines.markersize": 3.5,
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "pdf.fonttype": 42,   # editable/embeddable text, not outlines
        "ps.fonttype": 42,
    })


def grid_y(ax, alpha=1.0):
    """Recessive horizontal grid, drawn behind the data."""
    ax.yaxis.grid(True, color=GRID, linewidth=0.5, alpha=alpha)
    ax.set_axisbelow(True)


def grid_x(ax, alpha=1.0):
    ax.xaxis.grid(True, color=GRID, linewidth=0.5, alpha=alpha)
    ax.set_axisbelow(True)


def panel_label(ax, letter, dx=-0.16, dy=1.04):
    ax.text(dx, dy, f"({letter})", transform=ax.transAxes,
            fontsize=9, fontweight="bold", va="bottom", ha="left", color=INK)


def save(fig, name):
    """Write vector PDF (for submission) and 600 dpi PNG (for review)."""
    os.makedirs(OUT_DIR, exist_ok=True)
    pdf = os.path.join(OUT_DIR, f"{name}.pdf")
    png = os.path.join(OUT_DIR, f"{name}.png")
    fig.savefig(pdf)
    fig.savefig(png)
    plt.close(fig)
    print(f"  wrote {os.path.relpath(pdf, PROJECT_ROOT)} and .png")
    return pdf, png
