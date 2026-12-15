"""ARES architecture figure (v7) - drawn to match the trained checkpoint.

Every box and dimension below was read off
checkpoints/ablations_dmpnn_maccs/full_seed42/best_model.pt
(1,366,011 trainable parameters; the CheMeleon backbone is frozen and is not
stored in the checkpoint):

  projection      2048 -> 256 -> 128   Linear+LN+GELU+Dropout, Linear+LN+GELU
  cross-attention 8 heads, d = 128, per-stream residual + LayerNorm
  pooling         CLS position only (no gated-attention pooling in this config)
  tower fusion    128 (CLS) + 32 (MACCS) + 24 (desc) + 16 (flags) + 8 (salt)
                  = 208 -> 96, Linear+LN+GELU
  MACCS block     167 -> 32   Linear+LN+GELU+Dropout
  desc block      12  -> 24   Linear+LN+GELU
  flag block      18  -> 16   Linear+GELU
  salt context    8 raw values, no projection
  bilinear        U, V : 16 x 96, bias-free
  gate            5 prior + 18 API flags + 18 excipient flags + 5 mechanism
                  = 46 -> 32 -> 16, sigmoid
  pair vector     96+96+96+96+16+5+5 = 410 -> 128 -> 48 -> 1
                  (Linear+GELU+Dropout twice, then Linear)
  trust weight    5 -> 8 -> 1, GELU then sigmoid
  output          z = r + w * logit(p_exact) + b ;  P = sigmoid(z)

Writes fig2_architecture_v7.svg and, with headless Chrome, fig2_architecture_v7.png.
"""
import os
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
SVG = os.path.join(HERE, "fig2_architecture_v7.svg")
PNG = os.path.join(HERE, "fig2_architecture_v7.png")

W, H = 1960, 1470

SKY, SKY_E = "#DCEBFA", "#5F9FD8"
MINT, MINT_E = "#D9F0E6", "#3FA37F"
LAV, LAV_E = "#E7DFF7", "#8F72C9"
PINK, PINK_E = "#FADEE4", "#DE7D96"
BUTTER, BUTTER_E = "#FDF2D2", "#C9A32B"
PEACH, PEACH_E = "#FBDCC6", "#E2925F"
GREY_E = "#A9B3BF"
INK, SOFT, LINE = "#23272E", "#5E6672", "#3A3A3A"

out = []
add = out.append


def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def box(x, y, w, h, fill="#FFFFFF", stroke=GREY_E, r=10, sw=1.3, dash=None):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" ry="{r}" '
        f'fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{d}/>')


def text(x, y, s, size=15, weight="normal", fill=INK, anchor="middle", style=""):
    st = f' font-style="{style}"' if style else ""
    add(f'<text x="{x}" y="{y}" font-family="Arial, Helvetica, sans-serif" '
        f'font-size="{size}" font-weight="{weight}" fill="{fill}" '
        f'text-anchor="{anchor}"{st}>{esc(s)}</text>')


def stack(x, y, w, h, lines, fill="#FFFFFF", stroke=GREY_E, r=10, sw=1.3,
          sizes=None, weights=None, gap=17):
    box(x, y, w, h, fill, stroke, r, sw)
    sizes = sizes or [14.5] * len(lines)
    weights = weights or (["bold"] + ["normal"] * (len(lines) - 1))
    yy = y + h / 2 - gap * (len(lines) - 1) / 2 + sizes[0] * 0.35
    for i, ln in enumerate(lines):
        text(x + w / 2, yy, ln, sizes[i], weights[i],
             INK if weights[i] == "bold" else SOFT)
        yy += gap


def path(d, stroke=LINE, sw=1.7, arrow=True, dash=None):
    a = ' marker-end="url(#ar)"' if arrow else ""
    ds = f' stroke-dasharray="{dash}"' if dash else ""
    add(f'<path d="{d}" fill="none" stroke="{stroke}" stroke-width="{sw}" '
        f'stroke-linejoin="round" stroke-linecap="round"{a}{ds}/>')


def harr(x1, y, x2, **kw):
    path(f"M {x1} {y} L {x2} {y}", **kw)


add(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
    f'viewBox="0 0 {W} {H}">')
add('<defs><marker id="ar" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7.5" '
    f'markerHeight="7.5" orient="auto-start-reverse">'
    f'<path d="M 0 0 L 10 5 L 0 10 z" fill="{LINE}"/></marker></defs>')
add(f'<rect width="{W}" height="{H}" fill="white"/>')


# ================================================================= towers ===
def tower(y0, title, mol_lines, fill, edge):
    box(250, y0, 900, 320, "none", edge, r=14, sw=1.5, dash="7 6")
    text(272, y0 + 24, title, 14.5, "bold", edge, anchor="start")

    stack(40, y0 + 50, 186, 100, mol_lines + ["SMILES input"], fill, edge,
          sizes=[16, 16, 12.5], weights=["bold", "bold", "normal"], gap=23)
    harr(226, y0 + 100, 300)

    stack(300, y0 + 30, 222, 48, ["Frozen D-MPNN  (CheMeleon)"], fill, edge,
          sizes=[14])
    path(f"M 411 {y0 + 78} L 411 {y0 + 94}")
    stack(300, y0 + 94, 222, 54, ["Atom-level graph states", "2,048 per atom"],
          "#FFFFFF", GREY_E, sizes=[14, 12], gap=16)
    harr(522, y0 + 121, 556)
    stack(556, y0 + 90, 186, 62,
          ["Projection", "2,048 \u2192 256 \u2192 128", "Linear + LN + GELU"],
          LAV, LAV_E, sizes=[14, 12.5, 11], gap=15)
    harr(742, y0 + 121, 776)

    text(846, y0 + 103, "[CLS] + atom tokens", 12, "normal", SOFT)
    add(f'<rect x="776" y="{y0 + 112}" width="28" height="18" rx="3" fill="{LAV}" '
        f'stroke="{LAV_E}" stroke-width="1.2"/>')
    text(790, y0 + 125, "CLS", 9, "bold", LAV_E)
    for i in range(4):
        add(f'<rect x="{810 + i * 21}" y="{y0 + 112}" width="17" height="18" rx="3" '
            f'fill="{fill}" stroke="{edge}" stroke-width="1.1"/>')
    text(906, y0 + 126, "\u00b7\u00b7\u00b7", 15, "normal", SOFT)
    harr(922, y0 + 121, 1150, arrow=False)

    rows = [("MACCS keys", "167 structural keys", "32", "Linear + LN + GELU"),
            ("Physicochemical descriptors", "12 RDKit values", "24", "Linear + LN + GELU"),
            ("Chemistry flags", "18 binary SMARTS", "16", "Linear + GELU"),
            ("Salt context", "8 counts and charges", "8", "no projection")]
    mids = []
    for i, (t1, t2, dim, how) in enumerate(rows):
        ry = y0 + 168 + i * 37
        mids.append(ry + 15)
        box(300, ry, 492, 30, "#FFFFFF", GREY_E, r=8, sw=1.1)
        text(312, ry + 20, t1, 13, "bold", INK, anchor="start")
        text(312 + 7.0 * len(t1) + 12, ry + 20, t2, 11, "normal", SOFT, anchor="start")
        box(612, ry + 5, 52, 20, fill, edge, r=6, sw=1.1)
        text(638, ry + 19, "\u2192 " + dim, 11.5, "bold", edge)
        text(676, ry + 20, how, 10, "normal", SOFT, anchor="start")
    path(f"M 792 {mids[0]} L 818 {mids[0]} L 818 {mids[3]} L 792 {mids[3]}",
         arrow=False, sw=1.5)
    for m in mids[1:3]:
        harr(792, m, 818, arrow=False, sw=1.5)
    bundle_y = (mids[0] + mids[3]) / 2
    harr(818, bundle_y, 1150, arrow=False)
    return dict(tok_y=y0 + 121, bundle_y=bundle_y)


A = tower(30, "API molecular encoder  (tower A)", ["API molecule", "(drug)"], SKY, SKY_E)
E = tower(380, "Excipient molecular encoder  (tower B)", ["Excipient", "molecule"],
          MINT, MINT_E)


# ======================================================= cross-attention ====
CX, CY, CW, CH = 1190, 250, 340, 220
box(CX, CY, CW, CH, "#F7F3FD", LAV_E, r=14, sw=1.6)
text(CX + CW / 2, CY + 30, "Bidirectional cross-attention", 15.5, "bold", INK)
text(CX + CW / 2, CY + 49, "atom level  \u00b7  8 heads  \u00b7  d = 128", 12, "normal", SOFT)
stack(CX + 20, CY + 62, 300, 40,
      ["API queries  \u2190  excipient keys, values"], SKY, SKY_E, sizes=[12.5])
stack(CX + 20, CY + 108, 300, 40,
      ["Excipient queries  \u2190  API keys, values"], MINT, MINT_E, sizes=[12.5])
stack(CX + 20, CY + 154, 300, 48,
      ["Residual + LayerNorm, each stream", "CLS position taken as the pooled vector \u00b7 128"],
      LAV, LAV_E, sizes=[12.5, 11], gap=15)
path(f"M {CX + 170} {CY + 148} L {CX + 170} {CY + 154}")

path(f"M 1150 {A['tok_y']} L 1250 {A['tok_y']} L 1250 {CY}")
path(f"M 1150 {E['tok_y']} L 1250 {E['tok_y']} L 1250 {CY + CH}")


# =========================================================== tower fusion ===
def fusion(y, fill, edge, hlab):
    stack(1560, y, 262, 112,
          ["Tower fusion", "128 (CLS) + 32 + 24 + 16 + 8", "= 208  \u2192  96",
           "Linear + LN + GELU"], fill, edge, sizes=[15, 12.5, 13, 11], gap=19)
    harr(1822, y + 56, 1850)
    box(1850, y + 30, 58, 52, fill, edge, r=9, sw=1.4)
    text(1879, y + 63, hlab, 17, "bold", INK)
    return y + 56


ya = fusion(150, SKY, SKY_E, "h\u1d00")
ye = fusion(460, MINT, MINT_E, "h\u1d07")

path(f"M {CX + CW - 20} {CY + 174} L 1600 {CY + 174} L 1600 262")
path(f"M {CX + CW - 20} {CY + 192} L 1618 {CY + 192} L 1618 460")
path(f"M 1150 {A['bundle_y']} L 1178 {A['bundle_y']} L 1178 104 L 1690 104 L 1690 150")
path(f"M 1150 {E['bundle_y']} L 1178 {E['bundle_y']} L 1178 660 L 1690 660 L 1690 572")
text(1664, 88, "MACCS, descriptors, flags and salt context join the pooled "
                "graph vector in the fusion layer", 11, "normal", SOFT, anchor="end")


# ================================================================== head ====
HX, HY, HW, HH = 60, 790, 1850, 410
box(HX, HY, HW, HH, "#FDF5F7", PINK_E, r=16, sw=1.7)
text(HX + 26, HY + 30, "Prior-gated bilinear interaction head", 16, "bold", INK,
     anchor="start")
text(HX + 26, HY + 50, "read right to left", 11.5, "normal", SOFT, anchor="start")

# h_A, h_E bus into the head
path(f"M 1908 {ya} L 1936 {ya} L 1936 756 L 1780 756 L 1780 845", arrow=True)
path(f"M 1908 {ye} L 1936 {ye}", arrow=False)
text(1770, 748, "h\u1d00, h\u1d07  \u00b7  96 each", 12, "bold", SOFT, anchor="end")

pair = [("h\u1d00 \u2016 h\u1d07", "192", 845), ("h\u1d00 \u2299 h\u1d07", "96", 893),
        ("| h\u1d00 \u2212 h\u1d07 |", "96", 941)]
for lab, dim, py in pair:
    box(1660, py, 230, 40, BUTTER, BUTTER_E, r=8, sw=1.2)
    text(1748, py + 26, lab, 14.5, "bold", INK)
    text(1858, py + 26, dim, 13, "bold", BUTTER_E)
    harr(1660, py + 20, 1300)

stack(1660, 995, 230, 62, ["(U h\u1d00) \u2299 (V h\u1d07)", "U, V : 16 \u00d7 96, bias-free"],
      LAV, LAV_E, sizes=[14, 11], gap=17)
harr(1660, 1026, 1620)
stack(1420, 995, 200, 62, ["gate \u2299 bilinear", "\u2192 16"], LAV, LAV_E,
      sizes=[14, 12.5], gap=17)
harr(1420, 1026, 1300)

box(1340, 1072, 280, 112, BUTTER, BUTTER_E, r=9, sw=1.3)
text(1480, 1093, "Gate MLP   46 \u2192 32 \u2192 16,  \u03c3", 13.5, "bold", INK)
for i, (n, lab) in enumerate([("5", "excipient prior vector"),
                              ("18", "API chemistry flags"),
                              ("18", "excipient chemistry flags"),
                              ("5", "mechanism flags")]):
    gy = 1104 + i * 19
    box(1356, gy, 30, 16, "#FFFFFF", BUTTER_E, r=4, sw=1)
    text(1371, 1116.5 + i * 19, n, 10.5, "bold", BUTTER_E)
    text(1394, 1116.5 + i * 19, lab, 11.5, "normal", SOFT, anchor="start")
path("M 1520 1072 L 1520 1057")

box(1080, 845, 220, 300, "#FFFFFF", PINK_E, r=10, sw=1.4)
text(1190, 872, "Pair vector", 15, "bold", INK)
text(1190, 891, "410 values", 12, "normal", SOFT)
for i, (n, lab, fc, ec) in enumerate(
        [("96 + 96", "h\u1d00 \u2016 h\u1d07", BUTTER, BUTTER_E),
         ("96", "h\u1d00 \u2299 h\u1d07", BUTTER, BUTTER_E),
         ("96", "| h\u1d00 \u2212 h\u1d07 |", BUTTER, BUTTER_E),
         ("16", "gated bilinear", LAV, LAV_E),
         ("5", "excipient prior vector", PEACH, PEACH_E),
         ("5", "mechanism flags", PEACH, PEACH_E)]):
    py = 906 + i * 33
    box(1096, py, 54, 22, fc, ec, r=5, sw=1)
    text(1123, py + 16, n, 11, "bold", ec)
    text(1160, py + 16, lab, 11.5, "normal", SOFT, anchor="start")
harr(1080, 995, 1040)

box(800, 880, 240, 150, LAV, LAV_E, r=10, sw=1.3)
text(920, 906, "MLP   410 \u2192 128 \u2192 48 \u2192 1", 14, "bold", INK)
for i, ln in enumerate(["Linear + GELU + Dropout", "Linear + GELU + Dropout", "Linear"]):
    box(816, 918 + i * 34, 208, 28, "#FFFFFF", LAV_E, r=6, sw=1)
    text(920, 937 + i * 34, ln, 12, "normal", SOFT)
harr(800, 995, 752)
text(735, 990, "r", 20, "bold", INK, style="italic")
text(735, 1012, "pair term", 11, "normal", SOFT)


# ============================================================ prior row =====
PY = 1250
stack(60, PY, 210, 96,
      ["Excipient prior", "5 values: exact, delta,", "family, log n, unseen"],
      PEACH, PEACH_E, sizes=[14.5, 11.5, 11.5], gap=18)
path(f"M 165 {PY} L 165 1200", dash="5 5", arrow=True)
text(282, PY + 20, "the same five values also enter", 11, "normal", SOFT, anchor="start")
text(282, PY + 35, "the gate and the pair vector", 11, "normal", SOFT, anchor="start")

stack(560, PY - 14, 200, 58, ["Trust MLP  5 \u2192 8 \u2192 1", "GELU, then \u03c3"],
      PEACH, PEACH_E, sizes=[13.5, 11.5], gap=16)
stack(560, PY + 54, 200, 48, ["logit( p_exact )"], "#FFFFFF", PEACH_E, sizes=[13.5])
path(f"M 270 {PY + 48} L 520 {PY + 48} L 520 {PY + 15} L 560 {PY + 15}")
path(f"M 520 {PY + 48} L 520 {PY + 78} L 560 {PY + 78}")

text(786, PY + 10, "w", 17, "bold", INK, style="italic")
harr(760, PY + 15, 812)
harr(760, PY + 78, 812)
stack(812, PY + 16, 196, 56, ["w \u00b7 logit( p_exact )"], PEACH, PEACH_E, sizes=[14])

SX, SY = 1086, PY + 44
add(f'<circle cx="{SX}" cy="{SY}" r="21" fill="#FFFFFF" stroke="{LINE}" stroke-width="1.7"/>')
text(SX, SY + 8, "+", 23, "bold", INK)
harr(1008, SY, SX - 21)
path(f"M 735 1020 L 735 1210 L {SX} 1210 L {SX} {SY - 21}")
box(SX - 23, SY + 58, 46, 36, BUTTER, BUTTER_E, r=8, sw=1.2)
text(SX, SY + 83, "b", 16, "bold", INK)
path(f"M {SX} {SY + 58} L {SX} {SY + 21}")
text(SX + 32, SY + 82, "learned bias", 11, "normal", SOFT, anchor="start")

harr(SX + 21, SY, SX + 74)
text(SX + 47, SY - 11, "z", 15, "bold", INK, style="italic")
stack(SX + 74, SY - 28, 124, 56, ["Sigmoid"], LAV, LAV_E, sizes=[14.5])
harr(SX + 198, SY, SX + 240)
stack(SX + 240, SY - 32, 210, 64, ["P(incompatible)"], PINK, PINK_E, sizes=[15.5])

path(f"M {SX + 300} {SY + 32} L {SX + 300} {SY + 62} L {SX + 258} {SY + 62} "
     f"L {SX + 258} {SY + 86}")
path(f"M {SX + 390} {SY + 32} L {SX + 390} {SY + 62} L {SX + 432} {SY + 62} "
     f"L {SX + 432} {SY + 86}")
stack(SX + 186, SY + 86, 144, 46, ["Compatible"], MINT, MINT_E, sizes=[14])
stack(SX + 360, SY + 86, 144, 46, ["Incompatible"], PINK, PINK_E, sizes=[14])

text(1700, SY - 14, "z  =  r  +  w \u00b7 logit( p )  +  b", 17, "bold", INK)
text(1700, SY + 14, "the prior enters the score directly, with a learned trust weight",
     11.5, "normal", SOFT)

add("</svg>")

with open(SVG, "w", encoding="utf-8") as fh:
    fh.write("\n".join(out))
print("wrote", SVG)

for exe in [r"C:\Program Files\Google\Chrome\Application\chrome.exe",
            r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"]:
    if os.path.exists(exe):
        subprocess.run([exe, "--headless", "--disable-gpu", "--hide-scrollbars",
                        f"--screenshot={PNG}", f"--window-size={W},{H}",
                        "--force-device-scale-factor=2",
                        "--default-background-color=FFFFFFFF",
                        "file:///" + SVG.replace("\\", "/")],
                       check=False, capture_output=True, timeout=180)
        if os.path.exists(PNG):
            print("wrote", PNG)
        break
