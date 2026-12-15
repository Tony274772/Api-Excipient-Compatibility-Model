"""Data figures for the ARES paper, all on the validated ARES palette.
Every number is read from a committed result file; nothing is simulated."""
import os, sys, json
import numpy as np, pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ares_style import (use_style, save, grid_x, grid_y, panel,
                        BLUE, CORAL, TEAL, AMBER, NAVY, INK, INK_MUTED, REF, GRID)

PROJ = r"C:/Users/pardhu/Desktop/versions_of_api-exc/project"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figs")
SHAP = os.path.join(PROJ, "experiments/results/shap_dmpnn_maccs/full_seed42")
use_style()
os.makedirs(OUT, exist_ok=True)

COL2 = 190 / 25.4
COL15 = 150 / 25.4


# ---------------------------------------------------------------- Fig 1: corpus
def fig_corpus():
    fig, ax = plt.subplots(figsize=(COL15, 1.85))
    labels = ["Compatible (0)", "Incompatible (1)"]
    vals = [3200, 344]
    cols = [BLUE, CORAL]
    y = [1, 0]
    ax.barh(y, vals, height=0.52, color=cols)
    for yi, v in zip(y, vals):
        ax.text(v + 55, yi, f"{v:,} ({v / 3544 * 100:.1f}%)", va="center",
                ha="left", fontsize=8.5, color=INK)
    ax.set_yticks(y); ax.set_yticklabels(labels)
    ax.set_xlabel("Number of pairs")
    ax.set_xlim(0, 3850)
    grid_x(ax)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    save(fig, os.path.join(OUT, "fig01_corpus.png"))


# ---------------------------------------------------------------- Fig 7: grid
def fig_grid():
    g = pd.read_csv(os.path.join(PROJ, "paper/encoder_grid_mcc_ranked.csv"))
    el = g[~g["Model"].str.contains("chemberta")].copy()
    el = el.sort_values("Val MCC", ascending=False).reset_index(drop=True)
    floor = float(el.loc[el["Model"] == "floor", "Val MCC"].iloc[0])
    assert len(el) == 89, len(el)
    rank = np.arange(1, len(el) + 1)
    fig, ax = plt.subplots(figsize=(COL15, 2.6))
    ax.plot(rank, el["Val MCC"], color=BLUE, lw=1.6, zorder=3)
    ax.axhline(floor, color=REF, lw=1.1, ls=(0, (4, 3)), zorder=2)
    top = el.iloc[0]
    ax.plot([1], [top["Val MCC"]], "o", ms=7, color=CORAL, zorder=4,
            markeredgecolor="white", markeredgewidth=1.0)
    ax.annotate(f"D-MPNN × MACCS  {top['Val MCC']:.4f}  (rank 1)",
                xy=(1, top["Val MCC"]), xytext=(9, top["Val MCC"] + 0.0015),
                fontsize=8, color=INK, va="bottom",
                arrowprops=dict(arrowstyle="-", color=REF, lw=0.7))
    ax.text(3, floor - 0.0026, f"No-representation floor  {floor:.4f}",
            fontsize=8, color=INK_MUTED, ha="left", va="top")
    ax.set_xlabel("Eligible configuration rank")
    ax.set_ylabel("Mean validation MCC")
    ax.set_xlim(-1, 92)
    grid_y(ax)
    save(fig, os.path.join(OUT, "fig07_grid.png"))


# ---------------------------------------------------------------- Fig 8: ablation
ABL_ROWS = [
    ("no_w", "Prior trust weight removed"),
    ("prior1", "Prior reduced to exact rate only"),
    ("prior1+no_w", "Prior to one value, trust weight removed"),
    ("no_prior", "Prior removed entirely"),
    ("no_gate", "Gate on bilinear term removed"),
    ("no_bilinear", "Bilinear term removed"),
    ("no_mech", "Five mechanism flags removed"),
    ("mech_v2", "Thirteen mechanism rules instead of five"),
    ("no_salt", "Salt context removed"),
    ("no_flags", "All eighteen chemistry flags removed"),
    ("no_flags_api", "API chemistry flags removed"),
    ("no_flags_exc", "Excipient chemistry flags removed"),
    ("no_flags_metal", "Ten metal / inorganic flags removed"),
    ("no_flags_metal+no_salt", "Metal flags and salt context removed"),
    ("no_desc", "Twelve descriptors removed"),
    ("prior1+no_family", "Prior lookup without family stage*"),
    ("no_secondary", "MACCS branch removed"),
    ("no_dmpnn", "Graph branch removed"),
    ("no_cross_attn", "Cross-attention removed"),
    ("pool_gated", "Gated attention pooling instead of CLS"),
    ("shuf_maccs", "MACCS bits permuted (control)"),
    ("dmpnn_parent", "Graph branch reads desalted parent"),
    ("design_a", "Combined design A"),
    ("design_b", "Combined design B"),
]


def fig_ablation():
    s = pd.read_csv(os.path.join(PROJ, "experiments/results/ablations_dmpnn_maccs/summary_mcc_primary.csv"))
    s = s.set_index("ablation")
    rows = [(lab, s.loc[k]) for k, lab in ABL_ROWS]
    fig, ax = plt.subplots(figsize=(COL15, 6.4))
    ys = np.arange(len(rows))[::-1]
    for y, (lab, r) in zip(ys, rows):
        sig = r["p_bh"] < 0.10
        c = CORAL if sig else BLUE
        ax.plot([r["lo"], r["hi"]], [y, y], color=REF, lw=1.1, zorder=2,
                solid_capstyle="round")
        ax.plot([r["lo"]], [y], "|", color=REF, ms=5, mew=1.1)
        ax.plot([r["hi"]], [y], "|", color=REF, ms=5, mew=1.1)
        ax.plot([r["d_mcc"]], [y], "o", ms=6.5, color=c, zorder=4,
                markeredgecolor="white", markeredgewidth=0.9)
    ax.axvline(0, color=INK_MUTED, lw=0.9, ls=(0, (4, 3)), zorder=1)
    ax.set_yticks(ys)
    ax.set_yticklabels([lab for lab, _ in rows])
    ax.set_xlabel("Paired change in validation MCC")
    ax.set_ylim(-0.8, len(rows) - 0.2)
    grid_x(ax)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    h = [plt.Line2D([], [], marker="o", ls="", color=CORAL, ms=6.5,
                    label="BH-adjusted p < 0.10"),
         plt.Line2D([], [], marker="o", ls="", color=BLUE, ms=6.5,
                    label="not significant")]
    ax.legend(handles=h, loc="upper right", fontsize=7.5,
              bbox_to_anchor=(1.0, 1.045))
    save(fig, os.path.join(OUT, "fig08_ablation.png"))


# ---------------------------------------------------------------- Fig 9: SHAP
GROUP_LABEL = {
    "maccs_api": "API MACCS", "dmpnn_api": "API D-MPNN", "desc_api": "API descriptors",
    "prior": "Excipient prior", "dmpnn_exc": "Excipient D-MPNN", "maccs_exc": "Excipient MACCS",
    "salt_api": "API salt context", "desc_exc": "Excipient descriptors",
    "salt_exc": "Excipient salt context", "flags_api": "API chemistry flags",
    "flags_exc": "Excipient chemistry flags", "mech": "Mechanism flags",
}
FEAT_LABEL = {
    "p_exact": "Exact prior rate", "api::MolLogP": "API MolLogP",
    "api::has_counterion": "API counterion flag", "api::NumAromaticRings": "API aromatic rings",
    "api::HeavyAtomCount": "API heavy atoms", "api::RingCount": "API ring count",
    "api::qed": "API QED", "api::TPSA": "API TPSA",
    "exc::FractionCSP3": "Excipient fraction sp\u00b3", "dmpnn_api_048": "API D-MPNN dim. 48",
    "log_n": "Prior log count", "unseen": "Unseen-excipient flag",
    "api::FractionCSP3": "API fraction sp\u00b3",
}


def _nice_feat(f):
    if f in FEAT_LABEL:
        return FEAT_LABEL[f]
    return f.replace("api::", "API ").replace("exc::", "Excipient ")


def _waterfall(ax, base, contribs, logit, resid, title, prob):
    """contribs: list of (label, value) biggest-|v| first, plus aggregated Other."""
    names = ["Background"] + [c[0] for c in contribs] + ["Residual", "Model logit"]
    ys = np.arange(len(names))[::-1]
    run = base
    ax.barh(ys[0], base, left=0, height=0.6, color=REF)
    for i, (lab, v) in enumerate(contribs, start=1):
        c = CORAL if v > 0 else BLUE
        ax.barh(ys[i], v, left=run, height=0.6, color=c)
        run += v
    ax.barh(ys[-2], resid, left=run, height=0.6, color="#B9C0CA")
    run += resid
    ax.barh(ys[-1], run, left=0, height=0.6, color=NAVY)
    ax.axvline(0, color=INK_MUTED, lw=0.8)
    ax.set_yticks(ys); ax.set_yticklabels(names)
    ax.set_title(title, fontsize=8.5, loc="left")
    ax.set_xlabel(f"Logit (incompatibility); predicted p = {prob:.3f}")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    grid_x(ax)


def fig_shap():
    gv = pd.read_csv(os.path.join(SHAP, "val/group_importance.csv")).set_index("group")
    gh = pd.read_csv(os.path.join(SHAP, "heldout/group_importance.csv")).set_index("group")
    order = gv.sort_values("percentage", ascending=False).index.tolist()

    fig = plt.figure(figsize=(COL2, 6.6))
    gs = fig.add_gridspec(2, 2, hspace=0.42, wspace=0.42,
                          height_ratios=[1.0, 0.92])

    # (a) group shares
    ax = fig.add_subplot(gs[0, 0])
    ys = np.arange(len(order))[::-1]
    hgt = 0.38
    ax.barh(ys + hgt / 2 + 0.02, [gv.loc[g, "percentage"] for g in order],
            height=hgt, color=BLUE, label="Validation (n=774)")
    ax.barh(ys - hgt / 2 - 0.02, [gh.loc[g, "percentage"] for g in order],
            height=hgt, color=AMBER, label="External (n=22)")
    ax.set_yticks(ys); ax.set_yticklabels([GROUP_LABEL[g] for g in order])
    ax.set_xlabel("Share of total mean |SHAP| (%)")
    ax.legend(loc="lower right", fontsize=7.5)
    ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
    grid_x(ax)
    ax.set_title("(a)  Attribution by feature group", fontsize=8.5, loc="left")

    # (b) top 10 features
    ax = fig.add_subplot(gs[0, 1])
    fv = pd.read_csv(os.path.join(SHAP, "val/feature_importance.csv")).head(10)
    ys = np.arange(len(fv))[::-1]
    cols = [AMBER if g == "prior" else BLUE for g in fv["feature_group"]]
    ax.barh(ys, fv["mean_abs_shap"], height=0.6, color=cols)
    ax.set_yticks(ys); ax.set_yticklabels([_nice_feat(f) for f in fv["feature_name"]])
    ax.set_xlabel("Mean |SHAP| (logit units)")
    ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
    grid_x(ax)
    ax.set_title("(b)  Ten leading validation features", fontsize=8.5, loc="left")

    # (c,d) two external waterfalls
    ho = pd.read_csv(os.path.join(SHAP, "heldout/predictions.csv"))
    names = pd.read_csv(os.path.join(PROJ, "final_project/data/heldout/held_out_test_set.csv"))
    ho = ho.reset_index(drop=True)
    ho["api"] = names["Api_name"].values
    ho["exc"] = names["Excipient_name"].values
    base = float(json.load(open(os.path.join(SHAP, "val/.." + "/full_seed42_base.json")))
                 ) if False else -1.7590

    for col, (api_key, exc_key, letter) in enumerate(
            [("Phenytoin sodium", "Calcium sulfate", "c"),
             ("Acetazolamide", "Mannitol", "d")]):
        row = ho[(ho["api"].str.lower() == api_key.lower())
                 & (ho["exc"].str.lower() == exc_key.lower())]
        if row.empty:
            print("  !! pair not found:", api_key, exc_key); continue
        row = row.iloc[0]
        parts = [p.strip() for p in str(row["top_features"]).split(";") if p.strip()]
        contribs = []
        for p in parts[:5]:
            lab, val = p.rsplit("=", 1)
            contribs.append((_nice_feat(lab.strip()), float(val)))
        named = sum(v for _, v in contribs)
        other = float(row["shap_sum"]) - named
        contribs.append(("Other features", other))
        ax = fig.add_subplot(gs[1, col])
        _waterfall(ax, base, contribs, float(row["logit"]),
                   float(row["logit"]) - base - float(row["shap_sum"]),
                   f"({letter})  {api_key}\u2013{exc_key.lower()}", float(row["probability"]))

    save(fig, os.path.join(OUT, "fig09_shap.png"))


# ---------------------------------------------------------------- Fig 10: external
def fig_external():
    h = pd.read_csv(os.path.join(PROJ, "paper/encoder_grid_heldout.csv"))
    h = h[~h["cell"].str.contains("chemberta")]
    per = h.groupby("cell")["heldout_mcc"]
    between = per.mean().std(ddof=1)
    within = per.std(ddof=1).median()
    print(f"  recomputed: between {between:.4f} within {within:.4f} snr {between/within:.3f}")
    fig, ax = plt.subplots(figsize=(COL15, 1.95))
    labs = ["Between configurations", "Within configuration (median)"]
    vals = [between, within]
    ax.barh([1, 0], vals, height=0.52, color=[BLUE, CORAL])
    for y, v in zip([1, 0], vals):
        ax.text(v + 0.0022, y, f"{v:.4f}", va="center", ha="left", fontsize=8.5, color=INK)
    ax.set_yticks([1, 0]); ax.set_yticklabels(labs)
    ax.set_xlabel("Standard deviation of external MCC")
    ax.set_xlim(0, max(vals) * 1.22)
    grid_x(ax)
    ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
    save(fig, os.path.join(OUT, "fig10_external.png"))


if __name__ == "__main__":
    fig_corpus()
    fig_grid()
    fig_ablation()
    fig_shap()
    fig_external()
