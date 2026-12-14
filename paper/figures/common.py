"""Data loaders for the ARES paper figures.

Every figure reads from this project's own result files. Nothing here simulates,
jitters or interpolates data: a panel whose inputs are missing is reported as
missing rather than drawn from summary statistics.
"""

import glob
import json
import os

import numpy as np
import pandas as pd

from style import PROJECT_ROOT

# --------------------------------------------------------------------------- roots
RAW_CORPUS = os.path.join(PROJECT_ROOT, "data", "start_dataset.csv")
SPLIT_DIR = os.path.join(PROJECT_ROOT, "final_project", "data", "splits", "api_cluster")
ABL_ROOT = os.path.join(PROJECT_ROOT, "experiments", "results", "ablations_dmpnn_maccs")
ABL_RUNS = os.path.join(ABL_ROOT, "runs")
ABL_SEALED = os.path.join(ABL_ROOT, "_heldout_sealed")
ABL_CKPT = os.path.join(PROJECT_ROOT, "checkpoints", "ablations_dmpnn_maccs")
GRID_ROOT = os.path.join(PROJECT_ROOT, "experiments", "results", "encoder_grid")
PAPER = os.path.join(PROJECT_ROOT, "paper")
SEEDS = [42, 43, 44, 45, 46]


# --------------------------------------------------------------------------- corpus
def raw_corpus() -> pd.DataFrame:
    """The 3,544 published pairs, as used throughout the paper."""
    df = pd.read_csv(RAW_CORPUS)
    return df.rename(columns={"Outcome1": "label"})


def split(which: str) -> pd.DataFrame:
    df = pd.read_csv(os.path.join(SPLIT_DIR, f"{which}.csv"))
    return df.rename(columns={"Outcome1": "label"})


def molecule_table() -> pd.DataFrame:
    """The curation audit's per-molecule table for the raw corpus: 869 molecules
    (533 drugs + 336 excipients) with name, formula, row count, incompatible count,
    molecular weight and structural flags."""
    p = os.path.join(PROJECT_ROOT, "final_project", "data", "curation", "audit",
                     "molecule_table.csv")
    df = pd.read_csv(p)
    df["inc_frac"] = df["incompatible"] / df["rows"]
    return df


_MW_CACHE = {}


def mol_weight(smiles_series) -> np.ndarray:
    """Exact molecular weight per SMILES via RDKit. NaN where RDKit cannot parse."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors
    RDLogger.DisableLog("rdApp.*")
    out = []
    for s in smiles_series:
        s = str(s)
        if s not in _MW_CACHE:
            m = Chem.MolFromSmiles(s) if s and s != "nan" else None
            _MW_CACHE[s] = Descriptors.MolWt(m) if m is not None else np.nan
        out.append(_MW_CACHE[s])
    return np.asarray(out, dtype=float)


# --------------------------------------------------------------------------- ablation study
def ablation_summary() -> pd.DataFrame:
    return pd.read_csv(os.path.join(ABL_ROOT, "summary.csv"))


def ablation_val_preds(ablation="full", seeds=SEEDS) -> dict:
    """{seed: DataFrame} of per-pair validation predictions."""
    out = {}
    for s in seeds:
        p = os.path.join(ABL_RUNS, f"{ablation}_seed{s}", "predictions_val.csv")
        if os.path.exists(p):
            out[s] = pd.read_csv(p)
    return out


def ablation_heldout_preds(ablation="full", seeds=SEEDS) -> dict:
    out = {}
    for s in seeds:
        p = os.path.join(ABL_SEALED, f"{ablation}_seed{s}", "predictions_heldout.csv")
        if os.path.exists(p):
            out[s] = pd.read_csv(p)
    return out


def training_history(ablation="full", seeds=SEEDS) -> dict:
    out = {}
    for s in seeds:
        p = os.path.join(ABL_RUNS, f"{ablation}_seed{s}", "training_history.json")
        if os.path.exists(p):
            with open(p) as f:
                out[s] = json.load(f)
    return out


def have_checkpoints(ablation="full") -> bool:
    """True only if the REAL trained weights are present (not the 1-epoch smoke run)."""
    return bool(glob.glob(os.path.join(ABL_CKPT, f"{ablation}_seed*", "best_model.pt")))


# --------------------------------------------------------------------------- encoder grid
def grid_per_seed() -> pd.DataFrame:
    """110 cells x 5 seeds of validation metrics, straight from the grid runs."""
    import sys
    if PROJECT_ROOT not in sys.path:
        sys.path.insert(0, PROJECT_ROOT)
    from experiments.encoder_comparison.collect_grid import load_results
    return load_results()


def grid_cell_means() -> pd.DataFrame:
    df = grid_per_seed()
    pr = df.pivot_table(index="cell", columns="seed", values="val_pr_auc").dropna()
    mcc = df.pivot_table(index="cell", columns="seed", values="val_mcc").loc[pr.index]
    out = pd.DataFrame({
        "pr": pr.mean(1), "pr_sd": pr.std(1),
        "mcc": mcc.mean(1), "mcc_sd": mcc.std(1),
        "params": df.groupby("cell").params_trainable.first(),
        "primary": df.groupby("cell").primary.first(),
        "secondary": df.groupby("cell").secondary.first(),
        "block": df.groupby("cell").block.first(),
    })
    return out.sort_values("pr", ascending=False)


def grid_heldout() -> pd.DataFrame:
    return pd.read_csv(os.path.join(PAPER, "encoder_grid_heldout.csv"))


# --------------------------------------------------------------------------- metrics
def pr_curve(y, p):
    from sklearn.metrics import precision_recall_curve, average_precision_score
    pre, rec, _ = precision_recall_curve(y, p)
    return rec, pre, average_precision_score(y, p)


def roc_curve_(y, p):
    from sklearn.metrics import roc_curve, roc_auc_score
    fpr, tpr, _ = roc_curve(y, p)
    return fpr, tpr, roc_auc_score(y, p)


# --------------------------------------------------------------------------- structure-free baselines
def _loo_rate(df: pd.DataFrame, key: str) -> np.ndarray:
    """Leave-one-out incompatible rate of each row's drug (or excipient).

    For row i belonging to group g: (positives(g) - label_i) / (size(g) - 1).
    A singleton group falls back to the global rate. This is the Section 4.1
    construction: it reads NO structure, only which molecule the row is about.
    """
    tot = df.groupby(key).label.transform("sum").values
    n = df.groupby(key).label.transform("size").values
    y = df.label.values
    with np.errstate(invalid="ignore", divide="ignore"):
        r = (tot - y) / (n - 1)
    return np.where(n > 1, r, df.label.mean())


def structure_free_baselines(scope: str = "corpus") -> dict:
    """The Section 4.1 baselines that read NO molecular structure.

    scope="corpus" reproduces Table 2: leave-one-out over all 3,544 published
    pairs. It must be leave-one-out rather than train->validation, because the
    api_cluster split is drug-cluster disjoint - no validation drug occurs in
    train at all, so a train-fitted drug baseline is constant and scores exactly
    0.500 by construction.

    scope="val" restricts the same quantities to the api_cluster validation rows,
    for the panels that sit beside the model's own validation curve.

    Returns {name: (y_true, score)}.
    """
    df = raw_corpus() if scope == "corpus" else split("val")
    y = df.label.values
    out = {}
    out["Drug identity (LOO rate)"] = (y, _loo_rate(df, "API_CID"))
    out["Excipient identity (LOO rate)"] = (y, _loo_rate(df, "Excipient_CID"))
    # Fewer rows -> more likely incompatible, so the discriminating direction is
    # low, exactly as for molecular weight. Verified: negating reproduces the
    # 0.819 of Table 2 (the unnegated value is 0.181).
    out["Rows per drug (few)"] = (y, -df.groupby("API_CID").label
                                  .transform("size").values.astype(float))
    mw = mol_weight(df.API_Smiles)
    keep = ~np.isnan(mw)
    # Incompatible drugs are the LIGHTER ones here, so the discriminating
    # direction is low MW; negating keeps the reported AUC above 0.5 and the
    # curve comparable with the others.
    out["Drug molecular weight (low)"] = (y[keep], -mw[keep])
    return out
