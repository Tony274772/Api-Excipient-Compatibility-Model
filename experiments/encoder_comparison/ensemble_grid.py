"""Build 5-seed probability ensembles for all 110 cells of the encoder selection grid.

Reads the 101 pair/control cells from `experiments/results/encoder_grid/` and the 9
single-representation `none`-column cells from `experiments/results/encoder_comparison/`.
Averages predicted probabilities across seeds 42-46, tunes the ensemble threshold on
validation mean probabilities (`best MCC with TNR >= 0.97`), evaluates validation and
held-out metrics, and writes:

    experiments/results/encoder_grid/multi_seed/<cell>_5seeds/
        val_metrics.json  heldout_metrics.json  predictions_val.csv
        predictions_heldout.csv  metrics_per_seed.csv  summary.txt
    experiments/results/encoder_grid/multi_seed/
        ensemble_summary_mcc_primary.csv
        ensemble_summary_mcc_primary.md
        ensemble_heldout_predictions_matrix.csv

Usage:
    python -m experiments.encoder_comparison.ensemble_grid
"""

import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.config import Config  # noqa: E402
from src.evaluate import compute_metrics, tune_threshold  # noqa: E402

SEEDS = [42, 43, 44, 45, 46]
GRID_ROOT = os.path.join(PROJECT_ROOT, "experiments", "results", "encoder_grid")
NONE_ROOT = os.path.join(PROJECT_ROOT, "experiments", "results", "encoder_comparison")
MULTI_ROOT = os.path.join(GRID_ROOT, "multi_seed")
METRIC_KEYS = ["correct", "n", "pr_auc", "roc_auc", "mcc", "f1", "precision", "recall",
               "accuracy", "tnr", "tp", "tn", "fp", "fn"]


def _metric_suite(probs: np.ndarray, labels: np.ndarray, threshold: float) -> dict:
    m = compute_metrics(probs, labels, threshold)
    labels_int = labels.astype(int)
    m["roc_auc"] = float(roc_auc_score(labels_int, probs)) if len(set(labels_int)) > 1 else float("nan")
    cm = m["confusion_matrix"]
    tn, fp, fn, tp = int(cm[0][0]), int(cm[0][1]), int(cm[1][0]), int(cm[1][1])
    m["tn"], m["fp"], m["fn"], m["tp"] = tn, fp, fn, tp
    m["tnr"] = float(tn / (tn + fp)) if (tn + fp) > 0 else float("nan")
    m["n"] = int(len(labels_int))
    m["correct"] = int(tp + tn)
    m["threshold"] = float(threshold)
    return m


def _discover_cells() -> list[tuple[str, str, str]]:
    """Return sorted [(cell_name, val_root, source_tag), ...] for all 110 grid cells."""
    items = []
    for c in sorted(set(os.path.basename(p).rsplit("_seed", 1)[0]
                        for p in glob.glob(os.path.join(NONE_ROOT, "*_seed42")))):
        items.append((c, NONE_ROOT, "none"))
    for c in sorted(set(os.path.basename(p).rsplit("_seed", 1)[0]
                        for p in glob.glob(os.path.join(GRID_ROOT, "*_seed42")))):
        items.append((c, GRID_ROOT, "grid"))
    return items


def _load_split(root: str, cell: str, seeds: list[int], split: str) -> pd.DataFrame:
    base_dir = root if split == "val" else os.path.join(root, "_heldout_sealed")
    fname = f"predictions_{split}.csv"
    base = None
    for s in seeds:
        path = os.path.join(base_dir, f"{cell}_seed{s}", fname)
        df = pd.read_csv(path)
        p_col = "probability" if "probability" in df.columns else "prob"
        if base is None:
            id_cols = [c for c in ["Api_name", "Excipient_name", "API_CID", "Excipient_CID", "label"]
                       if c in df.columns]
            base = df[id_cols].copy()
        if len(df) != len(base) or not (df["label"].values == base["label"].values).all():
            raise RuntimeError(f"Row/label mismatch in {cell} seed {s} ({split})")
        base[f"prob_seed{s}"] = df[p_col].values
        base[f"pred_seed{s}"] = df["prediction"].values
    probs = base[[f"prob_seed{s}" for s in seeds]].values
    base["prob_mean"] = probs.mean(axis=1)
    base["prob_sd"] = probs.std(axis=1, ddof=1)
    base["votes_incompatible"] = base[[f"pred_seed{s}" for s in seeds]].sum(axis=1)
    return base


def build_all(seeds: list[int] = None) -> pd.DataFrame:
    seeds = list(seeds or SEEDS)
    cfg = Config()
    cells = _discover_cells()
    os.makedirs(MULTI_ROOT, exist_ok=True)

    summary_rows = []
    ho_matrix = None

    for cell, root, source in cells:
        val_tbl = _load_split(root, cell, seeds, "val")
        ho_tbl = _load_split(root, cell, seeds, "heldout")

        ens_thr, _ = tune_threshold(val_tbl["prob_mean"].values, val_tbl["label"].values,
                                    cfg.threshold_step, tnr_floor=cfg.pgb_tnr_floor)
        ens_thr = float(ens_thr)

        for tbl in (val_tbl, ho_tbl):
            tbl["pred_ensemble"] = (tbl["prob_mean"].values >= ens_thr).astype(int)
            tbl["correct_ensemble"] = (tbl["pred_ensemble"].values == tbl["label"].values).astype(int)

        vm_ens = _metric_suite(val_tbl["prob_mean"].values, val_tbl["label"].values, ens_thr)
        hm_ens = _metric_suite(ho_tbl["prob_mean"].values, ho_tbl["label"].values, ens_thr)

        seed_rows = []
        ho_seed_corrects = []
        val_seed_mccs = []
        for s in seeds:
            with open(os.path.join(root, f"{cell}_seed{s}", "val_metrics.json")) as f:
                svm = json.load(f)
            th_s = float(svm["threshold"])
            vm_s = _metric_suite(val_tbl[f"prob_seed{s}"].values, val_tbl["label"].values, th_s)
            hm_s = _metric_suite(ho_tbl[f"prob_seed{s}"].values, ho_tbl["label"].values, th_s)
            val_seed_mccs.append(vm_s["mcc"])
            ho_seed_corrects.append(str(hm_s["correct"]))
            row = {"model": f"seed {s}", "threshold": round(th_s, 3)}
            for k in METRIC_KEYS:
                row[f"val_{k}"] = vm_s[k]
                row[f"heldout_{k}"] = hm_s[k]
            seed_rows.append(row)

        per_seed_df = pd.DataFrame(seed_rows)
        num_df = per_seed_df.drop(columns=["model"]).astype(float)
        mean_row = {"model": "mean", **num_df.mean().round(4).to_dict()}
        sd_row = {"model": "sd", **num_df.std(ddof=1).round(4).to_dict()}
        ens_row = {"model": "ensemble (mean prob)", "threshold": round(ens_thr, 3)}
        for k in METRIC_KEYS:
            ens_row[f"val_{k}"] = vm_ens[k]
            ens_row[f"heldout_{k}"] = hm_ens[k]
        metrics_df = pd.concat([per_seed_df, pd.DataFrame([mean_row, sd_row, ens_row])], ignore_index=True)

        cell_dir = os.path.join(MULTI_ROOT, f"{cell}_5seeds")
        os.makedirs(cell_dir, exist_ok=True)
        val_tbl.to_csv(os.path.join(cell_dir, "predictions_val.csv"), index=False)
        ho_tbl.to_csv(os.path.join(cell_dir, "predictions_heldout.csv"), index=False)
        metrics_df.to_csv(os.path.join(cell_dir, "metrics_per_seed.csv"), index=False)
        with open(os.path.join(cell_dir, "val_metrics.json"), "w") as f:
            json.dump(vm_ens, f, indent=2)
        with open(os.path.join(cell_dir, "heldout_metrics.json"), "w") as f:
            json.dump(hm_ens, f, indent=2)
        with open(os.path.join(cell_dir, "summary.txt"), "w") as f:
            f.write(f"{cell} ({source}): 5-seed ensemble (threshold={ens_thr:.3f})\n\n")
            f.write(metrics_df.round(4).to_string(index=False))

        if ho_matrix is None:
            ho_matrix = ho_tbl[["Api_name", "Excipient_name", "API_CID", "Excipient_CID", "label"]].copy()
        ho_matrix[f"{cell}__prob"] = np.round(ho_tbl["prob_mean"].values, 4)
        ho_matrix[f"{cell}__pred"] = ho_tbl["pred_ensemble"].values
        ho_matrix[f"{cell}__correct"] = ho_tbl["correct_ensemble"].values

        summary_rows.append({
            "cell": cell,
            "source": source,
            "threshold": ens_thr,
            "ens_val_mcc": vm_ens["mcc"],
            "seed_val_mcc_mean": float(np.mean(val_seed_mccs)),
            "ens_val_pr_auc": vm_ens["pr_auc"],
            "ens_val_roc_auc": vm_ens["roc_auc"],
            "ens_val_f1": vm_ens["f1"],
            "ens_val_precision": vm_ens["precision"],
            "ens_val_recall": vm_ens["recall"],
            "ens_val_accuracy": vm_ens["accuracy"],
            "ens_val_tnr": vm_ens["tnr"],
            "ens_val_correct": vm_ens["correct"],
            "ens_ho_correct": hm_ens["correct"],
            "ho_tp": hm_ens["tp"],
            "ho_tn": hm_ens["tn"],
            "ho_fp": hm_ens["fp"],
            "ho_fn": hm_ens["fn"],
            "ens_ho_mcc": hm_ens["mcc"],
            "ens_ho_pr_auc": hm_ens["pr_auc"],
            "ens_ho_roc_auc": hm_ens["roc_auc"],
            "ens_ho_f1": hm_ens["f1"],
            "ho_per_seed": "|".join(ho_seed_corrects),
            "ho_seed_mean": float(np.mean([int(x) for x in ho_seed_corrects])),
        })

    summary_df = pd.DataFrame(summary_rows).sort_values(
        ["ens_val_mcc", "ens_val_pr_auc"], ascending=[False, False]
    ).reset_index(drop=True)
    summary_df.insert(0, "rank", np.arange(1, len(summary_df) + 1))

    summary_df.to_csv(os.path.join(MULTI_ROOT, "ensemble_summary_mcc_primary.csv"), index=False)
    with open(os.path.join(MULTI_ROOT, "ensemble_summary_mcc_primary.md"), "w") as f:
        f.write("# 110-Cell Encoder Grid: 5-Seed Ensemble Results (Ranked by Val MCC)\n\n")
        f.write(summary_df.to_markdown(index=False) if hasattr(summary_df, "to_markdown") else summary_df.to_string(index=False))
    ho_matrix.to_csv(os.path.join(MULTI_ROOT, "ensemble_heldout_predictions_matrix.csv"), index=False)
    print(f"Saved {len(summary_df)} cell ensembles to {MULTI_ROOT}")
    return summary_df


if __name__ == "__main__":
    build_all()
