"""Build, package, and evaluate a 5-seed probability ensemble for `new_ablations`.

Combines the 5 trained seed checkpoints (`seed42..46`) of an ablation by averaging
their predicted probabilities, tunes the ensemble threshold on validation mean
probabilities (`best MCC with TNR >= 0.97`), packages all 5 seed states into a single
loadable bundle (`ensemble_model.pt`), and exports validation metrics and held-out
predictions.

Usage (from project root):
    python -m experiments.ablations_dmpnn_maccs.new_ablations.ensemble --ablation ablation_1 --reveal-heldout
"""

import argparse
import json
import os
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from experiments.ablations_dmpnn_maccs import variants as base_V  # noqa: E402
from experiments.ablations_dmpnn_maccs.new_ablations import variants as V  # noqa: E402
from experiments.encoder_comparison.towers import ComparisonTower  # noqa: E402
from src.config import Config  # noqa: E402
from src.evaluate import compute_metrics, tune_threshold  # noqa: E402
from src.model import PGBCompatibilityModel  # noqa: E402

SEEDS = [42, 43, 44, 45, 46]
BASE_RESULTS_ROOT = os.path.join(PROJECT_ROOT, "experiments", "results", "ablations_dmpnn_maccs")
NEW_RESULTS_ROOT = os.path.join(BASE_RESULTS_ROOT, "new_ablations")
BASE_CKPT_ROOT = os.path.join(PROJECT_ROOT, "checkpoints", "ablations_dmpnn_maccs")
NEW_CKPT_ROOT = os.path.join(BASE_CKPT_ROOT, "new_ablations")
METRIC_KEYS = ["correct", "n", "pr_auc", "roc_auc", "mcc", "f1", "precision", "recall",
               "accuracy", "tnr", "tp", "tn", "fp", "fn"]


class SeedEnsembleModel(nn.Module):
    """Mean-probability ensemble over N seed instances of a `dmpnn__x_maccs` ablation.

    All member models share the same frozen `encoder` instance in memory and keep
    their own trainable projection, cross-attention, tower, and head weights.
    """

    def __init__(self, models: list[nn.Module], threshold: float, ablation: str, seeds: list[int]):
        super().__init__()
        self.models = nn.ModuleList(models)
        self.threshold = float(threshold)
        self.ablation = ablation
        self.seeds = list(seeds)

    def forward_member_probs(self, batch: dict) -> torch.Tensor:
        """Return per-member probabilities with shape `[N_seeds, B]`."""
        return torch.stack([torch.sigmoid(m(batch)) for m in self.models], dim=0)

    def forward(self, batch: dict) -> torch.Tensor:
        """Return ensemble mean probabilities with shape `[B]`."""
        return self.forward_member_probs(batch).mean(dim=0)

    def predict(self, batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(mean_probs, binary_predictions)` using the val-tuned threshold."""
        probs = self.forward(batch)
        return probs, (probs >= self.threshold).long()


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


def _build_ablation_skeleton(ablation: str, encoder, secondary_dim: int = 167,
                             mech_count: int = 5) -> PGBCompatibilityModel:
    cfg = Config()
    cfg.encoder = "dmpnn_chemprop"
    cfg.fusion = "cross_attn"
    cfg.pooling = V.build_settings(ablation).get("pooling", "cls")
    cfg.pgb_num_mechanisms = mech_count
    struct_dim = cfg.proj_dim if getattr(encoder, "is_sequence_capable", True) else 0
    towers = [ComparisonTower(struct_dim=struct_dim, primary_dim=0, secondary_dim=secondary_dim,
                              pgb_dim=cfg.pgb_tower_dim, dropout=cfg.proj_dropout)
              for _ in range(2)]
    model = PGBCompatibilityModel(cfg, encoder, towers[0], towers[1])
    return V.apply_ablation(model, ablation)


def load_ensemble_bundle(bundle_path: str, encoder, device: str = "cpu") -> tuple[SeedEnsembleModel, dict]:
    """Reconstruct a `SeedEnsembleModel` from a saved `ensemble_model.pt` bundle."""
    bundle = torch.load(bundle_path, map_location=device, weights_only=False)
    ablation = bundle["ablation"]
    seeds = bundle["seeds"]
    threshold = float(bundle["threshold"])
    secondary_dim = int(bundle.get("secondary_dim", 167))
    mech_count = int(bundle.get("mech_count", 5))

    models = []
    for s in seeds:
        m = _build_ablation_skeleton(ablation, encoder, secondary_dim=secondary_dim, mech_count=mech_count)
        m.load_state_dict(bundle["member_states"][s], strict=False)
        m.to(device)
        m.eval()
        models.append(m)

    ens = SeedEnsembleModel(models, threshold=threshold, ablation=ablation, seeds=seeds).to(device)
    ens.eval()
    return ens, bundle


def _resolve_roots(ablation: str):
    new_probe = os.path.join(NEW_RESULTS_ROOT, "runs", f"{ablation}_seed{SEEDS[0]}")
    if os.path.exists(new_probe):
        return (NEW_RESULTS_ROOT, os.path.join(NEW_RESULTS_ROOT, "runs"),
                os.path.join(NEW_RESULTS_ROOT, "_heldout_sealed"), NEW_CKPT_ROOT)
    return (BASE_RESULTS_ROOT, os.path.join(BASE_RESULTS_ROOT, "runs"),
            os.path.join(BASE_RESULTS_ROOT, "_heldout_sealed"), BASE_CKPT_ROOT)


def _load_split_table(runs_or_sealed_root: str, ablation: str, seeds: list[int], split: str) -> pd.DataFrame:
    fname = f"predictions_{split}.csv"
    base = None
    for s in seeds:
        path = os.path.join(runs_or_sealed_root, f"{ablation}_seed{s}", fname)
        if not os.path.exists(path):
            raise FileNotFoundError(f"Missing {path}")
        df = pd.read_csv(path)
        p_col = "probability" if "probability" in df.columns else "prob"
        if base is None:
            id_cols = [c for c in ["Api_name", "Excipient_name", "API_CID", "Excipient_CID", "label"]
                       if c in df.columns]
            base = df[id_cols].copy()
        if len(df) != len(base) or not (df["label"].values == base["label"].values).all():
            raise RuntimeError(f"Row/label mismatch for {ablation} seed {s} split {split}")
        base[f"prob_seed{s}"] = df[p_col].values
        base[f"pred_seed{s}"] = df["prediction"].values
    prob_cols = [f"prob_seed{s}" for s in seeds]
    pred_cols = [f"pred_seed{s}" for s in seeds]
    probs = base[prob_cols].values
    base["prob_mean"] = probs.mean(axis=1)
    base["prob_sd"] = probs.std(axis=1, ddof=1) if len(seeds) > 1 else 0.0
    base["votes_incompatible"] = base[pred_cols].sum(axis=1)
    return base


def build_ensemble(ablation: str, seeds: list[int] = None, reveal_heldout: bool = False) -> dict:
    """Evaluate 5-seed ensemble, save multi_seed reports, and package `ensemble_model.pt`."""
    V.parse_ablation(ablation)
    seeds = list(seeds or SEEDS)
    results_root, runs_root, sealed_root, ckpt_root = _resolve_roots(ablation)
    cfg = Config()

    val_tbl = _load_split_table(runs_root, ablation, seeds, "val")
    ens_thr, _ = tune_threshold(val_tbl["prob_mean"].values, val_tbl["label"].values,
                                cfg.threshold_step, tnr_floor=cfg.pgb_tnr_floor)
    ens_thr = float(ens_thr)
    val_tbl["pred_ensemble"] = (val_tbl["prob_mean"].values >= ens_thr).astype(int)
    val_tbl["correct_ensemble"] = (val_tbl["pred_ensemble"].values == val_tbl["label"].values).astype(int)
    ens_val_metrics = _metric_suite(val_tbl["prob_mean"].values, val_tbl["label"].values, ens_thr)

    per_seed_thresholds = {}
    per_seed_rows = []
    for s in seeds:
        with open(os.path.join(runs_root, f"{ablation}_seed{s}", "run_info.json")) as f:
            info = json.load(f)
        th_s = float(info["threshold_from_val"])
        per_seed_thresholds[s] = th_s
        vm = _metric_suite(val_tbl[f"prob_seed{s}"].values, val_tbl["label"].values, th_s)
        row = {"model": f"seed {s}", "threshold": round(th_s, 3)}
        for k in METRIC_KEYS:
            row[f"val_{k}"] = vm[k]
        per_seed_rows.append(row)

    ho_tbl = None
    ens_ho_metrics = None
    if reveal_heldout:
        ho_tbl = _load_split_table(sealed_root, ablation, seeds, "heldout")
        ho_tbl["pred_ensemble"] = (ho_tbl["prob_mean"].values >= ens_thr).astype(int)
        ho_tbl["correct_ensemble"] = (ho_tbl["pred_ensemble"].values == ho_tbl["label"].values).astype(int)
        ens_ho_metrics = _metric_suite(ho_tbl["prob_mean"].values, ho_tbl["label"].values, ens_thr)
        for idx, s in enumerate(seeds):
            hm = _metric_suite(ho_tbl[f"prob_seed{s}"].values, ho_tbl["label"].values, per_seed_thresholds[s])
            for k in METRIC_KEYS:
                per_seed_rows[idx][f"heldout_{k}"] = hm[k]

    per_seed_df = pd.DataFrame(per_seed_rows)
    num_df = per_seed_df.drop(columns=["model"]).astype(float)
    mean_row = {"model": "mean", **num_df.mean().round(4).to_dict()}
    sd_row = {"model": "sd", **num_df.std(ddof=1).round(4).to_dict()}
    ens_row = {"model": "ensemble (mean prob)", "threshold": round(ens_thr, 3)}
    for k in METRIC_KEYS:
        ens_row[f"val_{k}"] = ens_val_metrics[k]
        if ens_ho_metrics is not None:
            ens_row[f"heldout_{k}"] = ens_ho_metrics[k]
    metrics_df = pd.concat([per_seed_df, pd.DataFrame([mean_row, sd_row, ens_row])], ignore_index=True)

    # Save multi_seed outputs
    out_dir = os.path.join(results_root, "multi_seed", f"{ablation}_{len(seeds)}seeds")
    os.makedirs(out_dir, exist_ok=True)
    val_tbl.to_csv(os.path.join(out_dir, "predictions_val.csv"), index=False)
    with open(os.path.join(out_dir, "val_metrics.json"), "w") as f:
        json.dump(ens_val_metrics, f, indent=2)
    metrics_df.to_csv(os.path.join(out_dir, "metrics_per_seed.csv"), index=False)

    if ho_tbl is not None and ens_ho_metrics is not None:
        ho_tbl.to_csv(os.path.join(out_dir, "predictions_heldout.csv"), index=False)
        with open(os.path.join(out_dir, "heldout_metrics.json"), "w") as f:
            json.dump(ens_ho_metrics, f, indent=2)

    # Package 5-seed ensemble model checkpoint
    ens_ckpt_dir = os.path.join(ckpt_root, f"{ablation}_{len(seeds)}seeds_ensemble")
    os.makedirs(ens_ckpt_dir, exist_ok=True)
    member_states = {}
    norm_stats = {}
    prior_tables = {}
    for s in seeds:
        sdir = os.path.join(ckpt_root, f"{ablation}_seed{s}")
        member_states[s] = torch.load(os.path.join(sdir, "best_model.pt"), map_location="cpu", weights_only=True)
        npz_path = os.path.join(sdir, "pgb_norm_stats.npz")
        if os.path.exists(npz_path):
            with np.load(npz_path) as data:
                norm_stats[s] = {k: data[k] for k in data.files}
        prior_path = os.path.join(sdir, "prior_table.json")
        if os.path.exists(prior_path):
            with open(prior_path) as pf:
                prior_tables[s] = json.load(pf)

    mech_count = 13 if V.build_settings(ablation).get("mech_set") == "v2" else 5
    bundle_path = os.path.join(ens_ckpt_dir, "ensemble_model.pt")
    bundle = {
        "model_cell": "dmpnn__x_maccs",
        "ablation": ablation,
        "parts": V.parse_ablation(ablation),
        "description": V.describe(ablation),
        "seeds": seeds,
        "threshold": ens_thr,
        "tnr_floor": cfg.pgb_tnr_floor,
        "secondary_dim": 167,
        "mech_count": mech_count,
        "member_states": member_states,
        "member_thresholds": per_seed_thresholds,
        "pgb_norm_stats": norm_stats,
        "prior_tables": prior_tables,
        "val_metrics": ens_val_metrics,
        "heldout_metrics": ens_ho_metrics,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    torch.save(bundle, bundle_path)

    manifest = {
        "ablation": ablation,
        "parts": V.parse_ablation(ablation),
        "seeds": seeds,
        "threshold": ens_thr,
        "bundle_path": bundle_path,
        "source_checkpoints": [os.path.join(ckpt_root, f"{ablation}_seed{s}", "best_model.pt") for s in seeds],
        "val_metrics": ens_val_metrics,
        "heldout_metrics": ens_ho_metrics,
    }
    with open(os.path.join(ens_ckpt_dir, "ensemble_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)

    lines = [
        f"{ablation}: {len(seeds)}-seed ensemble (seeds={seeds})",
        f"Ensemble threshold (from val, TNR >= {cfg.pgb_tnr_floor}): {ens_thr:.3f}",
        f"Ensemble checkpoint bundle: {bundle_path}",
        "",
        metrics_df.round(4).to_string(index=False),
    ]
    if ho_tbl is not None:
        show_cols = [c for c in ["Api_name", "Excipient_name", "label", *[f"prob_seed{s}" for s in seeds],
                                 "prob_mean", "prob_sd", "votes_incompatible", "pred_ensemble", "correct_ensemble"]
                     if c in ho_tbl.columns]
        lines += ["", f"Held-out predictions (threshold={ens_thr:.3f}):",
                  ho_tbl[show_cols].round(3).to_string(index=False)]
    summary_txt = "\n".join(lines)
    with open(os.path.join(out_dir, "summary.txt"), "w") as f:
        f.write(summary_txt)

    print(summary_txt)
    return {"out_dir": out_dir, "bundle_path": bundle_path,
            "val_metrics": ens_val_metrics, "heldout_metrics": ens_ho_metrics}


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--ablation", default=V.PLAN[0])
    p.add_argument("--all-base", action="store_true",
                   help="build 5-seed ensembles for all 25 base ablations in ablations_dmpnn_maccs")
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    p.add_argument("--reveal-heldout", action="store_true")
    args = p.parse_args()

    if args.all_base:
        summary_rows = []
        for a in base_V.PLAN:
            res = build_ensemble(a, seeds=args.seeds, reveal_heldout=args.reveal_heldout)
            vm = res["val_metrics"]
            hm = res["heldout_metrics"] or {}
            summary_rows.append({
                "ablation": a,
                "threshold": vm["threshold"],
                "val_mcc": vm["mcc"],
                "val_pr_auc": vm["pr_auc"],
                "val_roc_auc": vm["roc_auc"],
                "val_f1": vm["f1"],
                "val_precision": vm["precision"],
                "val_recall": vm["recall"],
                "val_accuracy": vm["accuracy"],
                "val_tnr": vm["tnr"],
                "val_correct": vm["correct"],
                "ho_correct": hm.get("correct"),
                "ho_tp": hm.get("tp"),
                "ho_tn": hm.get("tn"),
                "ho_fp": hm.get("fp"),
                "ho_fn": hm.get("fn"),
                "ho_mcc": hm.get("mcc"),
                "ho_pr_auc": hm.get("pr_auc"),
                "ho_roc_auc": hm.get("roc_auc"),
                "ho_f1": hm.get("f1"),
            })
        df = pd.DataFrame(summary_rows).sort_values("val_mcc", ascending=False)
        out_dir = os.path.join(BASE_RESULTS_ROOT, "multi_seed")
        os.makedirs(out_dir, exist_ok=True)
        df.to_csv(os.path.join(out_dir, "ensemble_summary_mcc_primary.csv"), index=False)
        return

    build_ensemble(args.ablation, seeds=args.seeds, reveal_heldout=args.reveal_heldout)


if __name__ == "__main__":
    main()
