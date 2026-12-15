"""Collect new_ablations results with MCC as primary metric and compare against `full`.

Reads `full` from `experiments/results/ablations_dmpnn_maccs/runs/` (and `_heldout_sealed/` when
`--reveal-heldout` is passed) and the new ablations from `new_ablations/runs/` (and
`new_ablations/_heldout_sealed/`).

Writes under `experiments/results/ablations_dmpnn_maccs/new_ablations/`:
    summary_mcc_primary.csv
    summary_mcc_primary.md

Usage:
    python -m experiments.ablations_dmpnn_maccs.new_ablations.collect
    python -m experiments.ablations_dmpnn_maccs.new_ablations.collect --reveal-heldout
"""

import argparse
import json
import math
import os
import sys

import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from experiments.ablations_dmpnn_maccs import collect as base_collect  # noqa: E402
from experiments.ablations_dmpnn_maccs.new_ablations import run_ablation as R  # noqa: E402
from experiments.ablations_dmpnn_maccs.new_ablations import variants as V  # noqa: E402
from experiments.encoder_comparison.collect_grid import benjamini_hochberg, paired_test  # noqa: E402
from experiments.encoder_comparison.run_grid import metric_suite  # noqa: E402
from src.config import Config  # noqa: E402
from src.evaluate import tune_threshold  # noqa: E402

SEEDS = [42, 43, 44, 45, 46]
SENTINEL = "COMPLETE"
Q_BH = 0.10


def _read_variant_runs(ablation: str, runs_root: str, sealed_root: str, seeds: list[int],
                       reveal_heldout: bool) -> list[dict]:
    rows = []
    for s in seeds:
        d = os.path.join(runs_root, R.run_name(ablation, s))
        if not os.path.exists(os.path.join(d, SENTINEL)):
            continue
        with open(os.path.join(d, "val_metrics.json")) as f:
            vm = json.load(f)
        with open(os.path.join(d, "run_info.json")) as f:
            info = json.load(f)
        row = {
            "ablation": ablation,
            "seed": s,
            "params": info["parameters_trainable"],
            "val_mcc": vm["mcc"],
            "val_pr_auc": vm["pr_auc"],
            "val_roc_auc": vm["roc_auc"],
            "val_f1": vm["f1"],
            "val_precision": vm["precision"],
            "val_recall": vm["recall"],
            "val_accuracy": vm["accuracy"],
            "val_correct": vm["correct"],
            "val_fp": vm.get("fp"),
            "val_fn": vm.get("fn"),
        }
        if reveal_heldout:
            hp = os.path.join(sealed_root, R.run_name(ablation, s), "heldout_metrics.json")
            if os.path.exists(hp):
                with open(hp) as f:
                    hm = json.load(f)
                row["ho_correct"] = hm.get("correct")
                row["ho_tp"] = hm.get("tp")
                row["ho_tn"] = hm.get("tn")
        rows.append(row)
    return rows


def collect(ablations=None, reveal_heldout: bool = False,
            base_runs_root: str = None, base_sealed_root: str = None,
            new_runs_root: str = None, new_sealed_root: str = None,
            out_root: str = None) -> pd.DataFrame:
    """Aggregate new_ablations runs alongside `full` and write MCC-primary summary files."""
    ablations = list(ablations or V.PLAN)
    for a in ablations:
        V.parse_ablation(a)

    base_runs_root = base_runs_root or base_collect.RUNS_ROOT
    base_sealed_root = base_sealed_root or base_collect.SEALED_ROOT
    new_runs_root = new_runs_root or R.RUNS_ROOT
    new_sealed_root = new_sealed_root or R.SEALED_ROOT
    out_root = out_root or R.RESULTS_ROOT

    all_rows = _read_variant_runs("full", base_runs_root, base_sealed_root, SEEDS, reveal_heldout)
    for a in ablations:
        if a == "full":
            continue
        all_rows.extend(_read_variant_runs(a, new_runs_root, new_sealed_root, SEEDS, reveal_heldout))

    df = pd.DataFrame(all_rows)
    if df.empty or len(df[df["ablation"] != "full"]) == 0:
        print(f"No completed new ablation runs found under {new_runs_root}")
        return pd.DataFrame()

    ordered = ["full"] + [a for a in ablations if a != "full"]
    cfg = Config()

    records = []
    pvals = []
    for a in ordered:
        sub = df[df["ablation"] == a].sort_values("seed")
        if sub.empty:
            continue
        ref = "full" if a == "full" else V.REFERENCE.get(a, "full")
        ref_sub = df[df["ablation"] == ref].sort_values("seed")

        mccs = dict(zip(sub["seed"], sub["val_mcc"]))
        ref_mccs = dict(zip(ref_sub["seed"], ref_sub["val_mcc"]))
        n_seeds = len(sub)

        rec = {
            "ablation": a,
            "ref": ref,
            "n_seeds": n_seeds,
            "mcc": float(sub["val_mcc"].mean()),
            "mcc_sd": float(sub["val_mcc"].std()) if n_seeds > 1 else np.nan,
            "d_mcc": 0.0,
            "lo": np.nan,
            "hi": np.nan,
            "p": np.nan,
            "wins": 0,
            "losses": 0,
            "pr": float(sub["val_pr_auc"].mean()),
            "roc": float(sub["val_roc_auc"].mean()),
            "f1": float(sub["val_f1"].mean()),
            "prec": float(sub["val_precision"].mean()),
            "rec": float(sub["val_recall"].mean()),
            "acc": float(sub["val_accuracy"].mean()),
            "correct": float(sub["val_correct"].mean()),
            "fp": float(sub["val_fp"].mean()) if sub["val_fp"].notna().all() else np.nan,
            "fn": float(sub["val_fn"].mean()) if sub["val_fn"].notna().all() else np.nan,
            "seed_mcc": "|".join(f"{v:.3f}" for v in sub["val_mcc"].tolist()),
            "params": int(sub["params"].iloc[0]),
            "description": V.describe(a),
        }

        if a != "full" and ref_mccs:
            t_mcc = paired_test(mccs, ref_mccs)
            lo, hi = base_collect.ci95(t_mcc["delta"], t_mcc["sd_diff"], t_mcc["n_seeds"])
            common = sorted(set(mccs) & set(ref_mccs))
            wins = sum(1 for s in common if mccs[s] > ref_mccs[s])
            losses = sum(1 for s in common if mccs[s] < ref_mccs[s])
            rec.update({
                "d_mcc": t_mcc["delta"],
                "lo": lo,
                "hi": hi,
                "p": t_mcc["p_t"],
                "wins": wins,
                "losses": losses,
            })
            if np.isfinite(t_mcc["p_t"]):
                pvals.append(t_mcc["p_t"])

        # 5-seed ensemble
        avail_seeds = sub["seed"].tolist()
        runs_dir = base_runs_root if a == "full" else new_runs_root
        sealed_dir = base_sealed_root if a == "full" else new_sealed_root
        ens_val_mcc = math.nan
        ens_ho_str = ""
        if len(avail_seeds) >= 2:
            p_val, l_val = base_collect.ensemble_predictions(runs_dir, a, avail_seeds)
            if p_val is not None:
                th, _ = tune_threshold(p_val, l_val, cfg.threshold_step, tnr_floor=cfg.pgb_tnr_floor)
                th = float(th)
                ens_val_mcc = metric_suite(p_val, l_val, th)["mcc"]
                if reveal_heldout:
                    p_ho, l_ho = base_collect.ensemble_heldout(sealed_dir, a, avail_seeds)
                    if p_ho is not None:
                        ho_m = metric_suite(p_ho, l_ho, th)
                        ens_ho_str = f"{ho_m['correct']} (TP{ho_m['tp']} TN{ho_m['tn']} FP{ho_m['fp']} FN{ho_m['fn']})"
        rec["ens_val_mcc"] = ens_val_mcc

        if reveal_heldout and "ho_correct" in sub.columns and sub["ho_correct"].notna().all():
            rec["ho"] = "|".join(str(int(x)) for x in sub["ho_correct"].tolist())
            rec["ho_mean"] = float(sub["ho_correct"].mean())
            rec["ho_tp_tn"] = "|".join(f"{int(tp)}/{int(tn)}" for tp, tn in zip(sub["ho_tp"], sub["ho_tn"]))
            rec["ens_ho"] = ens_ho_str
        else:
            rec["ho"] = ""
            rec["ho_mean"] = math.nan
            rec["ho_tp_tn"] = ""
            rec["ens_ho"] = ""

        records.append(rec)

    if pvals:
        adj, _ = benjamini_hochberg(pvals, Q_BH)
        bh_iter = iter(adj)
        for r in records:
            r["p_bh"] = next(bh_iter) if (r["ablation"] != "full" and np.isfinite(r["p"])) else np.nan
    else:
        for r in records:
            r["p_bh"] = np.nan

    out_df = pd.DataFrame(records)
    os.makedirs(out_root, exist_ok=True)
    out_df.to_csv(os.path.join(out_root, "summary_mcc_primary.csv"), index=False)
    with open(os.path.join(out_root, "summary_mcc_primary.md"), "w") as f:
        f.write("# `dmpnn__x_maccs` New Ablations (MCC-Primary)\n\n")
        f.write(out_df.to_markdown(index=False) if hasattr(out_df, "to_markdown") else out_df.to_string(index=False))

    cols = ["ablation", "mcc", "d_mcc", "p", "p_bh", "pr", "roc", "f1", "ens_val_mcc", "params"]
    if reveal_heldout:
        cols += ["ho", "ho_mean", "ens_ho"]
    print(out_df[cols].to_string(index=False))
    return out_df


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--ablations", nargs="+", default=None)
    p.add_argument("--reveal-heldout", action="store_true")
    args = p.parse_args()
    collect(args.ablations, reveal_heldout=args.reveal_heldout)


if __name__ == "__main__":
    main()
