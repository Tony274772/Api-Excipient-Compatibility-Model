"""SHAP analysis of the ARES model `dmpnn__x_maccs` (and of any of its ablations).

The model is rebuilt exactly as `experiments.ablations_dmpnn_maccs.run_ablation` built it — same
seed, config, representations, encoder, normalisation statistics and prior table — and the
trainable weights are loaded from the run's checkpoint. Each pair is then flattened into the
676-feature vector described in `features.py`, which carries the cross-attended D-MPNN vectors
alongside the MACCS keys, descriptors, salt context, chemistry flags, excipient prior and
mechanism flags. Expected gradients (shap.GradientExplainer) attribute the model's logit over
those features, against a background of training rows carrying the leave-own-cluster-out priors
they had during training.

Before any SHAP value is computed the run checks that the flat wrapper reproduces the model's own
forward pass to within 1e-4, so an attribution can never be reported for a function that is not
the model.

Usage (from the project root):

    python -m experiments.shap_dmpnn_maccs.run_shap --split val
    python -m experiments.shap_dmpnn_maccs.run_shap --split heldout --seed 43
    python -m experiments.shap_dmpnn_maccs.run_shap --split val --ablation no_mech
    python -m experiments.shap_dmpnn_maccs.run_shap --csv my_pairs.csv --checkpoint <dir>
    python -m experiments.shap_dmpnn_maccs.run_shap --split val --max_samples 40 --nsamples 50

Outputs land in experiments/results/shap_dmpnn_maccs/<ablation>_seed<seed>/<split>/:

    shap_values.npz        shap values, feature matrix, logits, labels, feature names
    feature_importance.csv one row per feature, sorted by mean |SHAP|
    group_importance.csv   one row per feature group
    predictions.csv        per pair: probability, prediction, label, top contributing features
    summary_report.md      the readable summary
    plots/*.png
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

try:
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")
except ImportError:
    pass

from experiments.ablations_dmpnn_maccs import variants as V            # noqa: E402
from experiments.ablations_dmpnn_maccs.prior_lookup import (           # noqa: E402
    leave_cluster_out_priors, table_class)
from experiments.ablations_dmpnn_maccs.run_ablation import (           # noqa: E402
    LOOKUP_DIR, cell_for, configure, make_loader)
from experiments.encoder_comparison.data import (SplitPaths,           # noqa: E402
                                                 build_cell_representations)
from experiments.encoder_comparison.run_grid import (build_encoder,    # noqa: E402
                                                     build_model, make_config)
from experiments.shap_dmpnn_maccs import features as F                 # noqa: E402
from experiments.shap_dmpnn_maccs.wrapper import (FlatDMPNNMaccsWrapper,  # noqa: E402
                                                  check_fidelity)
from src.dataset import PGBNormStats                                   # noqa: E402
from src.utils import get_device, seed_everything                      # noqa: E402

RESULTS_ROOT = os.path.join(PROJECT_ROOT, "experiments", "results", "shap_dmpnn_maccs")
CKPT_ROOT = os.path.join(PROJECT_ROOT, "checkpoints", "ablations_dmpnn_maccs")
SMOKE_CKPT_ROOT = os.path.join(PROJECT_ROOT, "experiments", "results", "ablations_dmpnn_maccs",
                               "_smoke", "checkpoints")
RUNS_ROOT = os.path.join(PROJECT_ROOT, "experiments", "results", "ablations_dmpnn_maccs", "runs")


# --------------------------------------------------------------------------- arguments
def parse_args(argv=None):
    p = argparse.ArgumentParser(description="SHAP analysis of dmpnn__x_maccs (ARES).")
    p.add_argument("--split", choices=["train", "val", "heldout"], default="val")
    p.add_argument("--csv", default=None, help="explain this CSV instead of a named split")
    p.add_argument("--ablation", default="full", help="which variant was trained (default full)")
    p.add_argument("--seed", type=int, default=42, help="seed of the trained run to explain")
    p.add_argument("--checkpoint", default=None,
                   help="checkpoint folder (default checkpoints/ablations_dmpnn_maccs/"
                        "<ablation>_seed<seed>)")
    p.add_argument("--data-root", dest="data_root", default=None)
    p.add_argument("--bg_samples", type=int, default=100, help="background rows sampled from train")
    p.add_argument("--max_samples", type=int, default=0, help="explain at most this many rows (0 = all)")
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--nsamples", type=int, default=200, help="expected-gradients samples per row")
    p.add_argument("--out", default=None)
    p.add_argument("--device", default="auto")
    p.add_argument("--no-plots", dest="plots", action="store_false")
    p.add_argument("--allow-smoke", action="store_true",
                   help="fall back to the 1-epoch _smoke checkpoint (for testing this script only)")
    return p.parse_args(argv)


def resolve_checkpoint(args):
    if args.checkpoint:
        d = os.path.abspath(args.checkpoint)
        if not os.path.isdir(d):
            raise SystemExit(f"checkpoint folder not found: {d}")
        return d, False
    name = f"{args.ablation}_seed{args.seed}"
    d = os.path.join(CKPT_ROOT, name)
    if os.path.isdir(d):
        return d, False
    smoke = os.path.join(SMOKE_CKPT_ROOT, name)
    if args.allow_smoke and os.path.isdir(smoke):
        return smoke, True
    raise SystemExit(
        f"no checkpoint for {name}.\n"
        f"  looked in {d}\n"
        f"  and       {smoke} (use --allow-smoke to accept the 1-epoch smoke run)\n"
        "Train it first:\n"
        f"  python -m experiments.ablations_dmpnn_maccs.run_ablation "
        f"--ablation {args.ablation} --seed {args.seed}\n"
        "or copy the trained checkpoint folder from the DGX.")


# --------------------------------------------------------------------------- model
def rebuild(args, ckpt_dir, device_str):
    """Rebuild the trained model, its representations and its prior table."""
    settings = V.build_settings(args.ablation)
    paths = SplitPaths(args.data_root, "api_cluster")
    cell = cell_for(settings)

    seed_everything(args.seed)
    config = make_config(cell, paths, args.seed, device_str, 40)
    configure(config, settings)
    config.ablation = args.ablation
    device = get_device(config.device)

    primary_rep, secondary_rep = build_cell_representations(cell, paths, LOOKUP_DIR)
    encoder = build_encoder(config, cell, device)
    if settings.get("parent_smiles"):
        from experiments.ablations_dmpnn_maccs.parent_smiles import ParentSmilesEncoder
        encoder = ParentSmilesEncoder(encoder).to(device)

    pgb_norm = PGBNormStats.load(os.path.join(ckpt_dir, "pgb_norm_stats.npz"))
    lookup = config.ablation_prior_lookup
    # load() is a classmethod returning a new table, so keep what it returns
    prior_table = table_class(lookup).load(os.path.join(ckpt_dir, "prior_table.json"))

    model = build_model(config, cell, encoder, primary_rep, secondary_rep)
    model = V.apply_ablation(model, args.ablation)
    model.to(device)

    state = torch.load(os.path.join(ckpt_dir, "best_model.pt"), map_location=device,
                       weights_only=False)
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    missing, unexpected = model.load_state_dict(state, strict=False)
    bad_missing = [k for k in missing if not k.startswith("encoder.")]
    if unexpected or bad_missing:
        raise SystemExit(f"checkpoint does not match the rebuilt model.\n"
                         f"  unexpected keys: {unexpected[:6]}\n"
                         f"  missing (non-encoder): {bad_missing[:6]}")
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, config, paths, prior_table, pgb_norm, primary_rep, secondary_rep, device, lookup


# --------------------------------------------------------------------------- feature extraction
@torch.no_grad()
def extract(model, loader, device, sl, has_secondary):
    """Flat feature matrix, the model's own logits, labels and pair names."""
    rows, logits, labels, api_names, exc_names = [], [], [], [], []
    for batch in loader:
        t = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
        api_struct, exc_struct = model._encode_struct(t, device)
        if api_struct is None:
            raise SystemExit("this cell has no structural branch; the flat layout expects one")
        blocks = {
            "dmpnn_api": api_struct, "dmpnn_exc": exc_struct,
            "desc_api": t["api_pgb_desc_norm"], "desc_exc": t["exc_pgb_desc_norm"],
            "salt_api": t["api_salt"], "salt_exc": t["exc_salt"],
            "flags_api": t["api_flags"], "flags_exc": t["exc_flags"],
            "prior": t["prior_vec"], "mech": t["mech_flags"],
        }
        if has_secondary:
            blocks["maccs_api"] = t["api_secondary"]
            blocks["maccs_exc"] = t["exc_secondary"]
        x = torch.cat([blocks[k].float() for k in sl], dim=1)
        rows.append(x.cpu())
        logits.append(model(t).reshape(-1).cpu())
        labels.append(batch["label"].reshape(-1).cpu())
        api_names.extend(batch.get("api_name", [""] * x.shape[0]))
        exc_names.extend(batch.get("exc_name", [""] * x.shape[0]))
    X = torch.cat(rows)
    return X, torch.cat(logits), torch.cat(labels).numpy(), api_names, exc_names


# --------------------------------------------------------------------------- shap
def run_explainer(wrapper, background, X, batch_size, nsamples, seed):
    import shap
    explainer = shap.GradientExplainer(wrapper, background)
    out = []
    t0 = time.time()
    for s in range(0, len(X), batch_size):
        sv = explainer.shap_values(X[s:s + batch_size], nsamples=nsamples, rseed=seed)
        sv = sv[0] if isinstance(sv, list) else sv
        out.append(sv.squeeze(-1) if sv.ndim == 3 else sv)
        done = min(s + batch_size, len(X))
        print(f"  {done}/{len(X)} rows  ({time.time() - t0:.0f}s)", flush=True)
    return np.concatenate(out), explainer


def importance_tables(shap_values, X, names, layout):
    mean_abs = np.abs(shap_values).mean(axis=0)
    total = mean_abs.sum() or 1.0
    group_of = {}
    i = 0
    for g, ns in layout.items():
        for _ in ns:
            group_of[i] = g
            i += 1
    feat = pd.DataFrame({
        "feature_name": names,
        "feature_group": [group_of[i] for i in range(len(names))],
        "mean_abs_shap": mean_abs,
        "mean_shap": shap_values.mean(axis=0),
        "std_shap": shap_values.std(axis=0),
        "mean_value": X.mean(axis=0),
        "percentage_importance": 100.0 * mean_abs / total,
    }).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    grp = (feat.groupby("feature_group")
           .agg(feature_count=("feature_name", "size"),
                total_abs_shap=("mean_abs_shap", "sum"),
                max_abs_shap=("mean_abs_shap", "max"))
           .reset_index().rename(columns={"feature_group": "group"}))
    grp["percentage"] = 100.0 * grp["total_abs_shap"] / (grp["total_abs_shap"].sum() or 1.0)
    grp = grp.sort_values("total_abs_shap", ascending=False).reset_index(drop=True)
    return feat, grp


# --------------------------------------------------------------------------- plots
def make_plots(out_dir, feat, grp, shap_values, X, names, labels, probs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = os.path.join(out_dir, "plots")
    os.makedirs(d, exist_ok=True)

    g = grp.sort_values("total_abs_shap")
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.barh(g["group"], g["total_abs_shap"], color="#4C72B0")
    for y, (v, pc) in enumerate(zip(g["total_abs_shap"], g["percentage"])):
        ax.text(v, y, f" {pc:.1f}%", va="center", fontsize=8)
    ax.set_xlabel("total mean |SHAP| over the group")
    ax.set_title("Feature-group share of the logit")
    fig.tight_layout(); fig.savefig(os.path.join(d, "group_importance.png"), dpi=200); plt.close(fig)

    top = feat.head(25).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 7))
    colors = ["#C44E52" if v > 0 else "#4C72B0" for v in top["mean_shap"]]
    ax.barh(top["feature_name"], top["mean_abs_shap"], color=colors)
    ax.set_xlabel("mean |SHAP|  (red = pushes towards incompatible on average)")
    ax.set_title("Top 25 features")
    ax.tick_params(axis="y", labelsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(d, "top_features.png"), dpi=200); plt.close(fig)

    idx = [names.index(n) for n in feat.head(15)["feature_name"]][::-1]
    fig, ax = plt.subplots(figsize=(8, 6))
    rng = np.random.default_rng(0)
    for y, i in enumerate(idx):
        v = X[:, i]
        v = (v - v.min()) / (v.ptp() or 1.0)
        ax.scatter(shap_values[:, i], y + rng.normal(0, 0.08, len(v)), c=v, cmap="coolwarm",
                   s=7, alpha=0.7, linewidths=0)
    ax.set_yticks(range(len(idx))); ax.set_yticklabels([names[i] for i in idx], fontsize=7)
    ax.axvline(0, color="k", lw=0.6)
    ax.set_xlabel("SHAP value (logit)")
    ax.set_title("Top 15 features, per pair (colour = feature value, blue low / red high)")
    fig.tight_layout(); fig.savefig(os.path.join(d, "beeswarm.png"), dpi=200); plt.close(fig)

    pri = feat[feat["feature_group"] == "prior"].sort_values("mean_abs_shap")
    mech = feat[feat["feature_group"] == "mech"].sort_values("mean_abs_shap")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    for ax, df, t in ((axes[0], pri, "Excipient prior"), (axes[1], mech, "Mechanism flags")):
        if len(df):
            ax.barh(df["feature_name"], df["mean_abs_shap"],
                    color=["#C44E52" if v > 0 else "#4C72B0" for v in df["mean_shap"]])
        ax.set_title(t); ax.set_xlabel("mean |SHAP|"); ax.tick_params(axis="y", labelsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(d, "prior_and_mechanism.png"), dpi=200); plt.close(fig)

    if len(set(labels)) > 1:
        cols = {g: [i for i, n in enumerate(names)
                    if feat.set_index("feature_name").loc[n, "feature_group"] == g]
                for g in grp["group"]}
        order = grp.sort_values("total_abs_shap")["group"].tolist()
        pos = np.arange(len(order))
        inc = [np.abs(shap_values[labels == 1][:, cols[g]]).sum(axis=1).mean() for g in order]
        com = [np.abs(shap_values[labels == 0][:, cols[g]]).sum(axis=1).mean() for g in order]
        fig, ax = plt.subplots(figsize=(7.5, 4.4))
        ax.barh(pos - 0.2, inc, height=0.4, label=f"incompatible (n={int((labels == 1).sum())})",
                color="#C44E52")
        ax.barh(pos + 0.2, com, height=0.4, label=f"compatible (n={int((labels == 0).sum())})",
                color="#4C72B0")
        ax.set_yticks(pos); ax.set_yticklabels(order, fontsize=8)
        ax.set_xlabel("mean total |SHAP| per pair")
        ax.set_title("Group contribution by true class")
        ax.legend(fontsize=8)
        fig.tight_layout(); fig.savefig(os.path.join(d, "class_comparison.png"), dpi=200)
        plt.close(fig)

    k = int(np.argmax(np.abs(shap_values).sum(axis=1)))
    top = np.argsort(-np.abs(shap_values[k]))[:12][::-1]
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.barh([names[i] for i in top], shap_values[k][top],
            color=["#C44E52" if shap_values[k][i] > 0 else "#4C72B0" for i in top])
    ax.axvline(0, color="k", lw=0.6)
    ax.set_xlabel("SHAP value (logit)")
    ax.set_title(f"Largest-attribution pair (row {k}, p={probs[k]:.3f}, label={int(labels[k])})")
    ax.tick_params(axis="y", labelsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(d, "waterfall_example.png"), dpi=200)
    plt.close(fig)
    return d


# --------------------------------------------------------------------------- report
def write_report(path, ctx):
    L = [f"# ARES (`dmpnn__x_maccs`) — SHAP report", "",
         f"- **Model**: `{ctx['cell']}`, ablation `{ctx['ablation']}`, seed {ctx['seed']}",
         f"- **Checkpoint**: `{ctx['ckpt']}`" + ("  **(1-epoch smoke run — not a real model)**"
                                                 if ctx["smoke"] else ""),
         f"- **Data**: `{ctx['data']}` ({ctx['split']}), {ctx['n']} pairs explained",
         f"- **Features**: {ctx['dim']} ({', '.join(f'{k} {len(v)}' for k, v in ctx['layout'].items())})",
         f"- **Explainer**: shap.GradientExplainer (expected gradients) on the logit, "
         f"{ctx['nsamples']} samples per row, background = {ctx['bg']} training rows with their "
         f"leave-own-cluster-out priors",
         f"- **Fidelity**: max |flat wrapper − model forward| = {ctx['fidelity']:.2e} "
         f"({'PASS' if ctx['fidelity_ok'] else 'FAIL'})",
         f"- **Additivity**: mean |base + Σ SHAP − logit| = {ctx['add_mean']:.4f}, "
         f"max {ctx['add_max']:.4f} (logit sd over these rows {ctx['logit_sd']:.3f})",
         f"- **Baseline (mean background logit)**: {ctx['base']:.4f} "
         f"(probability {1 / (1 + np.exp(-ctx['base'])):.2%})",
         f"- **Predictions at threshold {ctx['threshold']:.3f}**: {ctx['correct']}/{ctx['n']} correct "
         f"(TP {ctx['tp']}, TN {ctx['tn']}, FP {ctx['fp']}, FN {ctx['fn']})",
         f"- Runtime {ctx['runtime']:.0f} s on {ctx['device']}",
         "", "## 1. Feature-group share of mean |SHAP|", "",
         "| Rank | Group | Features | Total mean \\|SHAP\\| | Share |", "|---|---|---|---|---|"]
    for r, row in enumerate(ctx["grp"].itertuples(), 1):
        L.append(f"| {r} | `{row.group}` | {row.feature_count} | {row.total_abs_shap:.4f} | "
                 f"{row.percentage:.2f}% |")
    L += ["", "## 2. Top 25 features", "",
          "| Rank | Feature | Group | Mean \\|SHAP\\| | Share | Mean SHAP (+ = towards incompatible) |",
          "|---|---|---|---|---|---|"]
    for r, row in enumerate(ctx["feat"].head(25).itertuples(), 1):
        L.append(f"| {r} | `{row.feature_name}` | `{row.feature_group}` | {row.mean_abs_shap:.4f} | "
                 f"{row.percentage_importance:.2f}% | {row.mean_shap:+.4f} |")
    L += ["", "## 3. How to read this", "",
          "SHAP values explain the model's logit (log-odds of incompatible); positive pushes "
          "towards incompatible. Expected gradients is an approximation, so the additivity check "
          "above is the residual, not an error.", "",
          "`dmpnn_api` / `dmpnn_exc` are the 128 dimensions of the cross-attended D-MPNN vector. "
          "They are not individually interpretable; their group total is what matters, and it is "
          "the quantity to compare with `maccs_*`, `prior` and the flag groups.", "",
          "The chemistry flags reach the model twice, through the tower and through the head's "
          "gate, so `flags_api` / `flags_exc` carry both paths.", ""]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(L))


# --------------------------------------------------------------------------- main
def main(argv=None):
    args = parse_args(argv)
    t0 = time.time()
    ckpt_dir, is_smoke = resolve_checkpoint(args)
    if is_smoke:
        print("WARNING: explaining the 1-epoch smoke checkpoint. Numbers are meaningless; this "
              "path exists only to test the script.", flush=True)

    (model, config, paths, prior_table, pgb_norm, primary_rep, secondary_rep, device,
     lookup) = rebuild(args, ckpt_dir, args.device)

    has_secondary = secondary_rep is not None
    struct_dim = config.proj_dim
    layout = F.build_layout(struct_dim=struct_dim,
                            maccs_dim=secondary_rep.dim if has_secondary else 0,
                            n_mech=int(getattr(config, "pgb_num_mechanisms", 5)))
    if not has_secondary:
        layout.pop("maccs_api"); layout.pop("maccs_exc")
    sl = F.slices(layout)
    names = F.flat_names(layout)
    dim = F.total_dim(layout)

    data_csv = args.csv or {"train": paths.train, "val": paths.val, "heldout": paths.heldout}[args.split]
    tag = args.split if not args.csv else os.path.basename(args.csv)
    out_dir = args.out or os.path.join(RESULTS_ROOT, f"{args.ablation}_seed{args.seed}", tag)
    os.makedirs(out_dir, exist_ok=True)

    # heldout calls the label ground_truth; the dataset reads Outcome1
    df = pd.read_csv(data_csv)
    if "Outcome1" not in df.columns:
        for alt in ("ground_truth", "Outcome", "label"):
            if alt in df.columns:
                data_csv = os.path.join(out_dir, "_input_with_Outcome1.csv")
                df.rename(columns={alt: "Outcome1"}).to_csv(data_csv, index=False)
                break
        else:
            raise SystemExit(f"{data_csv} has no label column")

    print(f"model      {cell_for(V.build_settings(args.ablation)).name}  "
          f"ablation {args.ablation}  seed {args.seed}")
    print(f"checkpoint {ckpt_dir}")
    print(f"data       {data_csv}")
    print(f"features   {dim} = " + " + ".join(f"{k}:{len(v)}" for k, v in layout.items()))

    loader = make_loader(data_csv, config, prior_table, pgb_norm, primary_rep, secondary_rep)
    X, logits, labels, api_names, exc_names = extract(model, loader, device, sl, has_secondary)
    if X.shape[1] != dim:
        raise SystemExit(f"feature matrix is {X.shape[1]} wide, layout says {dim}")

    train_df = pd.read_csv(paths.train)
    train_priors = leave_cluster_out_priors(train_df, prior_table.global_rate, lookup)
    bg_loader = make_loader(paths.train, config, prior_table, pgb_norm, primary_rep, secondary_rep,
                            row_priors=train_priors)
    Xtr, _, _, _, _ = extract(model, bg_loader, device, sl, has_secondary)
    rng = np.random.default_rng(args.seed)
    pick = rng.choice(len(Xtr), size=min(args.bg_samples, len(Xtr)), replace=False)
    background = Xtr[pick].to(device)

    if args.max_samples and args.max_samples < len(X):
        keep = rng.choice(len(X), size=args.max_samples, replace=False)
        X, logits, labels = X[keep], logits[keep], labels[keep]
        api_names = [api_names[i] for i in keep]
        exc_names = [exc_names[i] for i in keep]
    X = X.to(device)

    wrapper = FlatDMPNNMaccsWrapper(model, sl, has_secondary).to(device).eval()
    fidelity, ok = check_fidelity(wrapper, X, logits.to(device))
    print(f"fidelity   max |wrapper - model| = {fidelity:.2e}  {'PASS' if ok else 'FAIL'}")
    if not ok:
        raise SystemExit("the flat wrapper does not reproduce the model; refusing to run SHAP")

    print(f"explaining {len(X)} rows, {args.nsamples} samples each")
    shap_values, explainer = run_explainer(wrapper, background, X, args.batch_size,
                                           args.nsamples, args.seed)

    with torch.no_grad():
        base = float(wrapper(background).mean())
    Xn, lg = X.detach().cpu().numpy(), logits.detach().cpu().numpy()
    resid = np.abs(base + shap_values.sum(axis=1) - lg)
    feat, grp = importance_tables(shap_values, Xn, names, layout)

    thr = 0.5
    info = os.path.join(RUNS_ROOT, f"{args.ablation}_seed{args.seed}", "run_info.json")
    if os.path.exists(info):
        thr = float(json.load(open(info)).get("threshold_from_val", 0.5))
    probs = 1.0 / (1.0 + np.exp(-lg))
    pred = (probs >= thr).astype(int)
    tp = int(((pred == 1) & (labels == 1)).sum()); tn = int(((pred == 0) & (labels == 0)).sum())
    fp = int(((pred == 1) & (labels == 0)).sum()); fn = int(((pred == 0) & (labels == 1)).sum())

    np.savez_compressed(os.path.join(out_dir, "shap_values.npz"), shap_values=shap_values,
                        features=Xn, logits=lg, probabilities=probs, labels=labels,
                        feature_names=np.array(names, dtype=object), base_value=base)
    feat.to_csv(os.path.join(out_dir, "feature_importance.csv"), index=False)
    grp.to_csv(os.path.join(out_dir, "group_importance.csv"), index=False)

    order = np.argsort(-np.abs(shap_values), axis=1)[:, :5]
    pd.DataFrame({
        "api_name": api_names, "exc_name": exc_names, "label": labels,
        "probability": probs, "prediction": pred, "logit": lg,
        "shap_sum": shap_values.sum(axis=1), "additivity_residual": resid,
        "top_features": ["; ".join(f"{names[j]}={shap_values[i, j]:+.3f}" for j in order[i])
                         for i in range(len(lg))],
    }).to_csv(os.path.join(out_dir, "predictions.csv"), index=False)

    if args.plots:
        make_plots(out_dir, feat, grp, shap_values, Xn, names, labels, probs)

    write_report(os.path.join(out_dir, "summary_report.md"), dict(
        cell=cell_for(V.build_settings(args.ablation)).name, ablation=args.ablation, seed=args.seed,
        ckpt=ckpt_dir, smoke=is_smoke, data=data_csv, split=tag, n=len(lg), dim=dim, layout=layout,
        nsamples=args.nsamples, bg=len(background), fidelity=fidelity, fidelity_ok=ok,
        add_mean=float(resid.mean()), add_max=float(resid.max()), logit_sd=float(lg.std()),
        base=base, threshold=thr, correct=tp + tn, tp=tp, tn=tn, fp=fp, fn=fn,
        runtime=time.time() - t0, device=str(device), feat=feat, grp=grp))

    print("\ngroup shares:")
    for row in grp.itertuples():
        print(f"  {row.group:12s} {row.feature_count:4d} features  {row.percentage:6.2f}%")
    print(f"\nwrote {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
