# SHAP analysis of ARES (`dmpnn__x_maccs`)

```bash
# the final model, on the validation split
python -m experiments.shap_dmpnn_maccs.run_shap --split val --seed 42

# the 22 external pairs
python -m experiments.shap_dmpnn_maccs.run_shap --split heldout --seed 42

# an ablation, or another seed
python -m experiments.shap_dmpnn_maccs.run_shap --split val --ablation no_mech --seed 43

# your own pairs (needs API_Smiles, Excipient_Smiles and a label column)
python -m experiments.shap_dmpnn_maccs.run_shap --csv my_pairs.csv
```

Run from the project root, with the environment that trains the model (the one holding torch,
rdkit, chemprop and shap).

## What it needs

A trained checkpoint folder, by default

```
checkpoints/ablations_dmpnn_maccs/<ablation>_seed<seed>/
    best_model.pt  prior_table.json  pgb_norm_stats.npz
```

written by `python -m experiments.ablations_dmpnn_maccs.run_ablation --ablation full --seed 42`.
Point `--checkpoint` elsewhere if the folder came from another machine. If nothing is found the
script says so and stops rather than explaining an untrained model.

`--allow-smoke` accepts the one-epoch `_smoke` checkpoint. That exists only to test this script;
every number it produces is meaningless and the report says so at the top.

## What it explains

The model is rebuilt exactly as the ablation harness built it — same seed, config,
representations, encoder, normalisation statistics and prior table — and each pair is flattened
into 676 features:

| group | size | what it is |
|---|---|---|
| `dmpnn_api`, `dmpnn_exc` | 128 each | the cross-attended, CLS-pooled D-MPNN vector |
| `maccs_api`, `maccs_exc` | 167 each | MACCS keys, named with their SMARTS |
| `desc_api`, `desc_exc` | 12 each | normalised physicochemical descriptors |
| `salt_api`, `salt_exc` | 8 each | salt context |
| `flags_api`, `flags_exc` | 18 each | chemistry flags (tower **and** head gate) |
| `prior` | 5 | excipient incompatibility prior |
| `mech` | 5 | pair-level mechanism flags |

The structural columns are the vectors the model itself produced for that pair, so the graph
branch can be weighed against MACCS, the prior and the flags on one scale. The 128 dimensions are
not individually meaningful; read the group total.

Attribution is `shap.GradientExplainer` (expected gradients) on the **logit**, against a
background of training rows carrying the leave-own-cluster-out priors they had during training.
Positive SHAP pushes towards *incompatible*.

## Two checks the run performs

1. **Fidelity.** The flat wrapper must reproduce `model(batch)` to within 1e-4 before any SHAP
   value is computed; otherwise the run stops. Observed: ~5e-07.
2. **Additivity.** Expected gradients is approximate, so `base + Σ SHAP − logit` is reported as a
   residual. It shrinks with `--nsamples`: about 0.18 at 30 samples, 0.056 at the default 200,
   against a logit spread of ~0.97.

An ablation that removes a block shows exactly 0.00% for it — a useful sanity check, and the
reason `design_b` reports zero for descriptors, salt, flags and mechanisms.

## Outputs

`experiments/results/shap_dmpnn_maccs/<ablation>_seed<seed>/<split>/`

| file | contents |
|---|---|
| `summary_report.md` | the readable summary: group shares, top 25 features, all the checks |
| `feature_importance.csv` | one row per feature: mean \|SHAP\|, mean SHAP, share, mean value |
| `group_importance.csv` | one row per group |
| `predictions.csv` | per pair: probability, prediction, label, residual, top 5 features |
| `shap_values.npz` | `shap_values`, `features`, `logits`, `labels`, `feature_names`, `base_value` |
| `plots/` | group importance, top features, beeswarm, prior and mechanism, class comparison, one example |

## Cost

On one GPU, 774 validation pairs at the default 200 samples take roughly two minutes, most of it
the one-off pass that builds the background from the 2,770 training rows. `--max_samples` and
`--nsamples` trade accuracy for time.

## Files

| file | role |
|---|---|
| `features.py` | the 676-feature layout, and the feature names (MACCS SMARTS, descriptor and flag names) |
| `wrapper.py` | the flat-input view of the model, and the fidelity check |
| `run_shap.py` | rebuild, extract, explain, tabulate, plot, report |
