# New Ablations for `dmpnn__x_maccs`

Follow-up ablation experiments for `dmpnn__x_maccs`, weight-paired against the `full` baseline in `experiments/results/ablations_dmpnn_maccs/runs/full_seed<seed>/`.

## Planned Variants (`variants.py`)

| Name | Components | Description |
|---|---|---|
| `ablation_1` | `no_bilinear + no_mech` | Removes the bilinear interaction (`U`, `V`, and its `gate`) and the 5 SMARTS mechanism flags from `PGBHead`. |
| `no_family` | `no_family` | Removes level-2 family match from the prior lookup cascade, leaving 3 levels (`exact -> Morgan-512 Tanimoto >= 0.6 -> global`). |
| `ablation_2` | `no_bilinear + no_mech + no_family` | Combines `ablation_1` (`U`, `V`, `gate`, and 5 mechanism flags removed) with `no_family` (3-level prior lookup). |
| `ablation_3` | `ablation_2 + no_salt` | `ablation_2` with 8-value salt context removed from both towers. |
| `ablation_4` | `ablation_3 + no_desc` | `ablation_3` with 12 RDKit descriptors removed from both towers. |
| `ablation_5` | `ablation_4 + no_flags` | `ablation_4` with all 18 chemistry flags removed from both towers. |

## CLI Commands (from project root)

```bash
# List planned new ablations and trainable parameter counts (no training):
python -m experiments.ablations_dmpnn_maccs.new_ablations.run_ablation --list

# Preview the 5-seed queue without running:
python -m experiments.ablations_dmpnn_maccs.new_ablations.run_seeds --dry-run

# Run all 5 seeds (42-46) for no_family:
python -m experiments.ablations_dmpnn_maccs.new_ablations.run_seeds --ablations no_family --device cuda

# Collect MCC-primary val summary (+ held-out /22 with --reveal-heldout):
python -m experiments.ablations_dmpnn_maccs.new_ablations.collect --reveal-heldout

# Build 5-seed ensemble model, val metrics, and held-out predictions for no_family:
python -m experiments.ablations_dmpnn_maccs.new_ablations.ensemble --ablation no_family --reveal-heldout
```

## Adding More Ablations

1. Add your new design (or custom ablation function) in `variants.py` (`NEW_DESIGNS` / `ABLATIONS` + `DESCRIPTIONS`).
2. Append its name to `PLAN` in `variants.py`.
3. Add a structural/forward check in `tests/test_new_ablations_dmpnn_maccs.py`.
