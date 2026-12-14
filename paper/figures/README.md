# ARES paper figures

```bash
python paper/figures/make_all.py          # all of them
python paper/figures/fig04_grid.py        # just one
```

Outputs land in `out/` as vector **PDF** (submission) and 600 dpi **PNG** (review).

## Status

| Figure | Panels | Built | Source of the numbers |
|---|---|---|---|
| 1 Corpus composition | a b c d | yes | `data/start_dataset.csv`, curation `molecule_table.csv` |
| 2 Architecture | schematic | yes | parameter counts from `run_info.json` + `summary.csv` |
| 3 Source confounding | a b c d | yes | corpus + `predictions_val.csv` |
| 4 Representation grid | a b c d | yes | 110 cells x 5 seeds via `collect_grid.load_results()` |
| 5 Final model | a b c | **partial** | `predictions_val.csv`; **(d) blocked** |
| 6 Ablation forest | single | yes | `ablations_dmpnn_maccs/summary.csv` |
| 7 External set | a b c | yes | `encoder_grid_heldout.csv`, `predictions_heldout.csv` |
| S1 Training curves | a b | yes | `training_history.json` |
| S2 Excipient prior | - | **blocked** | needs trained weights |

## What is blocked, and why

**Fig 5(d)** (learned prior trust weight `w`, and the prior term's contribution to
the logit) and **Fig S2** (prior distribution, lookup stage reached, `w` per seed)
are both read off the *trained weights*. `checkpoints/ablations_dmpnn_maccs/`
does not exist in this checkout - only a 1-epoch smoke run under
`experiments/results/ablations_dmpnn_maccs/_smoke/`, which is meaningless.

To unblock, copy from the DGX:

```
checkpoints/ablations_dmpnn_maccs/full_seed4{2,3,4,5,6}/best_model.pt
checkpoints/ablations_dmpnn_maccs/full_seed4{2,3,4,5,6}/prior_table.json
```

These panels are **left out rather than approximated** - there is no honest way to
draw a weight distribution from summary statistics.

## Two deliberate departures from the draft captions

1. **Fig 6** asks for the parameter change "on a second axis". A second y-scale is
   the most misread construction in charting, so the change is an annotated
   column instead - same information, no false correspondence between two scales.
2. **Fig 6** caption says "all 21 ablations"; there are now **24** (plus the
   baseline) after `dmpnn_parent`, `design_a` and `design_b`. Update the caption.

## Verification done

The figure code recomputes several published numbers rather than copying them,
and they agree:

* Table 2 structure-free baselines: drug LOO **0.952**, excipient **0.850**,
  rows-per-drug **0.819**, drug MW **0.759** (and **0.735** on the api_cluster
  validation rows) - all four reproduced exactly.
* Fig 7: Spearman validation vs external **+0.165** (p = 0.084); between-config
  SD **0.0312** against median within-config **0.0372**; the two ensemble errors
  are Acetazolamide+Mannitol and Phenytoin sodium+Lactose, 20/22 correct.
* Fig 5: ensemble validation PR-AUC **0.742**, matching `summary.csv`.

Note on the baselines: they must be **leave-one-out over the whole corpus**, not
train->validation. `api_cluster` is drug-cluster disjoint, so no validation drug
occurs in train and a train-fitted drug baseline is constant - it scores exactly
0.500 by construction. Rows-per-drug and molecular weight discriminate in the
*low* direction and are negated so their AUCs read above 0.5.

## Style

`style.py` holds the whole contract: Elsevier column widths, 8 pt sans, embeddable
fonts (`pdf.fonttype 42`), recessive axes, and the palette. Categorical hues are
the Okabe-Ito colour-blind-safe set in fixed order, validated for lightness band,
chroma floor, deutan/tritan adjacent separation (worst dE 11.0) and normal-vision
separation (worst dE 16.4). Magnitude uses one hue light->dark; polarity uses two
hues with a neutral grey midpoint (Fig 4a centres that midpoint on the floor).
The five seeds are drawn as recessive grey replicates, never as five identities.
