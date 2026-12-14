# ARES (`dmpnn__x_maccs`) — SHAP report

- **Model**: `dmpnn__x_maccs`, ablation `full`, seed 42
- **Checkpoint**: `C:\Users\pardhu\Desktop\versions_of_api-exc\project\checkpoints\ablations_dmpnn_maccs\full_seed42`
- **Data**: `C:\Users\pardhu\Desktop\versions_of_api-exc\project\final_project\data\splits\api_cluster\val.csv` (val), 774 pairs explained
- **Features**: 676 (dmpnn_api 128, dmpnn_exc 128, maccs_api 167, maccs_exc 167, desc_api 12, desc_exc 12, salt_api 8, salt_exc 8, flags_api 18, flags_exc 18, prior 5, mech 5)
- **Explainer**: shap.GradientExplainer (expected gradients) on the logit, 200 samples per row, background = 100 training rows with their leave-own-cluster-out priors
- **Fidelity**: max |flat wrapper − model forward| = 9.54e-07 (PASS)
- **Additivity**: mean |base + Σ SHAP − logit| = 0.1283, max 0.8727 (logit sd over these rows 1.535)
- **Baseline (mean background logit)**: -1.7590 (probability 14.69%)
- **Predictions at threshold 0.804**: 739/774 correct (TP 38, TN 701, FP 5, FN 30)
- Runtime 248 s on cuda

## 1. Feature-group share of mean |SHAP|

| Rank | Group | Features | Total mean \|SHAP\| | Share |
|---|---|---|---|---|
| 1 | `maccs_api` | 167 | 1.3155 | 27.67% |
| 2 | `dmpnn_api` | 128 | 0.9519 | 20.02% |
| 3 | `desc_api` | 12 | 0.6284 | 13.22% |
| 4 | `prior` | 5 | 0.6194 | 13.03% |
| 5 | `dmpnn_exc` | 128 | 0.5017 | 10.55% |
| 6 | `maccs_exc` | 167 | 0.2402 | 5.05% |
| 7 | `salt_api` | 8 | 0.1870 | 3.93% |
| 8 | `desc_exc` | 12 | 0.1793 | 3.77% |
| 9 | `salt_exc` | 8 | 0.0705 | 1.48% |
| 10 | `flags_api` | 18 | 0.0346 | 0.73% |
| 11 | `flags_exc` | 18 | 0.0172 | 0.36% |
| 12 | `mech` | 5 | 0.0094 | 0.20% |

## 2. Top 25 features

| Rank | Feature | Group | Mean \|SHAP\| | Share | Mean SHAP (+ = towards incompatible) |
|---|---|---|---|---|---|
| 1 | `p_exact` | `prior` | 0.5474 | 11.51% | +0.0570 |
| 2 | `api::MolLogP` | `desc_api` | 0.1198 | 2.52% | +0.0515 |
| 3 | `api::has_counterion` | `salt_api` | 0.1065 | 2.24% | +0.0329 |
| 4 | `api::NumAromaticRings` | `desc_api` | 0.1030 | 2.17% | +0.0265 |
| 5 | `api::HeavyAtomCount` | `desc_api` | 0.0697 | 1.47% | +0.0166 |
| 6 | `api::RingCount` | `desc_api` | 0.0687 | 1.44% | +0.0071 |
| 7 | `api::qed` | `desc_api` | 0.0670 | 1.41% | +0.0212 |
| 8 | `api::TPSA` | `desc_api` | 0.0594 | 1.25% | +0.0090 |
| 9 | `exc::FractionCSP3` | `desc_exc` | 0.0590 | 1.24% | +0.0011 |
| 10 | `dmpnn_api_048` | `dmpnn_api` | 0.0514 | 1.08% | +0.0109 |
| 11 | `log_n` | `prior` | 0.0482 | 1.01% | +0.0019 |
| 12 | `dmpnn_api_022` | `dmpnn_api` | 0.0482 | 1.01% | +0.0172 |
| 13 | `dmpnn_api_082` | `dmpnn_api` | 0.0441 | 0.93% | +0.0126 |
| 14 | `api::organic_heavy_atoms` | `salt_api` | 0.0366 | 0.77% | +0.0141 |
| 15 | `api::maccs_110 [[#7]~[#6]~[#8]]` | `maccs_api` | 0.0363 | 0.76% | -0.0135 |
| 16 | `api::NumHAcceptors` | `desc_api` | 0.0348 | 0.73% | -0.0079 |
| 17 | `api::maccs_115 [[CH3]~*~[CH2]~*]` | `maccs_api` | 0.0347 | 0.73% | +0.0086 |
| 18 | `api::FractionCSP3` | `desc_api` | 0.0343 | 0.72% | -0.0013 |
| 19 | `dmpnn_api_070` | `dmpnn_api` | 0.0317 | 0.67% | +0.0108 |
| 20 | `dmpnn_api_080` | `dmpnn_api` | 0.0306 | 0.64% | -0.0006 |
| 21 | `dmpnn_api_014` | `dmpnn_api` | 0.0302 | 0.63% | +0.0094 |
| 22 | `dmpnn_exc_048` | `dmpnn_exc` | 0.0301 | 0.63% | +0.0021 |
| 23 | `api::NumHDonors` | `desc_api` | 0.0299 | 0.63% | -0.0054 |
| 24 | `api::maccs_155 [*!@[CH2]!@*]` | `maccs_api` | 0.0296 | 0.62% | -0.0000 |
| 25 | `api::maccs_138 [[!#6;!#1]~[CH2]~*]` | `maccs_api` | 0.0291 | 0.61% | -0.0029 |

## 3. How to read this

SHAP values explain the model's logit (log-odds of incompatible); positive pushes towards incompatible. Expected gradients is an approximation, so the additivity check above is the residual, not an error.

`dmpnn_api` / `dmpnn_exc` are the 128 dimensions of the cross-attended D-MPNN vector. They are not individually interpretable; their group total is what matters, and it is the quantity to compare with `maccs_*`, `prior` and the flag groups.

The chemistry flags reach the model twice, through the tower and through the head's gate, so `flags_api` / `flags_exc` carry both paths.
