# ARES (`dmpnn__x_maccs`) — SHAP report

- **Model**: `dmpnn__x_maccs`, ablation `full`, seed 42
- **Checkpoint**: `C:\Users\pardhu\Desktop\versions_of_api-exc\project\checkpoints\ablations_dmpnn_maccs\full_seed42`
- **Data**: `C:\Users\pardhu\Desktop\versions_of_api-exc\project\experiments\results\shap_dmpnn_maccs\full_seed42\heldout\_input_with_Outcome1.csv` (heldout), 22 pairs explained
- **Features**: 676 (dmpnn_api 128, dmpnn_exc 128, maccs_api 167, maccs_exc 167, desc_api 12, desc_exc 12, salt_api 8, salt_exc 8, flags_api 18, flags_exc 18, prior 5, mech 5)
- **Explainer**: shap.GradientExplainer (expected gradients) on the logit, 200 samples per row, background = 100 training rows with their leave-own-cluster-out priors
- **Fidelity**: max |flat wrapper − model forward| = 5.96e-07 (PASS)
- **Additivity**: mean |base + Σ SHAP − logit| = 0.1560, max 0.4063 (logit sd over these rows 1.574)
- **Baseline (mean background logit)**: -1.7590 (probability 14.69%)
- **Predictions at threshold 0.804**: 17/22 correct (TP 5, TN 12, FP 0, FN 5)
- Runtime 94 s on cuda

## 1. Feature-group share of mean |SHAP|

| Rank | Group | Features | Total mean \|SHAP\| | Share |
|---|---|---|---|---|
| 1 | `maccs_api` | 167 | 1.8060 | 30.74% |
| 2 | `dmpnn_api` | 128 | 1.1752 | 20.00% |
| 3 | `prior` | 5 | 0.8413 | 14.32% |
| 4 | `desc_api` | 12 | 0.8163 | 13.89% |
| 5 | `dmpnn_exc` | 128 | 0.5311 | 9.04% |
| 6 | `salt_api` | 8 | 0.2192 | 3.73% |
| 7 | `maccs_exc` | 167 | 0.2153 | 3.67% |
| 8 | `desc_exc` | 12 | 0.1559 | 2.65% |
| 9 | `salt_exc` | 8 | 0.0553 | 0.94% |
| 10 | `flags_api` | 18 | 0.0364 | 0.62% |
| 11 | `flags_exc` | 18 | 0.0141 | 0.24% |
| 12 | `mech` | 5 | 0.0092 | 0.16% |

## 2. Top 25 features

| Rank | Feature | Group | Mean \|SHAP\| | Share | Mean SHAP (+ = towards incompatible) |
|---|---|---|---|---|---|
| 1 | `p_exact` | `prior` | 0.7569 | 12.88% | +0.4878 |
| 2 | `api::MolLogP` | `desc_api` | 0.1515 | 2.58% | +0.1071 |
| 3 | `api::NumAromaticRings` | `desc_api` | 0.1266 | 2.16% | +0.0925 |
| 4 | `api::has_counterion` | `salt_api` | 0.1264 | 2.15% | +0.0863 |
| 5 | `api::HeavyAtomCount` | `desc_api` | 0.0951 | 1.62% | +0.0890 |
| 6 | `api::RingCount` | `desc_api` | 0.0891 | 1.52% | +0.0398 |
| 7 | `api::qed` | `desc_api` | 0.0843 | 1.44% | +0.0659 |
| 8 | `api::FractionCSP3` | `desc_api` | 0.0743 | 1.26% | +0.0299 |
| 9 | `dmpnn_api_022` | `dmpnn_api` | 0.0680 | 1.16% | +0.0593 |
| 10 | `api::TPSA` | `desc_api` | 0.0578 | 0.98% | +0.0358 |
| 11 | `dmpnn_api_048` | `dmpnn_api` | 0.0551 | 0.94% | +0.0281 |
| 12 | `exc::FractionCSP3` | `desc_exc` | 0.0541 | 0.92% | +0.0057 |
| 13 | `api::organic_heavy_atoms` | `salt_api` | 0.0540 | 0.92% | +0.0528 |
| 14 | `api::maccs_155 [*!@[CH2]!@*]` | `maccs_api` | 0.0522 | 0.89% | -0.0299 |
| 15 | `dmpnn_api_082` | `dmpnn_api` | 0.0487 | 0.83% | +0.0432 |
| 16 | `dmpnn_api_014` | `dmpnn_api` | 0.0464 | 0.79% | +0.0366 |
| 17 | `api::NumHDonors` | `desc_api` | 0.0435 | 0.74% | -0.0089 |
| 18 | `dmpnn_api_059` | `dmpnn_api` | 0.0431 | 0.73% | +0.0189 |
| 19 | `api::maccs_115 [[CH3]~*~[CH2]~*]` | `maccs_api` | 0.0429 | 0.73% | +0.0159 |
| 20 | `dmpnn_exc_048` | `dmpnn_exc` | 0.0427 | 0.73% | +0.0266 |
| 21 | `log_n` | `prior` | 0.0412 | 0.70% | +0.0118 |
| 22 | `api::maccs_110 [[#7]~[#6]~[#8]]` | `maccs_api` | 0.0407 | 0.69% | +0.0054 |
| 23 | `api::NumHAcceptors` | `desc_api` | 0.0405 | 0.69% | -0.0292 |
| 24 | `dmpnn_api_112` | `dmpnn_api` | 0.0388 | 0.66% | +0.0312 |
| 25 | `dmpnn_api_080` | `dmpnn_api` | 0.0368 | 0.63% | +0.0262 |

## 3. How to read this

SHAP values explain the model's logit (log-odds of incompatible); positive pushes towards incompatible. Expected gradients is an approximation, so the additivity check above is the residual, not an error.

`dmpnn_api` / `dmpnn_exc` are the 128 dimensions of the cross-attended D-MPNN vector. They are not individually interpretable; their group total is what matters, and it is the quantity to compare with `maccs_*`, `prior` and the flag groups.

The chemistry flags reach the model twice, through the tower and through the head's gate, so `flags_api` / `flags_exc` carry both paths.
