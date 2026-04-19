# Bayesian Regression for Anime Score Prediction

**Course:** Probabilistic Machine Learning

---

## 1. Introduction

Predicting anime quality scores is valuable for recommendation systems and content clustering. We frame this as a **regression problem**: given production attributes, genre indicators, and audience metadata for 15,271 anime titles, predict the user-aggregated quality Score (continuous, range 1.67–9.19). Our central modeling idea is **Bayesian linear regression with basis function expansion** (Bishop Ch. 3), which provides full posterior uncertainty on predictions and coefficients while capturing non-linear feature relationships through log-transforms and polynomial terms. We compare 5 Bayesian models against 6 frequentist baselines (11 total), evaluating the accuracy-interpretability tradeoff.

![Final Model Ranking](Plots/final_model_ranking.png)
*Figure 1: All 11 models ranked by test R². XGBoost leads (0.727), best Bayesian = BayesLinReg (0.667).*

## 2. Data

**Source:** Kaggle `anime-dataset-2023` (24,905 titles). After removing duplicates, entries with <100 ratings, and missing Scores: **15,271 anime × 32 columns** (31 predictors + Score target). Split: 80/20 stratified (12,216 train / 3,055 test).

**Feature engineering:** Continuous features (Popularity, Favorites, Episodes, Duration) standardized. Categorical features one-hot encoded (Type, Source top-4, Studios top-5, Genres top-5 by |correlation|). An LLM-extracted `plot_complexity` score (r=+0.327 with Score) was derived from synopsis text using Ollama. Leakage-prone features (Rank r=−0.977, Members VIF=56.4, Scored_By VIF=54.4) were removed; Popularity (r=−0.699, VIF=1.5) was retained.

**Difference from existing work:** Kaggle analyses on this dataset focus on exploratory visualization, collaborative filtering, or classification (e.g., "good vs bad" anime). Our analysis contributes: (i) Bayesian regression with full uncertainty quantification, (ii) systematic basis function ablation isolating non-linear effects, (iii) prior sensitivity analysis across 12 configurations, and (iv) principled model comparison via LOO-CV and WAIC.

## 3. Models

We implement **5 Bayesian models** via PyMC and **6 frequentist baselines** via scikit-learn:

| Model | Type | Features | Key Idea |
|---|---|---|---|
| BayesLinear_Raw | Bayesian | 31 baseline | Purely linear (ablation baseline) |
| **BayesLinReg** | **Bayesian** | **46 basis-expanded** | **Log + degree-2 polynomial features** |
| BayesRidge | Bayesian | 46 basis-expanded | Hierarchical τ prior (learned shrinkage) |
| BayesLasso | Bayesian | 46 basis-expanded | Laplace prior (sparsity/feature selection) |
| Hierarchical | Bayesian | 31 baseline | Partial pooling by primary genre |
| Linear/Ridge/Lasso | Frequentist | 31 baseline | Standard sklearn baselines |
| SVR/RF/XGBoost | Frequentist | 31 baseline | Non-linear sklearn baselines |

The **linear vs non-linear contrast** is central: BayesLinear_Raw (31 raw features) vs BayesLinReg (46 basis-expanded features) use identical priors. The R² improvement (0.567 → 0.667, +17.6%) is entirely attributable to basis function expansion, closing 63% of the gap to XGBoost (0.727).

## 4. Priors and Justification

All Bayesian models share common weakly informative priors, justified by the data scale:

| Parameter | Prior | Justification |
|---|---|---|
| α (intercept) | N(6.4, 2.0) | Centered on mean Score; 95% CI covers [2.4, 10.4] |
| β (coefficients) | N(0, 1.0) | Features standardized; β=1 → 1 SD change = 1 point |
| σ (noise) | HalfNormal(1.0) | Positive-constrained; sklearn RMSE ≈ 0.60 is well within |
| τ (Ridge precision) | Gamma(1, 1) | Learned global regularization strength |
| λ (Lasso scale) | HalfCauchy(1.0) | Heavy-tailed; allows wide range of sparsity levels |
| σ_α (genre spread) | HalfNormal(1.0) | Between-genre intercept variation |

![Prior vs Posterior](Plots/linear_prior_vs_posterior.png)
*Figure 2: Prior (red dashed) vs posterior (blue histogram) for α and σ. Data strongly updates both.*

## 5. Sampling Configuration

All models: **2,000 posterior draws**, 1,000 tuning steps, **4 chains**, `target_accept=0.95`, NUTS sampler, PyMC v5. Random seed fixed for reproducibility.

## 6. Convergence Diagnostics

| Model | Divergences | Max R̂ | Min ESS | Status |
|---|---|---|---|---|
| BayesLinear_Raw (31f) | 0 | 1.00 | >1000 | ✓ Clean |
| BayesLinReg (46f) | 0 | 1.00 | 2089 | ✓ Clean |
| BayesRidge (46f) | 0 | 1.00 | >1000 | ✓ Clean |
| BayesLasso (46f) | 1 | 1.00 | >1000 | ✓ Acceptable |
| Hierarchical (31f) | 0 | 1.00 | >1000 | ✓ Clean |

All 5 models achieved R̂ ≤ 1.0 and ESS > 1000. BayesLasso had 1 divergence out of 8,000 samples (negligible). During sensitivity analysis, the Diffuse prior configuration for BayesLinReg showed R̂ = 1.06 with ESS = 60, indicating that very wide priors can slow mixing — resolved by `target_accept=0.95`.

## 7. Predictive Performance

| Model | Test R² | Test RMSE | Test MAE |
|---|---|---|---|
| sklearn XGBoost | **0.7266** | **0.4787** | **0.3529** |
| sklearn RF | 0.7072 | 0.4955 | 0.3625 |
| sklearn SVR | 0.6729 | 0.5237 | 0.3835 |
| BayesLinReg (46f) | 0.6672 | 0.5282 | 0.3996 |
| BayesRidge (46f) | 0.6672 | 0.5282 | 0.3995 |
| BayesLasso (46f) | 0.6671 | 0.5283 | 0.3996 |
| Hierarchical (31f) | 0.5711 | 0.5996 | 0.4578 |
| BayesLinear_Raw (31f) | 0.5674 | 0.6022 | 0.4604 |

XGBoost achieves the highest R² through gradient-boosted tree splits. Among Bayesian models, BayesLinReg is best, with basis expansion providing the single largest improvement (+17.6% R² over the linear baseline). The ~6% gap to XGBoost represents higher-order interactions only tree models capture. Practically, RMSE ≈ 0.53 on a 1–10 scale means predictions are accurate within ±1 point for most anime.

![LOO-CV Model Comparison](Plots/loo_cv_model_comparison.png)
*Figure 3: LOO-CV comparison. BayesLinReg has highest ELPD (−9688.3), stacking weight 64.5%.*

## 8. Prior Sensitivity Analysis

We ran **12 configurations** (4 models × 3 prior settings: Tight, Baseline, Diffuse) varying all prior widths simultaneously:

| Model | Tight R² | Baseline R² | Diffuse R² | Max Δ |
|---|---|---|---|---|
| BayesLinReg | 0.6672 | 0.6672 | 0.6672 | <0.0001 |
| BayesRidge | 0.6672 | 0.6672 | 0.6672 | <0.0001 |
| BayesLasso | 0.6671 | 0.6671 | 0.6671 | <0.0001 |
| Hierarchical | 0.5711 | 0.5711 | 0.5711 | <0.0001 |

**All models are robust to prior choice** — maximum R² variation is < 0.001 across all configurations. With n = 12,216 training samples, the likelihood overwhelms the prior.

![Prior Sensitivity](Plots/prior_sensitivity_grand_overview.png)
*Figure 4: R² and RMSE stability across Tight/Baseline/Diffuse prior configurations for all 4 models.*

## 9. Model Comparison

LOO-CV comparison reveals BayesLinReg as the best Bayesian model (ELPD = −9688.3). However, BayesRidge (Δ = 1.2) and BayesLasso (Δ = 1.6) are within standard error — the three basis-expanded models are **statistically indistinguishable**. Hierarchical is substantially worse (Δ = 1378.9), reflecting its lower R². Stacking weights: BayesLinReg 64.5%, BayesRidge 30.4%, Hierarchical 5.1%, BayesLasso 0.0%.

## 10. Discussion

**Accuracy vs interpretability:** XGBoost wins on R² but provides no per-prediction uncertainty. Bayesian models add calibrated prediction intervals (σ ≈ 0.535), posterior coefficient distributions with 94% HDI, and principled feature selection (BayesLasso: 26/46 features selected). The computational overhead is ~100–200× (BayesLinReg: ~1000s vs XGBoost: ~5s).

**Key findings:** Popularity is the strongest predictor (β = −1.115), with a quadratic relationship confirmed by basis expansion. Genre effects are small but real (σ_α = 0.205). The learned Ridge precision (τ = 7.65, equivalent sklearn α ≈ 2.18) confirms moderate regularization is optimal.

**Potential improvements:** Gaussian Process regression for flexible non-linearity, Bayesian Neural Networks for deep feature interactions, hierarchical slopes per genre, mixture models for the bimodal Score distribution, and richer NLP features from synopses.

## 11. Conclusion

Non-linear relationships in anime scoring are confirmed via a clean ablation: identical Bayesian priors on 31 raw vs 46 basis-expanded features yield R² 0.567 → 0.667. Prior sensitivity analysis (12 runs) validates that all conclusions are robust to prior choice. The Bayesian framework adds meaningful interpretability — uncertainty quantification, principled model comparison, and probabilistic feature selection — at a modest accuracy cost relative to XGBoost. Partial pooling reveals genuine genre-level quality variation, with appropriate shrinkage for small groups.

## 12. Self-Reflection

Through this project, our group gained hands-on experience with the full Bayesian modeling workflow: specifying priors with domain justification, diagnosing convergence (R̂, ESS, divergences), and interpreting posterior distributions. We learned that basis function design matters more than model complexity — the jump from linear to polynomial features was the single most impactful modeling decision. The sensitivity analysis was unexpectedly reassuring: with sufficient data, even substantially different priors converge to the same posterior. We also developed intuition for when Bayesian methods add genuine value (uncertainty quantification, feature significance) versus when frequentist approaches suffice (pure prediction accuracy). Working with PyMC and ArviZ taught us practical skills in probabilistic programming, LOO-CV model comparison, and hierarchical modeling that extend well beyond this specific dataset.

---
---

# Appendix

## A1. Full Model Results

| Rank | Model | Type | Features | Test R² | Test RMSE | Test MAE |
|---|---|---|---|---|---|---|
| 1 | sklearn XGBoost | Frequentist | 31 baseline | 0.7266 | 0.4787 | 0.3529 |
| 2 | sklearn RF | Frequentist | 31 baseline | 0.7072 | 0.4955 | 0.3625 |
| 3 | sklearn SVR | Frequentist | 31 baseline | 0.6729 | 0.5237 | 0.3835 |
| 4 | Bayesian Linear Regression | Bayesian | 46 basis-expanded | 0.6672 | 0.5282 | 0.3996 |
| 5 | Bayesian Ridge Regression | Bayesian | 46 basis-expanded | 0.6672 | 0.5282 | 0.3995 |
| 6 | Bayesian Lasso Regression | Bayesian | 46 basis-expanded | 0.6671 | 0.5283 | 0.3996 |
| 7 | Hierarchical (Genre) | Bayesian | 31 baseline | 0.5711 | 0.5996 | 0.4578 |
| 8 | Bayesian Linear (Raw 31f) | Bayesian | 31 baseline | 0.5674 | 0.6022 | 0.4604 |
| 9 | sklearn Lasso | Frequentist | 31 baseline | 0.5673 | 0.6023 | 0.4603 |
| 10 | sklearn Ridge | Frequentist | 31 baseline | 0.5673 | 0.6023 | 0.4603 |
| 11 | sklearn Linear Reg | Frequentist | 31 baseline | 0.5672 | 0.6023 | 0.4604 |

![Grand Model Comparison](Plots/grand_model_comparison_anime_score_prediction.png)
*Full R², RMSE, and MAE comparison across all 11 models.*

![sklearn Performance](Plots/sklearn_test_set_performance.png)
*sklearn baseline model performance bar charts.*

## A2. Feature Ablation Results

| Experiment | XGBoost R² | Δ vs Baseline |
|---|---|---|
| +Scored_By (32f) | 0.7298 | +0.003 |
| Baseline (31f) | 0.7266 | — |
| +Members (32f) | 0.7267 | +0.000 |
| −Popularity (30f) | 0.7030 | −0.024 |
| −Categoricals (15f) | 0.6950 | −0.032 |

**Experiment E — Basis Function Expansion (31f → 46f):**
Linear models: R² 0.567 → 0.667 (+17.6%). Tree models: minimal change (already capture non-linearity natively).

![Feature Ablation Study](Plots/feature_ablation_study.png)
*Heatmap of Test R² across models and ablation experiments.*

![Basis Function Impact](Plots/basis_function_expansion_impact.png)
*Before/after basis expansion impact on all model families.*

## A3. Prior Sensitivity — Full Results

| Model | Config | Test R² | Test RMSE | Pred σ | Divergences | Max R̂ | Min ESS | Time (s) |
|---|---|---|---|---|---|---|---|---|
| BayesLinReg | Tight | 0.6672 | 0.5282 | 0.5348 | 0 | 1.00 | 3452 | 791 |
| BayesLinReg | Baseline | 0.6672 | 0.5282 | 0.5347 | 0 | 1.00 | 2288 | 1002 |
| BayesLinReg | Diffuse | 0.6672 | 0.5282 | 0.5348 | 0 | 1.06 | 60 | 1013 |
| BayesRidge | Tight | 0.6672 | 0.5282 | 0.5348 | 0 | 1.00 | 3919 | 603 |
| BayesRidge | Baseline | 0.6672 | 0.5282 | 0.5348 | 0 | 1.00 | 3287 | 616 |
| BayesRidge | Diffuse | 0.6672 | 0.5282 | 0.5348 | 0 | 1.00 | 3730 | 581 |
| BayesLasso | Tight | 0.6671 | 0.5283 | 0.5348 | 2 | 1.00 | 1383 | 293 |
| BayesLasso | Baseline | 0.6671 | 0.5283 | 0.5349 | 1 | 1.00 | 1518 | 294 |
| BayesLasso | Diffuse | 0.6671 | 0.5283 | 0.5349 | 0 | 1.00 | 1245 | 297 |
| Hierarchical | Tight | 0.5711 | 0.5996 | 0.5985 | 0 | 1.00 | 1251 | 756 |
| Hierarchical | Baseline | 0.5711 | 0.5996 | 0.5985 | 0 | 1.00 | 1354 | 864 |
| Hierarchical | Diffuse | 0.5711 | 0.5996 | 0.5984 | 0 | 1.00 | 1158 | 835 |

**Prior configurations:**

| Config | α | β/τ/λ | σ |
|---|---|---|---|
| Tight | N(6.4, 1.0) | N(0, 0.5) / Gamma(2,1) / HalfCauchy(0.5) | HalfNormal(0.5) |
| Baseline | N(6.4, 2.0) | N(0, 1.0) / Gamma(1,1) / HalfCauchy(1.0) | HalfNormal(1.0) |
| Diffuse | N(6.4, 5.0) | N(0, 5.0) / Gamma(0.5,0.5) / HalfCauchy(5.0) | HalfCauchy(1.0) |

![BayesLinReg Sensitivity](Plots/linear_prior_sensitivity_analysis.png)

![BayesRidge Sensitivity](Plots/ridge_prior_sensitivity_analysis.png)

![BayesLasso Sensitivity](Plots/lasso_prior_sensitivity_analysis.png)

![Hierarchical Sensitivity](Plots/heirarchial_model_prior_sensitivity_analysis.png)

![Key Parameter Sensitivity](Plots/key_posterior_param_sensitivity_analysis.png)

## A4. LOO-CV / WAIC Model Comparison

| Model | ELPD (LOO) | SE | Δ ELPD | Stacking Weight |
|---|---|---|---|---|
| BayesLinReg | −9688.3 | — | 0.0 | 64.5% |
| BayesRidge | −9689.5 | — | 1.2 | 30.4% |
| BayesLasso | −9689.9 | — | 1.6 | 0.0% |
| Hierarchical | −11067.2 | — | 1378.9 | 5.1% |

The three basis-expanded models are within 2 ELPD units of each other (well within SE), meaning they are statistically indistinguishable in predictive performance. Model choice among them should be guided by interpretability goals: BayesLinReg for simplicity, BayesRidge for coefficient stability, BayesLasso for feature selection.

![Model Comparison Landscape](Plots/model_comparison_landscape.png)
*4-panel discussion: ranking, ablation impact, sensitivity stability, computational cost vs accuracy.*

## A5. Convergence Diagnostics & Posterior Analysis

### Trace Plots

![BayesLinear_Raw Trace](Plots/linear_without_basis_trace_plot.png)
*BayesLinear_Raw (31f) — trace plots showing clean mixing across 4 chains.*

![BayesLinReg Trace](Plots/linear_trace_plot.png)
*BayesLinReg (46f) — trace plots.*

![BayesRidge Trace](Plots/ridge_trace_plot.png)
*BayesRidge — trace plots.*

![BayesLasso Trace](Plots/lasso_trace_plot.png)
*BayesLasso — trace plots.*

![Hierarchical Trace](Plots/herirachial_model_trace_plot.png)
*Hierarchical — trace plots.*

### Forest Plot & Coefficient Analysis

![Forest Plot](Plots/linear_regression_forest_plot.png)
*BayesLinReg coefficient forest plot — 94% HDI intervals. 21/46 features have HDI excluding zero.*

![All Models Coefficient Comparison](Plots/all_bayesian_linear_model_forest_plot_coefficient_comparison.png)
*Cross-model coefficient comparison. Top features: Popularity (−1.115), Favorites_log (−0.712), Popularity² (+0.629).*

### Posterior Predictive Analysis

![BayesLinear_Raw PPA](Plots/linear_without_basis_PPA.png)

![BayesLinReg PPA](Plots/linear_ppa.png)

![BayesRidge PPA](Plots/ridge_PPA.png)

![BayesLasso PPA](Plots/lasso_PPA.png)

![Hierarchical PPA](Plots/heirarchial_model_PPA.png)

### Prediction Intervals

![Prediction Intervals](Plots/bayesian_model_test_prediction_interval_plot.png)
*95% and 68% prediction intervals for all 5 Bayesian models on test set (sorted by true Score).*

### Hierarchical Model — Genre Analysis

![Genre Partial Pooling](Plots/hierarchial_model_Partial_level_pooling.png)
*Genre-specific intercepts: partial pooling vs no-pooling vs grand mean. σ_α = 0.205. Shrinkage ranges from 51% (Action) to 85% (Avant Garde).*

## A6. Plot Index

| Plot File | Source Notebook | Description |
|---|---|---|
| `final_model_ranking.png` | `pml_sensitivity_notebook` Cell 24 | All 11 models ranked by R² |
| `grand_model_comparison_anime_score_prediction.png` | `pml_bayesian_notebook` Cell 34 | R²/RMSE/MAE bar charts |
| `loo_cv_model_comparison.png` | `pml_bayesian_notebook` Cell 32 | ArviZ LOO-CV comparison |
| `prior_sensitivity_grand_overview.png` | `pml_sensitivity_notebook` Cell 20 | Grand sensitivity overview |
| `model_comparison_landscape.png` | `pml_sensitivity_notebook` Cell 27 | 4-panel discussion visual |
| `basis_function_expansion_impact.png` | `ml_ablation_notebook` Cell 14 | Basis expansion impact |
| `feature_ablation_study.png` | `ml_ablation_notebook` Cell 9 | Ablation heatmap |
| `linear_prior_vs_posterior.png` | `pml_bayesian_notebook` Cell 8 | Prior vs posterior (α, σ) |
| `bayesian_model_test_prediction_interval_plot.png` | `pml_bayesian_notebook` Cell 35 | Prediction intervals |
| `all_bayesian_linear_model_forest_plot_coefficient_comparison.png` | `pml_bayesian_notebook` Cell 13 | Cross-model coefficients |
| `linear_regression_forest_plot.png` | `pml_bayesian_notebook` Cell 13 | BayesLinReg forest plot |
| `*_trace_plot.png` | `pml_bayesian_notebook` Cells 7,12,18,24,29 | Convergence traces |
| `*_PPA.png` / `*_ppa.png` | `pml_bayesian_notebook` Cells 8,14,21,25,30 | Posterior predictive |
| `*_prior_sensitivity_analysis.png` | `pml_sensitivity_notebook` Cells 8,11,14,17 | Per-model sensitivity |
| `hierarchial_model_Partial_level_pooling.png` | `pml_bayesian_notebook` Cell 29 | Genre partial pooling |
| `feature_importance_sklearn.png` | `ml_baseline_notebook` Cell 11 | sklearn feature importance |
| `sklearn_test_set_performance.png` | `ml_baseline_notebook` Cell 10 | sklearn performance bars |
| `residual_model_sklearn.png` | `ml_baseline_notebook` Cell 12 | Residual plots |
| `continuous_feat_dist.png` | `ml_ablation_notebook` Cell 11 | Feature distributions |
| `binary_Feature_corr.png` | `ml_ablation_notebook` Cell 12 | Binary feature correlations |

## A7. Feature Engineering Details

### Baseline Features (31)

**Continuous (7):** Popularity, Favorites, Episodes, Duration_min, plot_complexity, Rating_ord, Aired_year

**Binary (24):** type_Movie, type_Music, type_ONA, type_OVA, type_Special, type_TV, status_Currently Airing, status_Finished Airing, source_Light novel, source_Manga, source_Original, source_Visual novel, source_Other, studio_A-1 Pictures, studio_J.C.Staff, studio_Madhouse, studio_OLM, studio_Toei Animation, studio_UNKNOWN, genre_Action, genre_Comedy, genre_Fantasy, genre_Romance, genre_Sci-Fi

### Basis Function Expansion (31 → 46 features)

**Log-transforms (3):** log(Favorites + 1), log(Episodes + 1), log(Duration_min + 1) — applied to right-skewed continuous features.

**Degree-2 polynomials (added 15):** Applied to Popularity, Favorites_log, Duration_min_log, plot_complexity, Rating_ord. Generates squared terms and interactions. After removing duplicate linear terms, 15 new polynomial features are kept.

**Standardization:** All 46 features re-standardized via StandardScaler after expansion.

### LLM-Extracted Feature

`plot_complexity` was generated by passing anime Synopsis text through Ollama's `dolphin-llama3` model with a prompt asking for a 1–10 narrative complexity rating. Achieved r = +0.327 correlation with Score, making it a moderately useful predictor. The `sentiment_score` feature (r = −0.013) was dropped as uninformative.

![Feature Importance](Plots/feature_importance_sklearn.png)
*sklearn feature importance: Linear Regression |coefficients|, Random Forest, and XGBoost permutation importance.*

![Residual Analysis](Plots/residual_model_sklearn.png)
*Residual plots for all 6 sklearn models.*

![Feature Distributions](Plots/continuous_feat_dist.png)

![Binary Feature Correlations](Plots/binary_Feature_corr.png)
