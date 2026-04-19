## Plan: PML Project Report (3-page MD + Appendix)

Write a single `report.md` covering all 12 checklist points in ~3 pages with 4-5 key plots, plus a detailed appendix.

**Steps**

### Page 1: Introduction + Data + Models

1. **§1 Introduction** (checklist #1): Motivation — predicting anime quality scores for recommendation/clustering. Problem — regression on 31 features (15,271 anime). Modeling idea — Bayesian linear regression with basis function expansion to capture non-linearities, with full uncertainty quantification. **Plot: Grand Model Ranking bar chart** (all 11 models).
2. **§2 Data** (#2): Kaggle `anime-dataset-2023`, 24,905 → 15,271 after cleaning, 31 features + Score target. LLM-extracted `plot_complexity` feature. Leakage handling. How this differs from existing work: Kaggle analyses focus on recommendation/classification; we do Bayesian regression with uncertainty, prior sensitivity, and principled model comparison via LOO-CV.
3. **§3 Models** (#3): 5 Bayesian models (BayesLinear_Raw 31f linear, BayesLinReg 46f non-linear, BayesRidge, BayesLasso, Hierarchical by genre) + 6 sklearn baselines. Linear vs non-linear contrast as central ablation.

### Page 2: Priors + Sampling + Convergence + Performance

4. **§4 Priors** (#4): Compact table of priors for all 5 models. Justification: α centered on mean Score 6.4, β weakly informative on standardized features, σ HalfNormal. **Plot: Prior vs Posterior overlay** (α, σ).
5. **§5 Sampling** (#5): 2000 draws, 1000 tune, 4 chains, `target_accept=0.95`, NUTS, PyMC v5.
6. **§6 Convergence** (#6): Summary table (R-hat ≤ 1.0, ESS > 1000, 0-2 divergences across all 17 runs). BayesLinReg Diffuse had R-hat=1.06 → noted, resolved with `target_accept=0.95`.
7. **§7 Performance** (#7): Key metrics table (XGBoost 0.727, BayesLinReg 0.667, BayesLinear_Raw 0.567). Basis expansion closes 63% of Linear→XGBoost gap. **Plot: LOO-CV comparison.**

### Page 3: Sensitivity + Comparison + Discussion + Conclusion + Reflection

8. **§8 Sensitivity** (#8): 12 runs (4 models × 3 prior configs), R² variation < 0.001. Data (n=12,216) overwhelms prior. **Plot: Sensitivity R² stability bars.**
9. **§9 Model Comparison** (#9): LOO-CV results — BayesLinReg best (ELPD -9688.3), stacking weight 64.5%. Basis-expanded models statistically indistinguishable. Hierarchical far behind.
10. **§10 Discussion** (#10): XGBoost wins accuracy but no uncertainty. Bayesian adds calibrated predictions (σ≈0.535), principled feature selection (21/46 HDI excl. zero), learned regularization. ~100-200× computational overhead. Improvements: GP, BNN, hierarchical slopes.
11. **§11 Conclusion** (#11): Non-linearities confirmed via ablation, prior robustness validated, Bayesian framework adds interpretability at modest accuracy cost, genre effects small but real.
12. **§12 Self-reflection** (#12): Group learned Bayesian workflow (PyMC/ArviZ), basis function impact, sensitivity analysis, LOO/WAIC comparison, accuracy-interpretability tradeoff.

### Appendix (no page limit, detailed)
- A1: Full 11-model results table with all metrics
- A2: Feature ablation experiment results
- A3: Prior sensitivity full results (12 runs)
- A4: LOO-CV / WAIC detailed comparison + stacking weights
- A5: Convergence diagnostics for all runs
- A6: Plot index (which notebook cell has which visualization)
- A7: Feature engineering details (basis expansion, LLM features, encoding)

**Plots in main report** (4, embedded from `Plots/`)
1. `Plots/final_model_ranking.png` — §1 Introduction (all 11 models ranked by R²)
2. `Plots/linear_prior_vs_posterior.png` — §4/5 Priors & Sampling (α, σ prior vs posterior overlay)
3. `Plots/loo_cv_model_comparison.png` — §7/9 Performance & Model Comparison (LOO-CV ELPD ranking)
4. `Plots/prior_sensitivity_grand_overview.png` — §8 Sensitivity (R² stability across prior configs)

**Appendix plots** (embedded from `Plots/`)
- `Plots/grand_model_comparison_anime_score_prediction.png` — A1: Full R²/RMSE/MAE bar charts
- `Plots/basis_function_expansion_impact.png` — A2: Before/after basis expansion
- `Plots/feature_ablation_study.png` — A2: Ablation heatmap
- `Plots/model_comparison_landscape.png` — A4: Discussion 4-panel (ranking, ablation, sensitivity, cost)
- `Plots/bayesian_model_test_prediction_interval_plot.png` — A5: Prediction intervals all 5 Bayesian models
- `Plots/all_bayesian_linear_model_forest_plot_coefficient_comparison.png` — A5: Forest plot coefficient HDIs
- `Plots/linear_regression_forest_plot.png` — A5: BayesLinReg forest plot detail
- `Plots/linear_without_basis_trace_plot.png` — A5: BayesLinear_Raw convergence trace
- `Plots/linear_trace_plot.png` — A5: BayesLinReg convergence trace
- `Plots/ridge_trace_plot.png` — A5: BayesRidge convergence trace
- `Plots/lasso_trace_plot.png` — A5: BayesLasso convergence trace
- `Plots/herirachial_model_trace_plot.png` — A5: Hierarchical convergence trace
- `Plots/linear_without_basis_PPA.png` — A5: BayesLinear_Raw posterior predictive
- `Plots/linear_ppa.png` — A5: BayesLinReg posterior predictive
- `Plots/ridge_PPA.png` — A5: BayesRidge posterior predictive
- `Plots/lasso_PPA.png` — A5: BayesLasso posterior predictive
- `Plots/heirarchial_model_PPA.png` — A5: Hierarchical posterior predictive
- `Plots/hierarchial_model_Partial_level_pooling.png` — A5: Genre intercepts & shrinkage
- `Plots/linear_prior_sensitivity_analysis.png` — A3: BayesLinReg sensitivity detail
- `Plots/ridge_prior_sensitivity_analysis.png` — A3: BayesRidge sensitivity detail
- `Plots/lasso_prior_sensitivity_analysis.png` — A3: BayesLasso sensitivity detail
- `Plots/heirarchial_model_prior_sensitivity_analysis.png` — A3: Hierarchical sensitivity detail
- `Plots/key_posterior_param_sensitivity_analysis.png` — A3: Key parameter sensitivity overlay
- `Plots/feature_importance_sklearn.png` — A7: sklearn feature importance (LinReg, RF, XGBoost)
- `Plots/sklearn_test_set_performance.png` — A1: sklearn performance bar charts
- `Plots/residual_model_sklearn.png` — A7: Residual analysis all sklearn models
- `Plots/continuous_feat_dist.png` — A7: Continuous feature distributions
- `Plots/binary_Feature_corr.png` — A7: Binary feature correlations

**Relevant files**
- `report.md` — new file to create
- `Plots/` — 32 PNG files for embedding (use relative paths `Plots/filename.png`)
- `Dataset/all_model_results.csv` — source for all metrics tables
- `Dataset/sensitivity_results.csv` — source for sensitivity tables

**Verification**
1. All 12 checklist items mapped to sections
2. Main report ≤ ~1500-1800 words (fits 3 pages with 4 plots)
3. Appendix backs up every section with full detail
4. All plot references use actual filenames from `Plots/` directory
