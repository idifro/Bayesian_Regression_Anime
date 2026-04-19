# Plan: Anime Score Prediction — PML Project

**TL;DR:** Predict anime `Score` (regression) from anime-level features in `anime-dataset-2023.csv`. Build sklearn baselines first, then 5 Bayesian/PML models in PyMC with sensitivity analysis and model comparison. All in a single notebook.

**Finalized Implementation Decisions:**
- **Synopsis feature:** Used local Ollama dolphin-llama3 (Azure OpenAI blocked by content filter). Generated plot_complexity (1–10) and sentiment_score (1–10). **sentiment_score dropped** (r=-0.013 with Score). Only plot_complexity kept (r=+0.327).
- **Top-N encoding:** Source: top-4 (Original, Manga, Unknown, Light novel) + Other. Studios: top-5 + Other. Genres: top-5 by |r| with Score (Drama, UNKNOWN, Action, Romance, Adventure) + genre_count.
- **Leakage columns:** Rank dropped (r=-0.977). Members & Scored By dropped (VIF>50, r=0.989 pairwise). Kept Popularity (r=-0.699, VIF=1.5) and Favorites (r=+0.237, VIF=2.7).
- **Scaling:** StandardScaler on 7 continuous columns only; 24 binary indicators left as 0/1.
- **Hierarchical model grouping:** Primary Genre
- **GP Regression:** Use all data with sparse GP approximation (FITC/VFE)
- **PyMC sampling:** 2000 draws, 1000 tune, 4 chains
- **Evaluation:** Single 80/20 train-test split for all models (random_state=42)
- **Notebooks:** `eda_notebook.ipynb` (Phase 1), `ml_baseline_notebook.ipynb` (Phase 2), `ml_ablation_notebook.ipynb` (Phase 2b), `pml_bayesian_notebook.ipynb` (Phase 3)
- **Packages:** scikit-learn, xgboost installed. Still needed: pymc, arviz.

---

### Phase 1: EDA & Preprocessing ✅ COMPLETE

**Notebook:** `eda_notebook.ipynb` (21 cells) → `Dataset/anime_cleaned.csv` (15,271 × 32)

1. ✅ Load raw data (24,905 × 24), inspect shape/dtypes/missing values
2. ✅ Inspect UNKNOWN values across key columns
3. ✅ **Clean target:** Score to numeric, drop UNKNOWN/NaN/0 → 15,692 rows
4. ✅ **Clean numerics:** Episodes, Duration (parsed to minutes via regex), Rank, Scored By to numeric
5. ✅ **Leakage investigation:** Rank (r=-0.977) → dropped. Scatter plots + correlation analysis.
5b. ✅ **Multicollinearity (VIF):** Members (VIF=56.4) & Scored By (VIF=54.4) → dropped. Kept Popularity (VIF=1.5) & Favorites (VIF=2.7).
6. ✅ **Drop non-predictive columns:** anime_id, Name, English name, Other name, Image URL, Aired, Premiered, Licensors, Producers, Duration (raw), Rank, Members, Scored By
7. ✅ **LLM Synopsis features:** Local Ollama dolphin-llama3, batch-10, cached to `Dataset/synopsis_features.csv` (15,695 rows). plot_complexity kept (r=+0.327), sentiment_score dropped (r=-0.013).
8. ✅ **Merge synopsis features:** Inner join, drop Synopsis column → 15,272 rows
9. ✅ **Encode categoricals:**
   - Type → one-hot (6 types), UNKNOWN row dropped (1 row)
   - Status → one-hot (2: Finished Airing, Currently Airing)
   - Rating → ordinal 0–5 (UNKNOWN → NaN → mode imputation)
   - Source → top-4 + Other (Original, Manga, Unknown, Light novel) — Visual novel & Game dropped for near-zero |r|
   - Studios → top-5 + Other (UNKNOWN, Toei Animation, Sunrise, J.C.Staff, Madhouse) — studios 6-10 all |r|<0.1
   - Genres → top-5 by |r| with Score (Drama, UNKNOWN, Action, Romance, Adventure) + genre_count — bottom 5 added noise (CV R² 0.067 → 0.069 without them)
   - NaN imputation: Episodes/Duration_min → median, Rating_ord → mode
10. ✅ **Visualizations:** Score distribution, scatter plots (Favorites, Duration, Popularity, plot_complexity), boxplots (Type, Rating, Source), correlation heatmap, mean Score by genre bar chart
11. ✅ **Save & split:** `Dataset/anime_cleaned.csv` (15,271 × 32). Train-test 80/20 (random_state=42): X_train 12,216 × 31, X_test 3,055 × 31.
12. ✅ **Feature scaling:** StandardScaler on 7 continuous columns (Episodes, Popularity, Favorites, Duration_min, plot_complexity, Rating_ord, genre_count). 24 binary columns unchanged. Saved: scaler.pkl, X_train_scaled.csv, X_test_scaled.csv, y_train.csv, y_test.csv.

**Final feature set (31 features):**
- Continuous (7): Episodes, Popularity, Favorites, Duration_min, plot_complexity, Rating_ord, genre_count
- Binary (24): type_× 6, status_× 2, source_× 5, studio_× 6, genre_× 5

### Phase 2: Sklearn Baselines ✅ COMPLETE

**Notebook:** `ml_baseline_notebook.ipynb` (13 cells) — loads saved scaled data from Phase 1.

1. ✅ Load X_train_scaled, X_test_scaled, y_train, y_test from CSV
2. ✅ **Linear Regression** — baseline: Test R²=0.567, RMSE=0.602
3. ✅ **Ridge Regression** — best alpha=10: Test R²=0.567, RMSE=0.602 (nearly identical to LR)
4. ✅ **Lasso Regression** — best alpha=0.0001: Test R²=0.567, RMSE=0.602. Zeroed out: source_Unknown, studio_Madhouse
5. ✅ **SVR (RBF)** — best C=1, epsilon=0.1: Test R²=0.673, RMSE=0.524 (gap=0.052)
6. ✅ **Random Forest** — best max_depth=20, min_samples_split=5, n_estimators=500: Test R²=0.707, RMSE=0.496 (⚠ overfit gap=0.229)
7. ✅ **XGBoost** — best lr=0.05, max_depth=6, n_estimators=500, subsample=0.8: **Test R²=0.727, RMSE=0.479** (best model, gap=0.141)
8. ✅ Comparison table, bar charts, feature importance (3 models), residual plots (all 6)

**Diagnostic findings:**
- XGBoost error: P50=0.269, P75=0.486, P95=0.953 — most predictions within ±0.5 of true Score
- Weakest on extreme scores: [1,4) RMSE=1.964 (only 16 samples), [8,10) RMSE=0.543
- Core range [5,8) has consistent RMSE≈0.40–0.46
- Top feature: Popularity dominates across all models
- Learning curve shows gap narrowing but not converging — more features (not more data) would help
- Random Forest significantly overfits (train R²=0.936 vs test 0.707)
- Linear models all plateau at R²≈0.567 — relationship is nonlinear

**Saved:** `Dataset/sklearn_results.csv`

### Phase 2b: Feature Ablation Study ✅ COMPLETE

**Notebook:** `ml_ablation_notebook.ipynb` (14 cells) — systematic feature set experiments with all 6 models.

**Debates investigated:**
- Should we add Scored By back? (VIF=54.4 but r=+0.579 with Score)
- Should we add Members back? (VIF=56.4 but r=+0.405 with Score)
- Is Popularity doing all the work? Can content features predict Score alone?
- Are the 16 studio/source/genre dummies contributing signal or just noise?
- Can basis function expansion close the linear–tree model gap?

**Experiment results (XGBoost Test R², best model in all cases):**

| Experiment | Features | XGB R² | Δ vs Baseline | Key Insight |
|---|---|---|---|---|
| Baseline | 31 | 0.7266 | — | Phase 2 result |
| +Scored By | 32 | 0.7298 | +0.003 | Negligible gain; multicollinearity risk for Bayesian posteriors |
| +Members | 32 | 0.7267 | +0.000 | Zero gain; Members ≈ Scored By (r=0.989) |
| -Popularity | 30 | 0.7030 | -0.024 | Only 2.4% drop — content features DO carry signal independently |
| -Categoricals | 15 | 0.6950 | -0.032 | 3.2% drop — studio/source/genre contribute via tree interactions |
| E: BasisFunc | 46 | 0.7212 | -0.005 | Trees don't benefit, but linear models jump massively |

**Basis function expansion (Experiment E) — the key finding:**
- Log-transformed 3 highly skewed features: Favorites (skew 22.2→0.9), Episodes (26.6→0.9), Duration_min (2.0→-0.4)
- Added degree-2 polynomial + interactions on top-5 continuous features → 20 poly terms
- Total: 46 features (26 original + 20 poly)
- **Linear model R² jumped from 0.567 → 0.667 (+17.6%)**
- **SVR jumped from 0.673 → 0.713 (+6.0%)**
- **Linearity gap closed by 74.8%** (0.054 → 0.014)
- Tree models unchanged (they already capture nonlinearities internally)
- This directly motivates Bayesian Linear Regression with basis functions in Phase 3

**Distribution analysis:**
- Continuous: Episodes and Favorites are extremely right-skewed (skew>20, heavy-tailed). Popularity and plot_complexity are approximately normal.
- Binary: `studio_UNKNOWN` has strongest negative correlation (r=-0.47), `type_TV` and `source_Manga` are strongest positive signals (r≈0.31).

**Final Phase 2 decisions:**
- ✅ Keep Baseline 31-feature set for Phase 3 (adding Scored By/Members not worth multicollinearity risk in Bayesian posteriors)
- ✅ Use basis function expansion (log + poly2) for Bayesian Linear/Ridge/Lasso to give them a fair shot vs tree models
- ✅ Categoricals justified — 3.2% R² contribution confirmed
- ✅ Popularity is the dominant feature but NOT the only signal — content features contribute meaningfully

**Saved:** `Dataset/ablation_results.csv`

---

### Phase 3: Bayesian / PML Models — PyMC ✅ COMPLETE

**Notebook:** `pml_bayesian_notebook.ipynb` (23 cells) — 4 Bayesian models with full diagnostics, evaluation, and comparison.

**Environment:** PyMC 5.23.0, ArviZ 0.22.0. Sampling: 2000 draws, 1000 tune, 4 chains, target_accept=0.95.

**Data preparation (cells 1–3):**
- ✅ Loaded baseline scaled data (31 features) and reproduced basis-expanded data (46 features: log-transformed Favorites/Episodes/Duration_min + degree-2 polynomial on top-5 continuous)
- ✅ Helper functions: `evaluate_bayesian_model()` (posterior predictive → R²/RMSE/MAE), `plot_convergence_diagnostics()` (trace + R-hat + ESS), `plot_posterior_predictive()` (pred vs obs, residuals, uncertainty-error correlation, calibration)

---

#### Model 1: Bayesian Linear Regression ✅ (cells 4–7)

- **Priors:** α ~ Normal(6.4, 2.0), β ~ Normal(0, 1.0) × 46, σ ~ HalfNormal(1.0)
- **Features:** 46 basis-expanded
- **Sampling:** 1005 sec, 0 divergences. Max tree depth reached (common with 46 params, not a convergence issue)
- **Convergence:** R-hat = 1.0 ✓, Min ESS = 2288 ✓
- **Posterior α:** mean=6.600, 94% HDI [4.893, 8.266]
- **Posterior σ:** mean=0.534, 94% HDI [0.527, 0.540] (matches sklearn RMSE≈0.53)
- **Test R² = 0.6672**, RMSE = 0.5282, MAE = 0.3996 — matches sklearn LinReg(BF) exactly
- **Significant features (94% HDI excl. zero):** 21 / 46. Top by |mean|:
  - Popularity (-1.269), Favorites_log (-0.839), Popularity² (+0.719), Favorites_log² (+0.719), Duration_min_log (+0.505)
  - Key polynomial terms: Popularity×Favorites_log (+0.394), Popularity×Duration_min_log (-0.277)
  - Genre effects: drama (+0.090), romance (-0.080), action (-0.072)
- **Visualizations:** Trace plots, forest plot (top-20 β with HDI), predicted vs observed, residuals, uncertainty-error correlation, calibration curve, prior vs posterior (α, σ, Score distribution)

---

#### Model 2: Bayesian Ridge Regression ✅ (cells 8–11)

- **Priors:** α ~ Normal(6.4, 2.0), τ ~ Gamma(1.0, 1.0), β ~ Normal(0, 1/√τ) × 46, σ ~ HalfNormal(1.0)
- **Sampling:** 600 sec, 0 divergences
- **Convergence:** R-hat = 1.0 ✓, Min ESS = 3287 ✓
- **Learned regularization:** τ posterior mean = 7.651, effective prior SD (1/√τ) = 0.369
  - Equivalent sklearn α (σ²τ) ≈ mean 2.18 (vs sklearn GridSearchCV best α=10 — Bayesian finds less regularization is needed with basis functions)
- **Test R² = 0.6672**, RMSE = 0.5282, MAE = 0.3995
- **Shrinkage analysis:** Mean shrinkage = 0.063, max shrinkage = 0.896 (source_Light novel). Ridge posteriors are slightly narrower than BayesLinReg but coefficients largely preserved — data supports most features.
- **Visualizations:** τ posterior vs prior, effective prior SD, equivalent sklearn α, β comparison (Ridge vs Linear side-by-side)

---

#### Model 3: Bayesian Lasso Regression ✅ (cells 12–14)

- **Priors:** α ~ Normal(6.4, 2.0), λ ~ HalfCauchy(1.0), τ_local ~ Exponential(λ²/2) × 46, β ~ Normal(0, √τ_local) × 46, σ ~ HalfNormal(1.0)
- **Implementation:** Scale mixture reparameterization (Normal-Exponential) for NUTS-friendly sampling
- **Sampling:** 293 sec, 1 divergence (out of 8000 draws — acceptable)
- **Convergence:** R-hat = 1.0 ✓, Min ESS = 1518 ✓
- **Global shrinkage:** λ posterior mean = 5.263
- **Test R² = 0.6671**, RMSE = 0.5283, MAE = 0.3996
- **Feature selection:** HDI-based — features with 94% HDI excluding zero are "selected"
- **Sparsity profile:** Many features shrunk near zero but not exactly zero (Bayesian vs frequentist contrast)
- **Visualizations:** λ posterior, top-20 β by |mean| (colored by HDI significance), sparsity profile curve, 3-way coefficient comparison (BayesLinear vs Ridge vs Lasso)

---

#### Model 4: Hierarchical Model — Partial Pooling by Primary Genre ✅ (cells 15–18)

- **Feature set:** Baseline 31 features (no basis expansion — genre-level interpretability focus)
- **Grouping:** 9 primary genres — Action (25.8%), Comedy (21.8%), Other (12.1%), UNKNOWN (11.0%), Adventure (8.7%), Hentai (7.0%), Drama (6.1%), Fantasy (4.6%), Avant Garde (2.8%)
- **Priors:** μ_α ~ Normal(6.4, 2.0), σ_α ~ HalfNormal(1.0), α_genre ~ Normal(μ_α, σ_α) × 9, β ~ Normal(0, 1.0) × 31, σ ~ HalfNormal(1.0)
- **Sampling:** 888 sec, 0 divergences
- **Convergence:** R-hat = 1.0 ✓, Min ESS = 1354 ✓
- **Between-genre SD (σ_α):** 0.205 [0.112, 0.390] — modest genre-level variation
- **Test R² = 0.5711**, RMSE = 0.5996, MAE = 0.4578
- **Genre intercepts (partial pooling):**
  - Highest: Hentai (6.728), Drama (6.567), Comedy (6.559)
  - Lowest: Avant Garde (6.198), UNKNOWN (6.537)
  - **Shrinkage effects clearly visible:** Small genres pulled strongly toward grand mean (Avant Garde: 85% shrinkage with n=339). Large genres (Action n=3154) shrink less (51%).
- **Visualizations:** Score violin plots by genre, shrinkage arrows (no-pooling → partial-pooling), genre intercept forest plot with 94% HDI

---

#### GP Regression — DROPPED

Removed due to computational cost (O(n³) scaling with n=12,216) and limited added value over the 4 models above. The basis function expansion already captures the key nonlinearities, as demonstrated by the 74.8% gap closure in the ablation study.

---

#### Model Comparison ✅ (cells 19–23)

**LOO-CV ranking (in-sample, ELPD):**

| Rank | Model | ELPD_LOO | p_loo | ELPD_diff |
|---|---|---|---|---|
| 1 | BayesLinReg | -9688.3 | 45.5 | 0.0 |
| 2 | BayesRidge | -9689.5 | 44.7 | 1.2 |
| 3 | BayesLasso | -9689.9 | 45.0 | 1.6 |
| 4 | Hierarchical | -11067.2 | 43.7 | 1378.9 |

WAIC ranks identically. The 3 basis-expanded models are essentially tied; Hierarchical is ~1379 ELPD behind (no basis functions, 31 features only).

**Unified comparison (test set, all models):**

| Rank | Model | Type | Features | Test R² | Test RMSE |
|---|---|---|---|---|---|
| 1 | sklearn XGBoost | Frequentist | 31 | 0.7266 | 0.4787 |
| 2 | sklearn RF | Frequentist | 31 | 0.7072 | 0.4955 |
| 3 | sklearn SVR | Frequentist | 31 | 0.6729 | 0.5236 |
| 4 | Bayes Linear (BF) | Bayesian | 46 | 0.6672 | 0.5282 |
| 5 | Bayes Ridge (BF) | Bayesian | 46 | 0.6672 | 0.5282 |
| 6 | Bayes Lasso (BF) | Bayesian | 46 | 0.6671 | 0.5283 |
| 7 | Hierarchical | Bayesian | 31 | 0.5711 | 0.5996 |
| 8–10 | sklearn Lin/Ridge/Lasso | Frequentist | 31 | 0.567 | 0.602 |

**Key findings:**
1. Bayesian models match sklearn counterparts exactly (R²≈0.667) — no accuracy sacrifice for uncertainty
2. XGBoost remains accuracy champion (R²=0.727) but lacks uncertainty quantification
3. Hierarchical model provides genre-level insights via shrinkage — small genres pulled toward grand mean
4. All Bayesian models produce calibrated uncertainty (positive uncertainty-error correlation)
5. Bayesian Lasso identifies 21/46 features as significant via sparsity analysis

**Visualizations:** LOO comparison plot, triple bar chart (R²/RMSE/MAE across all models), 2×2 prediction interval plots for all 4 Bayesian models

**Saved:** `Dataset/all_model_results.csv`

### Phase 4: Prior Sensitivity Analysis — IMPLEMENTATION READY

**Notebook:** `pml_sensitivity_notebook.ipynb` (16 cells)

**Design:** 4 models × 3 prior configurations = 12 sampling runs

| Config | Intercept (α) | Model-specific | Noise (σ) | Philosophy |
|--------|---------------|----------------|-----------|------------|
| **Tight** | N(6.4, 1.0) | β~N(0,0.5) / τ~Gamma(2,1) / λ~HC(0.5) / σ_α~HN(0.5) | HalfNormal(0.5) | Strong regularization |
| **Baseline** | N(6.4, 2.0) | β~N(0,1.0) / τ~Gamma(1,1) / λ~HC(1.0) / σ_α~HN(1.0) | HalfNormal(1.0) | Phase 3 defaults |
| **Diffuse** | N(6.4, 5.0) | β~N(0,5.0) / τ~Gamma(0.5,0.5) / λ~HC(5.0) / σ_α~HN(2.0) | HalfCauchy(1.0) | Minimal regularization |

**Cells:**
1. Imports & data loading
2. Basis function expansion (replicates Phase 3 pipeline)
3. Genre extraction for Hierarchical model
4. Evaluation helper + prior config definitions
5–6. BayesLinReg: 3 configs sampling + 2×3 visualization grid
7–8. BayesRidge: 3 configs sampling + 2×3 visualization grid (τ, σ, eff. SD, β, R²/RMSE, uncertainty)
9–10. BayesLasso: 3 configs sampling + 2×3 visualization grid (λ, σ, sparsity profiles, β, R²/RMSE, uncertainty)
11–12. Hierarchical: 3 configs sampling + 2×3 visualization grid (σ_α, σ, genre intercepts, deviations, R²/RMSE, uncertainty)
13. Grand summary table + sensitivity metrics (R² range per model)
14. R²/RMSE/Uncertainty heatmaps (4 models × 3 configs)
15. Posterior parameter slope plots (σ/τ/λ/σ_α with 94% HDI across configs)
16. Key findings & conclusions

**Sampling:** 2000 draws, 1000 tune, 4 chains, target_accept=0.95 (same as Phase 3)
**Saved:** `Dataset/sensitivity_results.csv`

### Phase 5: Model Comparison (Steps 35–37) — DONE IN PHASE 3

27. ✅ LOO-CV / WAIC via `az.compare()` — cells 19 of pml_bayesian_notebook.ipynb
28. ✅ Unified comparison table — cell 20 (all_model_results.csv)
29. ✅ `az.plot_compare()` + bar charts — cells 21, 22

### Phase 6: Discussion (Steps 38–41) ✅ COMPLETE

**Notebook:** `pml_sensitivity_notebook.ipynb` (cells 17–22, appended after Phase 4)

30. ✅ Best model summary — XGBoost overall (R²=0.727), BayesLinReg best Bayesian (R²=0.667, ELPD=-9688.3, stacking 64.5%). Final ranking visualization.
31. ✅ Bayesian feature importance — Top-25 forest plot with 94% HDI, signed importance chart (positive/negative effects). 21/46 significant features.
32. ✅ Frequentist vs Bayesian tradeoffs — 8-dimension comparison (uncertainty, significance, regularization, model comparison, hierarchical, sensitivity, cost, interpretability) with "when to choose each" guide.
33. ✅ Potential improvements — Feature engineering (NLP, user data, temporal, graph), modeling (GP, BNN, hierarchical slopes, mixtures, k-fold CV), analysis extensions (decision theory, causal, stacking, subgroup). Error analysis by Score range + residual scatter.
34. ✅ Final conclusions markdown — 7 key findings, "what drives anime scores" summary, project pipeline table.

---

**Relevant files:**
- `Dataset/anime-dataset-2023.csv` — raw dataset (24,905 × 24)
- `Dataset/anime_cleaned.csv` — cleaned dataset (15,271 × 32)
- `Dataset/synopsis_features.csv` — LLM-cached features (15,695 rows)
- `Dataset/X_train_scaled.csv`, `X_test_scaled.csv`, `y_train.csv`, `y_test.csv` — scaled train/test splits
- `Dataset/scaler.pkl` — fitted StandardScaler (7 continuous cols)
- `Dataset/ablation_results.csv` — ablation study results (5 experiments × 6 models)
- `Dataset/all_model_results.csv` — unified 10-model comparison
- `eda_notebook.ipynb` — Phase 1: EDA & Preprocessing
- `ml_baseline_notebook.ipynb` — Phase 2: Sklearn Baselines
- `ml_ablation_notebook.ipynb` — Phase 2b: Feature Ablation Study
- `pml_bayesian_notebook.ipynb` — Phase 3: Bayesian Models
- `pml_sensitivity_notebook.ipynb` — Phase 4: Prior Sensitivity Analysis

**Verification:**
1. Run all cells top-to-bottom with no errors
2. Confirm Score is in ~1–10 range after cleaning, no `Rank` in features
3. R-hat < 1.01 and ESS > 400 for all PyMC models
4. Same train/test split (random_state) across all models
5. RMSE comparison makes sense — Bayesian should be competitive with baselines

**Key decisions:**
- Investigated & dropped leakage columns: Rank (r=-0.977), Members (VIF=56.4), Scored By (VIF=54.4). Anime-level features only, no PCA.
- Encoding: Source top-4 + Other, Studios top-5 + Other, Genres top-5 by |r| + genre_count
- 5 PyMC models: Bayesian Linear, Ridge, Lasso, Hierarchical (by primary genre), GP (sparse)
- LLM-generated Synopsis features: only plot_complexity kept (r=+0.327); sentiment_score dropped (r=-0.013)
- Single 80/20 split, random_state=42, seaborn default style

**Libraries:** pandas, numpy, matplotlib, seaborn, sklearn, xgboost, pymc (v5+), arviz, openai (azure)
