
### Phase 3: Bayesian / PML Models — PyMC

**Notebook:** `pml_bayesian_notebook.ipynb` (new)

**Data preparation:**
- Load saved X_train_scaled, X_test_scaled, y_train, y_test from Phase 1
- For Bayesian Linear/Ridge/Lasso: also prepare basis-expanded versions (log + poly2, 46 features) using the same pipeline from ablation Experiment E
- For Hierarchical model: extract primary genre group labels from training data
- Install pymc v5+, arviz, nutpie (faster sampler if available)

**Sampling config (all models):** 2000 draws, 1000 tune, 4 chains, target_accept=0.95

---

#### Model 0: Bayesian Linear Regression — Raw Baseline (31 features, purely linear)

**Motivation:** Establish a purely linear Bayesian baseline on the same 31 raw features used by sklearn models. This enables a clean ablation: comparing Model 0 (linear) vs Model 1 (non-linear via basis expansion) with identical priors isolates the effect of feature engineering from the Bayesian framework.

**Feature set:** 31 baseline features (standardized) — the same features used by sklearn Linear Regression (no log-transforms, no polynomial terms).

**Model specification:**
```
y ~ Normal(μ, σ²)
μ = α + X @ β

Priors:
  α     ~ Normal(6.4, 2.0)      # intercept centered on mean Score
  β_j   ~ Normal(0, 1.0)        # weakly informative on standardized features (j=1..31)
  σ     ~ HalfNormal(1.0)       # noise std
```

**Prior justification:** Identical to Model 1. Using the same priors ensures any difference in R² is attributable to the feature set (31 raw vs 46 basis-expanded), not prior specification.

**Implementation steps:**
1. Use `X_tr_base_np` (31 features) and `X_te_base_np` for data
2. Build PyMC model with `pm.MutableData()` for train features
3. Sample with standard config (2000 draws, 1000 tune, 4 chains)
4. Convergence checks: R-hat, ESS, trace plots
5. Posterior predictive on test set
6. Compute test R², RMSE, MAE
7. Store in `bayesian_results['BayesLinear_Raw']`

**Expected outcome:** Test R² ≈ 0.567 (matching sklearn Linear Regression exactly), confirming that Bayesian inference reproduces frequentist point estimates on linear models.

**Key comparison:** After Model 1 runs, call `compare_linear_vs_nonlinear()` to generate a 4-panel visualization:
- Panel 1: Metrics comparison (R², RMSE, MAE side by side)
- Panel 2: Shared feature β comparison (31 features present in both models)
- Panel 3: Predicted vs Observed overlay
- Panel 4: Basis-function-only feature effects (15 features unique to Model 1)

---

#### Model 1: Bayesian Linear Regression — Basis-Expanded (46 features, non-linear)

**Motivation:** Model 0 (BayesLinear_Raw) confirmed that purely linear models plateau at R² ≈ 0.567 on 31 raw features. By applying log-transforms and degree-2 polynomials (46 features), we capture non-linear relationships. This model uses the same priors as Model 0, so the R² improvement (0.567 → 0.667, +17.6%) is entirely attributable to basis function expansion. The Bayesian framework provides full posterior distributions over all 46 coefficients.

**Feature set:** Basis-expanded (46 features) — log-transformed skewed columns + degree-2 polynomial terms. This captures non-linear effects that the linear Model 0 cannot represent.

**Model specification:**
```
y ~ Normal(μ, σ²)
μ = α + X @ β

Priors:
  α     ~ Normal(6.4, 2.0)      # intercept centered on mean Score, wide enough for [1,10]
  β_j   ~ Normal(0, 1.0)        # weakly informative on standardized features
  σ     ~ HalfNormal(1.0)       # noise std — Score range ≈7 units, σ≈0.6 expected
```

**Prior justification:**
- α ~ Normal(6.4, 2.0): Mean Score is 6.39, 95% CI covers [2.4, 10.4] — spans the full Score range
- β ~ Normal(0, 1.0): Features are standardized (mean=0, std=1), so β=1 means "1 SD change in feature → 1 point change in Score." Normal(0,1) is weakly informative — allows effects up to ±2 points at 95% CI
- σ ~ HalfNormal(1.0): Constrains noise to be positive. Mode at 0, 95% at ~2.0. Our sklearn RMSE was 0.60, so σ≈0.6 is well within this prior

**Implementation steps:**
1. Build PyMC model with `pm.Model()` context
2. Define `pm.MutableData()` for X_train, y_train (enables posterior predictive on test set)
3. Sample with `pm.sample(2000, tune=1000, chains=4, target_accept=0.95)`
4. Convergence checks: `az.summary()` for R-hat (<1.01) and ESS (>400)
5. `az.plot_trace()` — verify mixing, no divergences
6. Posterior analysis: `az.plot_forest()` — 94% HDI for all β coefficients
7. Identify which features have HDI excluding zero ("significant" in Bayesian sense)
8. Posterior predictive: swap in X_test via `pm.set_data()`, sample `pm.sample_posterior_predictive()`
9. Compute test R², RMSE, MAE from posterior mean predictions
10. Plot: predicted vs observed, residuals, posterior predictive distribution vs actual Score distribution

**Expected outcome:** Test R² ≈ 0.66–0.67 (matching sklearn LinReg with basis functions), plus full uncertainty quantification on every prediction.

---

#### Model 2: Bayesian Ridge Regression (detailed)

**Motivation:** Ridge adds L2 regularization. In Bayesian form, this is a hierarchical prior where all coefficients share a common precision (inverse variance) that is itself learned from data. This shrinks noisy coefficients toward zero without eliminating them.

**Feature set:** Basis-expanded (46 features) — same as Bayesian Linear.

**Model specification:**
```
y ~ Normal(μ, σ²)
μ = α + X @ β

Priors:
  α     ~ Normal(6.4, 2.0)               # intercept (same as BayesLinReg)
  τ     ~ Gamma(1.0, 1.0)                # shared precision (inverse variance) for all β
  β_j   ~ Normal(0, 1/√τ)   for j=1..46  # coefficients shrunk by shared τ
  σ     ~ HalfNormal(1.0)                # noise std
```

**Why hierarchical τ matters:**
- τ controls how much ALL coefficients are regularized — learned from data, not fixed like sklearn's alpha hyperparameter
- If τ is large → small prior variance → strong shrinkage (like large sklearn Ridge alpha)
- If τ is small → large prior variance → weak shrinkage (like small alpha)
- The posterior of τ tells us "how much regularization the data actually needs"
- This is Bayesian model selection: the data determines the optimal regularization strength

**Prior justification:**
- τ ~ Gamma(1,1): Mean=1, mode=0. Weakly informative — allows both strong and weak regularization. Gamma is conjugate to the Normal precision, aiding sampling.
- β | τ: Conditional prior variance = 1/τ. If τ≈1 → same as BayesLinReg Normal(0,1). If τ≈10 → tight Normal(0,0.32), strong shrinkage.

**Implementation steps:**
1. Define `τ = pm.Gamma('tau', alpha=1.0, beta=1.0)` — shared precision
2. Define `β = pm.Normal('beta', mu=0, sigma=1/pm.math.sqrt(τ), shape=46)` — hierarchical
3. Same sampling, convergence, and evaluation pipeline as Model 1
4. **Extra analysis:** Plot posterior of τ — interpret as "learned regularization strength"
5. Compare posterior β widths to BayesLinReg — Ridge posteriors should be narrower (shrunk)
6. Compare effective α (from posterior τ) to sklearn Ridge's best GridSearchCV alpha

**Expected outcome:** Test R² ≈ 0.66–0.67 (similar to BayesLinReg since sklearn Ridge ≈ sklearn LinReg on this data, but with shrunk posteriors and potentially better calibrated uncertainty).

---

#### Model 3: Bayesian Lasso Regression (detailed)

**Motivation:** Lasso uses L1 regularization for feature selection — coefficients of irrelevant features are driven to exactly zero. In Bayesian form, this is a Laplace (double-exponential) prior on coefficients, which has a sharp peak at zero with heavy tails.

**Feature set:** Basis-expanded (46 features) — same as above. With 46 features (20 polynomial terms), some may be redundant. Lasso will identify which polynomial interactions actually matter.

**Model specification:**
```
y ~ Normal(μ, σ²)
μ = α + X @ β

Priors:
  α     ~ Normal(6.4, 2.0)                # intercept
  λ     ~ HalfCauchy(1.0)                 # global shrinkage scale
  β_j   ~ Laplace(0, 1/λ)   for j=1..46   # Laplace = double-exponential → sparsity
  σ     ~ HalfNormal(1.0)                 # noise std
```

**Laplace prior vs Normal prior:**
- Laplace(0, b) has density ∝ exp(-|β|/b) — the |β| term (L1 penalty) creates a sharp cusp at zero
- Normal(0, σ) has density ∝ exp(-β²/2σ²) — smooth at zero, no sparsity pressure
- Laplace prior concentrates more mass near zero AND has heavier tails → coefficients are either near-zero (irrelevant) or large (important)
- This is the Bayesian equivalent of sklearn Lasso's L1 penalty

**Prior justification:**
- λ ~ HalfCauchy(1.0): Controls global sparsity level. HalfCauchy has heavy tails → allows λ to range widely. If λ is large → strong sparsity (tight Laplace). If small → weak sparsity.
- β ~ Laplace(0, 1/λ): Scale = 1/λ. Conditional on λ, this is the double-exponential prior. Unlike frequentist Lasso, coefficients won't be exactly zero — but their posteriors will concentrate near zero for irrelevant features.

**Implementation note:** PyMC's `pm.Laplace` may cause sampling issues (non-differentiable at 0). Alternative: use the **scale mixture representation** — Laplace = Normal-Exponential mixture:
```
  τ_j   ~ Exponential(λ²/2)    for j=1..46   # local variance per coefficient  
  β_j   ~ Normal(0, √τ_j)                     # conditional Normal → marginal Laplace
```
This reparameterization is smoother and NUTS-friendly.

**Implementation steps:**
1. Implement using scale mixture (Normal-Exponential) for better sampling
2. Define `λ = pm.HalfCauchy('lambda', beta=1.0)`
3. Define `τ_j = pm.Exponential('tau_local', lam=λ**2/2, shape=46)` — local variances
4. Define `β_j = pm.Normal('beta', mu=0, sigma=pm.math.sqrt(τ_j), shape=46)` 
5. Same sampling and evaluation pipeline
6. **Extra analysis:** Identify "selected" features — β posteriors with 94% HDI excluding zero
7. Compare selected features to sklearn Lasso's zero'd-out coefficients (source_Unknown, studio_Madhouse)
8. Plot: posterior β distributions ranked by |posterior mean|, highlighting HDI overlap with zero
9. Discuss: which polynomial interaction terms were selected? Do they make domain sense?

**Expected outcome:** Test R² ≈ 0.66–0.67. Key deliverable is feature selection — identify which of the 46 basis-expanded features are truly important vs noise. Expect polynomial terms like Popularity² and Popularity×Duration_min_log to survive selection.

---

#### Model 4: Hierarchical Model — Partial Pooling by Primary Genre

**Motivation:** Different anime genres may have different baseline quality levels and different feature relationships. A hierarchical model lets each genre have its own intercept (and optionally slopes) while sharing information across genres via partial pooling.

**Feature set:** Baseline 31 features (no basis expansion — keep model interpretable for genre-level insights).

**Grouping:** Primary genre (first listed genre per anime). Groups: Drama, Action, Romance, Adventure, Unknown, Other.

**Model specification:**
```
y_i ~ Normal(μ_i, σ²)
μ_i = α_{g[i]} + X_i @ β

Hyperpriors:
  μ_α   ~ Normal(6.4, 2.0)       # grand mean intercept
  σ_α   ~ HalfNormal(1.0)        # between-genre intercept spread

Group-level:
  α_g   ~ Normal(μ_α, σ_α)       # genre-specific intercepts (partial pooling)

Population-level:
  β_j   ~ Normal(0, 1.0)         # shared slopes
  σ     ~ HalfNormal(1.0)        # observation noise
```

**Implementation steps:**
1. Extract primary genre labels for train/test sets
2. Use `pm.Data` for genre indices (integer-coded)
3. Define hierarchical intercepts with `shape=n_genres`
4. Sample, check convergence, evaluate on test set
5. Plot genre-specific intercepts — which genres have inherently higher/lower scores?
6. Compute shrinkage: compare genre means (no pooling) vs hierarchical estimates (partial pooling) vs grand mean (complete pooling)

**Expected outcome:** R² ≈ 0.57–0.60 (comparable to linear baseline). Key insight: genre-level intercept variation and shrinkage effects.

---
