# genmod-rs

Enterprise Generalized Linear Models (`PROC GENMOD`), Longitudinal Generalized Estimating Equations (`GEE`), and Enterprise Logistic Regression (`PROC LOGISTIC`) suite in pure `std` Rust (`#![forbid(unsafe_code)]`, `#![warn(missing_docs)]`, zero external crate dependencies).

## Capabilities

### Exponential-Family GLMs & Zero-Inflated Count Models (`PROC GENMOD`)
- **Families & Links**: `Gaussian` (`Identity`, `Log`, `Inverse`), `Binomial` / `Bernoulli` with trials (`Logit`, `Probit`, `CLogLog`, `Log`, `Identity`), `Poisson` (`Log`, `Identity`, `Sqrt`), `Gamma` (`Log`, `Inverse`, `Identity`), `InverseGaussian` (`InverseSquared`, `Log`, `Inverse`, `Identity`), `NegativeBinomial` NB2 (fixed `alpha` or joint profile MLE matching `MASS::glm.nb`), and `Tweedie` (Dunn & Smyth 2005 compound Poisson-Gamma series log-density and MLE dispersion).
- **Dispersion & Diagnostics**: `Pearson`, `Deviance`, `MLE`, and `Fixed` scale estimators; model-based and Huber-White robust sandwich covariance; hat diagonals, raw/Pearson/deviance residuals, AIC, BIC, and exact **profile-likelihood confidence intervals** (`glm_profile_likelihood_cis`).
- **Zero-Inflated Count GLMs**: `ZIP` and `ZINB` with `Logit`, `Probit`, or `CLogLog` structural-zero submodels, EM warm-start + analytical-gradient BFGS + Newton-Raphson observed-Hessian covariance, and **Vuong closeness tests** (`fit_zero_inflated`).

### Longitudinal GEE, ALR & Weighted GEE (`PROC GENMOD REPEATED`)
- **Working Correlation Structures**: `Independence` (`IND`), `Exchangeable` (`EXCH`), `Ar1` (`AR(1)` with arbitrary integer time gaps), `MDependent(m)` (`MDEP(m)`), and `Unstructured` (`UN`) with SPD projection.
- **Small-Sample Bias-Corrected Sandwich SEs**: Model-based (`B^-1`), Liang-Zeger (1986) empirical sandwich, **Mancl-DeRouen (2001)**, **Kauermann-Carroll (2001)**, and **Fay-Graubard (2001)** bias-corrected covariance matrices.
- **Model Selection**: Pan (2001) `QIC` and `QICu` quasi-likelihood criteria.
- **Alternating Logistic Regressions (`ALR`)**: Carey, Zeger & Diggle (1993) pairwise log-odds-ratio association modeling and joint sandwich inference (`fit_alr`).
- **Weighted GEE (`WGEE`)**: Robins-Rotnitzky-Zhao (1995) & Preisser-Lohman-Qaqish (2002) inverse-probability-weighted GEE for MAR missingness, supporting both direct IPW weights and internal pooled logistic dropout propensity models with stabilized/unstabilized weights (`fit_wgee`).

### Enterprise Logistic Suite (`PROC LOGISTIC`)
- **Firth (1993) Penalized Logistic Regression**: Jeffreys-prior penalized MLE solving complete and quasi-complete separation, penalized likelihood-ratio tests, and profile-penalized-likelihood CIs (`fit_firth_logistic`, `firth_profile_likelihood_cis`).
- **Exact Conditional Logistic Regression**: Hirji-Mehta-Patel (1987) multivariate dynamic-programming shift algorithm with backward reachability bounds pruning, grouped covariate patterns, CMLE and boundary Median Unbiased Estimates (`MUE`), exact and mid-p two-sided p-values, conditional score & probability tests, and exact/mid-p conditional CIs (`fit_exact_logistic`).
- **Ordinal & Multinomial Logit**: Cumulative proportional odds and **Peterson-Harrell (1990) Partial Proportional Odds** (`UNEQUALSLOPES`) with proportional-odds Score test (`fit_ordinal_logit`), plus baseline-category multinomial logit (`LINK=GLOGIT`, `fit_multinomial_logit`).
- **DeLong et al. (1988) Correlated ROC-AUC**: Fast `O(N log N)` Sun & Xu (2014) mid-rank structural components (`V_10`, `V_01`) with exact tie handling, correlated AUC covariance, confidence intervals, pairwise `z`-tests, and general linear contrast `chi2` tests (`ROCCONTRAST`, `delong_roc_test`).

## Workspace Layout

- `crates/genmod-core`: Pure `std` statistical library (`[dependencies]` empty, `#![forbid(unsafe_code)]`, `#![warn(missing_docs)]`)
- `crates/genmod-cli`: Zero-dependency `genmod` CLI (`glm`, `zero-inflated`, `gee`, `alr`, `wgee`, `firth`, `exact-logistic`, `ordinal`, `multinomial`, `delong`)
- `benchmarks/`: Deterministic workload generator (`generate_data.py`), R & Python parity/scale benchmark runner (`run_benchmarks.py`), and verified receipt (`results.json`)
- `scripts/verify.sh`: Local CI gate (zero `.github/workflows`, zero-leakage scan, `fmt`, `clippy -D warnings`, `cargo test --release`, `ruff`, idempotent live parity & timing verification)

## CLI Usage

```bash
cargo build --release -p genmod-cli
./target/release/genmod glm --input request.json
./target/release/genmod gee --input gee_request.json
./target/release/genmod firth --input firth_request.json
./target/release/genmod exact-logistic --input exact_request.json
./target/release/genmod delong --input roc_request.json
```

## Measured Parity & Scale Benchmark

Evaluated on `N = 50,000` observations (`Binomial` Logit GLM, `p = 8`, single-threaded `threads = 1` in Rust release binary vs `statsmodels.GLM` and R `stats::glm`), alongside multi-suite parity checks across GLM (`Poisson`, `Binomial`, `Gamma`), `NegativeBinomial` (`MASS::glm.nb`), `GEE` (`statsmodels.GEE`), `ZIP` (`statsmodels.ZeroInflatedPoisson`), `Ordinal` (`MASS::polr`), `Multinomial` (`nnet::multinom`), and `DeLong` ROC-AUC:

| Engine | Median Time (ms) | Peak RSS (MiB) | Threads | Speedup vs Python | Speedup vs R |
|---|---:|---:|---:|---:|---:|
| `genmod` (`rust_m5`, release) | 91.639 | 36.562 | 1 | 18.38x | 3.82x |
| R (`stats::glm`, `r_m5`) | 350.434 | 151.656 | 1 | 4.81x | 1.00x |
| Python (`statsmodels.GLM`, `python_m5`) | 1684.708 | 254.719 | 1 | 1.00x | 0.21x |

- **Exact parity (`GLM` / `DeLong`)**: `max_abs_diff = 2.274e-13` (`max_rel_diff = 4.549e-13`, gate `<= 1e-10`)
- **Iterative parity (`GEE` / `NB2` / `ZIP` / `Ordinal` / `Multinomial`)**: `max_abs_diff = 5.801e-08` (gate `<= 1e-6`)

## Local Verification

```bash
./scripts/verify.sh
```
