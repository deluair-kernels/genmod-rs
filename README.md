# genmod-rs

Enterprise Generalized Linear Models (`PROC GENMOD`), Longitudinal Generalized Estimating Equations (`GEE`), and Enterprise Logistic Regression (`PROC LOGISTIC`) suite in pure `std` Rust (`#![forbid(unsafe_code)]`, `#![warn(missing_docs)]`, zero external crate dependencies).

## Capabilities

### Exponential-Family GLMs, Covariance Estimators & Zero-Inflated Counts (`PROC GENMOD`)
- **Families & Links**: `Gaussian` (`Identity`, `Log`, `Inverse`), `Binomial` / `Bernoulli` with trials (`Logit`, `Probit`, `CLogLog`, `Log`, `Identity`), `Poisson` (`Log`, `Identity`, `Sqrt`), `Gamma` (`Log`, `Inverse`, `Identity`), `InverseGaussian` (`InverseSquared`, `Log`, `Inverse`, `Identity`), `NegativeBinomial` NB2 (fixed `alpha` or joint profile MLE matching `MASS::glm.nb` / Stata `nbreg`), and `Tweedie` (Dunn & Smyth 2005 compound Poisson-Gamma series log-density and MLE dispersion).
- **Rank-Deficient & Numerical Guards**: Sequential order-preserving Householder QR aliasing (`rank_revealing_columns`) handles exact or near-exact collinearity cleanly (matching SAS `PROC GENMOD` / R `stats::glm`), reporting `rank` and `aliased` masks.
- **Robust, Clustered & Autocorrelation-Consistent Inference**: Model-based Fisher information (`phi * (X^T W X)^-1`), `HC0` (White 1980), `HC1` (finite-sample), `HC2` / `HC3` (leverage-adjusted MacKinnon-White), `CRV1` (Stata/sandwich small-sample cluster-robust), `CRV2` (Bell-McCaffrey / Kauermann-Carroll), `CRV3` (cluster jackknife / Mancl-DeRouen), and `HAC` (Newey-West Bartlett kernel with automatic plug-in or custom lag), plus multivariate linear Wald contrast tests (`wald_contrast_test`).
- **Diagnostics & Profile CIs**: Raw/Pearson/deviance residuals, hat diagonals, Cook's distance, AIC/BIC, **Hosmer-Lemeshow goodness-of-fit** (`hosmer_lemeshow_test`), Brier score, McFadden/Cox-Snell/Nagelkerke pseudo-R², concordance `c`-statistic, and exact **profile-likelihood confidence intervals** (`glm_profile_likelihood_cis`).
- **Zero-Inflated Count GLMs**: `ZIP` and `ZINB` with `Logit`, `Probit`, or `CLogLog` structural-zero submodels, EM warm-start + analytical-gradient BFGS + observed-Hessian covariance, and **Vuong closeness tests** (`fit_zero_inflated`).

### Longitudinal GEE, ALR & Weighted GEE (`PROC GENMOD REPEATED`)
- **Working Correlation Structures**: `Independence`, `Exchangeable` (closed-form `O(n_i)` Sherman-Morrison inversion), `Ar1` (closed-form `O(n_i)` tridiagonal inversion for unit-spaced waves plus arbitrary integer gap support), `MDependent(m)`, and `Unstructured` with SPD projection.
- **Small-Sample Bias-Corrected SEs**: Model-based, Liang-Zeger (1986), **Mancl-DeRouen (2001)**, **Kauermann-Carroll (2001)**, and **Fay-Graubard (2001)** covariance matrices using exact `O(p^3)` Woodbury and spectral cluster-leverage identities (enabling sub-3ms GEE on clusters of size 300+).
- **Model Selection & Extensions**: Pan (2001) `QIC` / `QICu`; Carey-Zeger-Diggle (1993) **Alternating Logistic Regressions (`ALR`)** (`fit_alr`); Robins-Rotnitzky-Zhao (1995) & Preisser-Lohman-Qaqish (2002) **Weighted GEE (`WGEE`)** with direct or internal logistic dropout propensity IPW (`fit_wgee`).

### Enterprise Logistic Suite (`PROC LOGISTIC`)
- **Firth (1993) Penalized Logistic Regression**: Jeffreys-prior penalized MLE solving complete/quasi-complete separation, penalized likelihood-ratio tests, and profile-penalized-likelihood CIs (`fit_firth_logistic`, `firth_profile_likelihood_cis`).
- **Exact Conditional Logistic Regression**: Hirji-Mehta-Patel (1987) multivariate dynamic-programming shift algorithm with backward reachability bounds pruning, grouped covariate patterns, CMLE and boundary Median Unbiased Estimates (`MUE`), exact and mid-p two-sided p-values, conditional score & probability tests, and exact/mid-p conditional CIs (`fit_exact_logistic`).
- **Ordinal & Multinomial Logit**: Cumulative proportional odds and Peterson-Harrell (1990) **Partial Proportional Odds** (`UNEQUALSLOPES`) with proportional-odds Score test (`fit_ordinal_logit`), plus baseline-category multinomial logit (`LINK=GLOGIT`, `fit_multinomial_logit`).
- **DeLong et al. (1988) Correlated ROC-AUC**: Fast `O(N log N)` Sun & Xu (2014) mid-rank structural components with exact tie handling, correlated covariance, CIs, pairwise `z`-tests, and general linear contrast `chi2` tests (`delong_roc_test`).

### Native Real-World Data Ingestion
- Streaming pure-`std` RFC-4180 CSV extractor (`CsvTable::extract_from_path`) with automatic handling of missing cells (`""`, `NA`, `NaN`, `.`, `null`), listwise deletion accounting (`n_dropped_missing`), and string/integer cluster encoding.

## Real Empirical Datasets & Findings

All benchmarks and validation tests use real public empirical datasets committed in [`data/`](data/MANIFEST.md) (1.57 MB total, SHA-256 checksummed in [`data/MANIFEST.md`](data/MANIFEST.md) and [`benchmarks/results.json`](benchmarks/results.json)):

| Dataset | Model & Estimator | Key Verified Empirical Result |
|---|---|---|
| **FDIC Q3 2026 Commercial Banks** (`fdic_insured_banks.csv`, 4,167 lending banks across 55 US states/territories) | Correlated DeLong ROC-AUC (`NPL > 2%`, 530 stress events): Baseline (`log_asset`, `eq_ratio`) vs Full (+ CRE/C&I/Res shares) | Baseline AUC = `0.587028`, Full AUC = `0.637991`, `ΔAUC = +0.050963`, `z = 4.4333`, `p = 9.28e-06` (exact match to Stata `roccomp`) |
| **FDIC Q3 2026 Commercial Banks** (4,167 banks, 99 severe-stress `NPL > 5%` events, 512 zero-NPL banks) | Firth Penalized Logistic (`NPL > 5%`), Tweedie `p = 1.5` (`NPL %`), State-Clustered GEE (`EXCH`, 55 states, max cluster = 345) | Firth `β(log_asset) = -0.468725`, `β(eq_ratio) = +0.033038`; Tweedie `φ = 4.183182`; GEE `SE(log_asset)`: LZ `0.054223`, KC `0.055728`, FG `0.056103`, MD `0.057302` |
| **CMS FY2024 Acute Care Hospitals** (`cms_hcris_fy2024_sth.csv`, 2,977 hospitals across 55 jurisdictions) | Gamma (`log` link) on `total_costs ($M)` + State `CRV1`; NB2 MLE on `discharges` with `offset(log_beds)` | Bed cost elasticity `β(log_beds) = 0.796845` (model SE `0.014916`, state CRV1 SE `0.035379`), teaching premium `β = 0.373121`, wage elasticity `1.003098`, `φ = 0.480375`; NB2 `α = 0.188695` |
| **SIPP 1991 401(k) Households** (`sipp1991_401k.csv`, 9,915 US households) | Binomial Logit (`p401`) + `HC0`–`HC3` + Binary Diagnostics | Deviance = `10369.428252`, `ll = -5184.714126`, `c`-stat = `0.713166`, Brier = `0.173810`, McFadden `R² = 0.090183`; `β(inc_10k) = 0.208435` (model SE `0.012090`, HC3 SE `0.013119`) |
| **Thall & Vail (1990) Clinical Trial** (`epil_thall_vail.csv`, 59 patients × 4 periods = 236 visits) | Longitudinal Poisson GEE (`EXCH` vs `AR(1)`) | `EXCH`: `β(trt) = -0.011391` (LZ SE `0.191936`, MD SE `0.270498`), `QIC = -1224.5194` vs `AR(1)` `QIC = -1219.6925` |
| **Fed Quarterly Charge-Offs** (`fed_chgdel_quarterly.csv`, 167 quarters, 168 missing cells) | Streaming CSV Listwise Deletion + Gaussian GLM + Newey-West `HAC` | Automatically drops 24 pre-1991 missing `del_cre` rows (`n_kept = 143`); HAC SEs reflect serial correlation in quarterly credit losses |

## Same-Host 5-Engine Benchmarks & Cross-Engine Parity

Measured on **Apple M4 (10 cores, 16 GiB RAM, macOS arm64)** using `rustc 1.101.0` (`-C target-cpu=native`), `Apple clang 21.0.0` (`-O3 -mcpu=native`), **StataNow/SE 19.5 (Apple Silicon)**, **R 4.6.2**, and **Python 3.12.13** (`numpy 2.6.0`, `statsmodels 0.15.0`). All figures are 9-run medians directly from [`benchmarks/results.json`](benchmarks/results.json).

### 1. Primary Scale Workload — SIPP 1991 Stacked Binomial Logit GLM (`N = 198,300`, `p = 9`, `tol = 1e-12`)

| Engine | Threads | Compute Median (ms) | Wall-Clock Median (ms) | Peak RSS (MiB) | Speedup vs Stata (Compute) | Speedup vs R (Compute) | Speedup vs Python (Compute) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`genmod-rs` (multi-thread)** | 10 | **17.088** | — | — | **60.39×** | **9.42×** | **6.03×** |
| `clang -O3 -mcpu=native` (C99) | 1 | 34.077 | 79.564 | 24.1 | 30.28× | 4.72× | 3.02× |
| **`genmod-rs` (single-thread)** | 1 | **43.271** | **120.672** | **61.4** | **23.85×** | **3.72×** | **2.38×** |
| Python 3.12 (`statsmodels.GLM`) | 1+ | 103.064 | 1,167.697 | 463.7 | 10.01× | 1.56× | 1.00× |
| R 4.6.2 (`stats::glm.fit`) | 1 | 161.000 | 354.634 | 254.7 | 6.41× | 1.00× | 0.64× |
| StataNow 19.5 SE (`glm`, `timer 1`) | 1 | 1,032.000 | 2,248.386 | 338.4 | 1.00× | 0.16× | 0.10× |

*Note: `genmod-rs` computes full residual vectors (`raw`, `pearson`, `deviance`), hat diagonals, Cook's distance, null deviance, and HC0 sandwich covariance inside the timed `fit_glm` call; the C99 reference omits residual/Cook's vectors and loads pre-packed binary floats for wall-clock timing.*

### 2. Secondary Real-Data Kernels

| Workload | `genmod-rs` Compute (ms) | Reference Engine Compute (ms) | Speedup |
|---|---:|---:|---:|
| **DeLong Correlated ROC-AUC** (`N = 198,300`, 2 models) | **9.783** | `clang -O3 -mcpu=native`: `43.764` / Python `scipy`: `57.626` | **4.47× vs C**, **5.89× vs Python** |
| **FDIC State-Clustered GEE** (`N = 4,167`, 55 states, max cluster = 345, `EXCH` + MD/KC/FG) | **2.303** | StataNow 19.5 SE `xtgee`: `311.000` / Python `statsmodels.GEE`: `11.391` | **135.04× vs Stata**, **4.95× vs Python** |

### 3. Cross-Engine Numerical Parity Summary (228 Checks Across All 5 Engines)

- **159 exact analytical parity checks** (GLM `beta`/`SE`/`deviance`, `HC0`–`HC3`, `CRV1`, DeLong `AUC`/`SE`/`chi2` vs Stata `roccomp` & Python, `genmod-rs` 1T vs MT vs C99): `max_abs_diff = 4.62e-11`, `max_rel_diff = 5.02e-11` (gate `<= 1e-10`).
- **69 iterative parity checks** (GEE vs Stata `xtgee` & `statsmodels`, NB2 MLE vs Stata `nbreg` & R `MASS::glm.nb`, ZIP vs `statsmodels`, Ordinal Logit vs R `MASS::polr`, Multinomial Logit vs R `nnet::multinom`, Exact Conditional Logistic vs Stata `exlogistic`): `max_abs_diff = 2.38e-07` (gate `<= 1e-6`).

## CLI & Library Usage

```bash
cargo build --release --bins

# Native CSV GLM with HC3 robust SEs and Hosmer-Lemeshow / Brier / c-statistic diagnostics
./target/release/genmod glm --csv data/sipp1991_401k.csv \
  --y p401 --x age,inc,educ,fsize,marr,twoearn,db,hown \
  --family binomial --link logit --vcov hc3 --diagnostics

# Native CSV Gaussian GLM with automatic listwise deletion and Newey-West HAC SEs
./target/release/genmod glm --csv data/fed_chgdel_quarterly.csv \
  --y chg_total --x del_total,del_cre,del_ci --family gaussian --vcov hac

# Native CSV state-clustered GEE (EXCH + Liang-Zeger, Mancl-DeRouen, Kauermann-Carroll, Fay-Graubard)
./target/release/genmod gee --csv data/cms_hcris_fy2024_sth.csv \
  --y total_costs --x beds,teaching,rural,ownership --cluster state --family gamma --link log --corr exch

# JSON API (supports all 10 subcommands: glm, zero-inflated, gee, alr, wgee, firth, exact-logistic, ordinal, multinomial, delong)
./target/release/genmod exact-logistic --input request.json

# In-process kernel benchmark harness
./target/release/genmod-bench --mode glm --csv data/sipp1991_401k.csv \
  --y p401 --x age,inc,educ,fsize,marr,twoearn,db,hown --family binomial --link logit --repeat 20 --threads 0 --runs 9
```

## Workspace Layout

- `crates/genmod-core`: Pure `std` statistical library (`[dependencies]` empty, `#![forbid(unsafe_code)]`, `#![warn(missing_docs)]`)
- `crates/genmod-cli`: Zero-dependency `genmod` CLI and `genmod-bench` in-process kernel benchmark harness
- `data/`: Five real public empirical datasets (`1.57 MB` total) + [`data/MANIFEST.md`](data/MANIFEST.md)
- `benchmarks/`: Symmetric C99 (`bench_c.c`), StataNow 19.5 SE (`bench_stata.do`), R 4.6.2 (`bench_r.R`), master orchestrator (`run_benchmarks.py`), and verified receipt (`results.json`)
- `docs/CODEBASE_LEDGER.md`: Architecture, algorithmic invariants, and empirical verification ledger
- `scripts/verify.sh`: 100% local CI gate (zero `.github/workflows`)

## Honest Limitations

- **Dense `N × p` linear algebra**: Designed for tall enterprise datasets (`N` up to millions, `p` up to several hundred). Very wide sparse design matrices (`p > 2,000` dummy encodings) would benefit from sparse QR/CG solvers not included in pure-`std` dense `Mat`.
- **Exact conditional logistic DP**: Hirji-Mehta-Patel state spaces scale combinatorially with the number of distinct conditioning strata and non-integer covariate precision; practical for small/moderate exact tables (like SAS `EXACT` / Stata `exlogistic`), not large continuous-covariate samples.
- **Tweedie MLE dispersion**: Series evaluation of compound Poisson-Gamma (`1 < p < 2`) uses Dunn & Smyth (2005) summation with scalar golden-section search for `phi`; large `N` with `DispersionMethod::Mle` is slower than `DispersionMethod::Pearson`.
- **Single-node CPU**: Parallelism uses `std::thread::scope` across host CPU cores (no GPU/CUDA kernels).

## Local Verification

```bash
./scripts/verify.sh
```
