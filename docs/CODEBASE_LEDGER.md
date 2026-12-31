# CODEBASE LEDGER — `genmod-rs`

## 1. Purpose & Architecture

`genmod-rs` is a pure-`std` Rust statistical engine (`#![forbid(unsafe_code)]`, `#![warn(missing_docs)]`, zero external crate dependencies) replacing SAS/STAT `PROC GENMOD` (GLM, GEE, ALR, WGEE, ZIP/ZINB) and `PROC LOGISTIC` (Firth penalized MLE, Hirji-Mehta-Patel exact conditional logistic, cumulative/partial proportional odds ordinal logit, multinomial logit, profile-likelihood CIs, DeLong ROC-AUC).

### Workspace Crates & Modules
- `crates/genmod-core` (`v0.2.0`, `[dependencies]` empty):
  - `src/error.rs`: `GenmodError` and `Result<T>` (zero panics / unwraps / expects in library code).
  - `src/linalg.rs`: Contiguous row-major `Mat`, Cholesky, partial-pivoted LU, symmetric Jacobi eigendecomposition & fractional matrix powers, SPD correlation projection, zero-alloc `quad_form_sym`, and sequential order-preserving Householder QR (`rank_revealing_columns`) for collinearity aliasing.
  - `src/math.rs`: Special functions (`ln_gamma`, `digamma`, `trigamma`, `ln_binom`, `expit`, `log1p_exp`, `norm_cdf/pdf/ppf`, `chi2_sf/ppf`, Dunn-Smyth `log_tweedie_density`), Brent root-finder, and BFGS optimizer.
  - `src/csv.rs`: Pure `std` RFC-4180 CSV parser + streaming `CsvTable::extract_from_path` with real-world missing-value handling (`""`, `NA`, `NaN`, `.`, `null`), listwise deletion accounting, and deterministic string/integer cluster encoding.
  - `src/glm.rs`: Exponential-family GLM solver with fused single-pass stack-accumulated IRLS (`Binomial+Logit`, `Poisson+Log`, `Gamma+Log`, `Gaussian+Identity` fast paths), optional `std::thread::scope` multi-threading (`GlmConfig::threads`), automatic rank-revealing QR fallback (`rank`, `aliased`), Cook's distance, and exact Brent profile-likelihood CIs.
  - `src/inference.rs`: Post-estimation covariance estimators (`Model`, `HC0`–`HC3`, `CRV1`–`CRV3`, Newey-West `HAC`), Hosmer-Lemeshow goodness-of-fit (`hosmer_lemeshow_test`), linear Wald contrast tests (`wald_contrast_test`), and binary fit diagnostics (`binary_fit_metrics`).
  - `src/gee.rs`: Longitudinal GEE (`IND`, `EXCH`, `AR(1)`, `MDEP(m)`, `UN`) with `O(n_i * p)` closed-form Sherman-Morrison (`EXCH`) and tridiagonal (`AR(1)`) inversions, exact `O(p^3)` Woodbury (Mancl-DeRouen) and spectral (Kauermann-Carroll) small-sample leverage corrections, Fay-Graubard SEs, Pan `QIC`/`QICu`, Carey-Zeger-Diggle `ALR`, and Robins-Rotnitzky-Zhao `WGEE`.
  - `src/zero_inflated.rs`: `ZIP` / `ZINB` count GLMs with EM warm-start, analytical-gradient BFGS, observed-Hessian covariance, and Vuong closeness test.
  - `src/logistic.rs`: Firth (1993) Jeffreys-prior penalized logistic + profile CIs (zero-alloc `quad_form_sym`), Hirji-Mehta-Patel (1987) multivariate DP exact conditional logistic regression with backward reachability pruning, cumulative & Peterson-Harrell partial proportional odds ordinal logit (+ Score PO test), and baseline-category multinomial logit.
  - `src/roc.rs`: Sun & Xu (2014) `O(N log N)` DeLong et al. (1988) correlated ROC-AUC with cache-local `(score, index)` unstable sort mid-ranks, exact tie handling, pairwise `z`-tests, and general linear `ROCCONTRAST` chi-square tests.
  - `src/json.rs`: Zero-dependency RFC-8259 JSON parser and serializer.
- `crates/genmod-cli` (`v0.2.0`):
  - `src/main.rs`: `genmod` CLI supporting both `--input <json|->` and native `--csv <path> --y <col> --x <cols> [--cluster ...] [--vcov ...] [--diagnostics]`.
  - `src/bin/genmod_bench.rs`: In-process pure-kernel benchmark harness (`glm`, `delong`, `gee`, `firth`) with zero spawn/JSON overhead inside timed loops.

## 2. Real Empirical Data Corpus (`data/`)

All 5 public datasets are committed under `data/` (`1.57 MB` total) and checksummed in `data/MANIFEST.md`:
1. `fdic_insured_banks.csv` (4,214 US banks, Q3 2026 Call Reports)
2. `cms_hcris_fy2024_sth.csv` (2,977 US acute care hospitals, FY2024 HCRIS)
3. `sipp1991_401k.csv` (9,915 US households, SIPP 1991 401(k))
4. `fed_chgdel_quarterly.csv` (167 quarters 1985Q1–2026Q3, 168 real missing cells)
5. `epil_thall_vail.csv` (236 clinical visits across 59 epilepsy patients, Thall & Vail 1990)

## 3. Key Architectural Invariants & Lessons

1. **Zero `unsafe`, zero panics, zero external crates in `genmod-core`**: Enforced by `#![forbid(unsafe_code)]`, `#![warn(missing_docs)]`, empty `[dependencies]`, and AST/token audit in `scripts/verify.sh`.
2. **Stata cross-engine parity subtleties (verified against StataNow 19.5 SE)**:
   - Stata `import delimited` defaults to 32-bit `float`; always set `set type double` for `1e-12` parity.
   - For non-canonical GLM links (`Gamma(log)`), Stata defaults to Observed Information (`vce(oim)`); pass `vce(eim)` to match SAS `PROC GENMOD`, R `stats::glm`, Python `statsmodels`, and `genmod-rs`.
   - For `xtgee`, Stata defaults to `N` denominator in correlation estimation; pass `scale(x2) nmp` to match `N - p` Pearson-scaled Liang-Zeger / SAS / `statsmodels.GEE`.
3. **Large-cluster GEE performance**: Naive `O(n_i^4)` Jacobi eigendecomposition of cluster leverage matrices stalls on US state clusters (`n_i = 345` banks). Closed-form Sherman-Morrison (`EXCH`) + exact `O(p^3)` Woodbury (MD) and spectral (KC) identities reduce 55-state FDIC GEE to `2.303 ms` (`135×` faster than Stata `xtgee`).
4. **Local-only CI**: Zero `.github/workflows/*.yml` files exist; `scripts/verify.sh` enforces zero-workflow, zero-leakage, core purity, `cargo fmt`, `cargo clippy -D warnings`, `cargo test --release`, `ruff`, and live multi-engine parity/timing verification.
