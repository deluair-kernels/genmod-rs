//! Pure `std` Rust enterprise statistical suite replacing SAS/STAT `PROC GENMOD` & `PROC LOGISTIC`.
//!
//! Includes:
//! - Complete exponential-family Generalized Linear Models (`Gaussian`, `Binomial`, `Poisson`,
//!   `Gamma`, `InverseGaussian`, `NegativeBinomial` NB2 with profile MLE, and `Tweedie` with
//!   Dunn-Smyth density evaluation) plus profile-likelihood confidence intervals.
//! - Zero-Inflated Poisson (`ZIP`) and Zero-Inflated Negative Binomial (`ZINB`) GLMs with
//!   joint observed-information covariance and Vuong closeness tests.
//! - Generalized Estimating Equations (`GEE`) with `IND`, `EXCH`, `AR(1)`, `MDEP(m)`, and `UN`
//!   working correlations, Liang-Zeger sandwich SEs, small-sample bias-corrected SEs
//!   (**Mancl-DeRouen**, **Kauermann-Carroll**, **Fay-Graubard**), `QIC`/`QICu`,
//!   Carey-Zeger-Diggle Alternating Logistic Regressions (`ALR`), and Inverse-Probability-Weighted
//!   GEE (`WGEE`) for MAR missingness.
//! - Enterprise `PROC LOGISTIC`: **Firth (1993)** Jeffreys-prior penalized MLE + profile-likelihood CIs,
//!   **Hirji-Mehta-Patel (1987)** exact conditional logistic regression via multivariate DP shift,
//!   cumulative & partial proportional odds ordinal logit (+ Score PO test), baseline-category
//!   multinomial logit (`GLOGIT`), and **DeLong et al. (1988)** correlated ROC-AUC comparison tests.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod csv;
pub mod error;
pub mod gee;
pub mod glm;
pub mod inference;
pub mod json;
pub mod linalg;
pub mod logistic;
pub mod math;
pub mod roc;
pub mod zero_inflated;

pub use csv::{parse_csv_line, parse_optional_f64, CsvExtractSpec, CsvTable, ExtractedDataset};
pub use error::{GenmodError, Result};
pub use gee::{
    fit_alr, fit_gee, fit_wgee, AlrConfig, AlrResult, CorrStructure, GeeConfig, GeeResult,
    WgeeResult, WgeeWeights,
};
pub use glm::{
    fit_glm, glm_profile_likelihood_cis, DispersionMethod, Family, GlmConfig, GlmResult, Link,
};
pub use inference::{
    binary_fit_metrics, compute_glm_vcov, hosmer_lemeshow_test, wald_contrast_test,
    BinaryFitMetrics, HosmerLemeshowResult, VcovResult, VcovSpec, WaldContrastResult,
};
pub use json::JsonValue;
pub use linalg::{quad_form_sym, rank_revealing_columns, Mat};
pub use logistic::{
    firth_profile_likelihood_cis, fit_exact_logistic, fit_firth_logistic, fit_multinomial_logit,
    fit_ordinal_logit, ExactLogisticConfig, ExactLogisticResult, ExactLogisticTerm, FirthConfig,
    FirthResult, MultinomialConfig, MultinomialResult, OrdinalConfig, OrdinalResult,
};
pub use roc::{delong_roc_test, DelongPairwiseTest, DelongResult, RocContrastTest, RocPoint};
pub use zero_inflated::{
    fit_zero_inflated, ZeroInflatedConfig, ZeroInflatedKind, ZeroInflatedResult, ZeroLink,
};
