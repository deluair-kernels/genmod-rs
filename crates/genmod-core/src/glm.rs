//! Exponential-family Generalized Linear Models (`PROC GENMOD`).

use crate::error::{GenmodError, Result};
use crate::linalg::{dot, lu_inv, quad_form_sym, rank_revealing_columns, spd_solve_vec, Mat};
use crate::math::{
    brent_root, chi2_sf, digamma, expit, ln_binom, ln_gamma, log_tweedie_density, norm_cdf,
    norm_pdf, norm_ppf, trigamma, two_sided_norm_p,
};
use std::f64::consts::PI;
use std::thread;

/// Exponential-family distribution specification.
#[derive(Debug, Clone, PartialEq)]
pub enum Family {
    /// Normal / Gaussian family (`V(mu) = 1`).
    Gaussian,
    /// Binomial / Bernoulli family (`V(mu) = mu * (1 - mu)`).
    ///
    /// When `trials` is `Some(n_vec)`, responses `y[i]` are success counts in `[0, n_vec[i]]`.
    /// When `trials` is `None`, responses `y[i]` are binary `{0, 1}` or proportions in `[0, 1]`.
    Binomial {
        /// Optional trial counts `n_i > 0` per observation.
        trials: Option<Vec<f64>>,
    },
    /// Poisson family (`V(mu) = mu`).
    Poisson,
    /// Gamma family (`V(mu) = mu^2`).
    Gamma,
    /// Inverse-Gaussian family (`V(mu) = mu^3`).
    InverseGaussian,
    /// Negative Binomial (NB2) family (`V(mu) = mu + alpha * mu^2`).
    ///
    /// If `alpha` is `None`, joint profile MLE estimates `alpha = 1 / theta` (matching `MASS::glm.nb`).
    NegativeBinomial {
        /// Optional fixed overdispersion `alpha >= 0`. `None` triggers MLE estimation.
        alpha: Option<f64>,
    },
    /// Tweedie exponential dispersion family (`V(mu) = mu^power`).
    Tweedie {
        /// Variance power parameter `p` (e.g. `1.5` for compound Poisson-Gamma).
        power: f64,
    },
}

/// GLM link function `eta = g(mu)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Link {
    /// Family's canonical link (`Identity` for Gaussian, `Logit` for Binomial, `Log` for Poisson/NB,
    /// `Inverse` for Gamma, `InverseSquared` for InverseGaussian, `Power(1-p)` for Tweedie).
    Canonical,
    /// Identity link `eta = mu`.
    Identity,
    /// Log link `eta = ln(mu)`.
    Log,
    /// Logit link `eta = ln(mu / (1 - mu))`.
    Logit,
    /// Probit link `eta = Phi^-1(mu)`.
    Probit,
    /// Complementary log-log link `eta = ln(-ln(1 - mu))`.
    CLogLog,
    /// Inverse link `eta = 1 / mu`.
    Inverse,
    /// Inverse-squared link `eta = 1 / mu^2`.
    InverseSquared,
    /// Square-root link `eta = sqrt(mu)`.
    Sqrt,
    /// Power link `eta = mu^q` (`q == 0` is `Log`).
    Power(f64),
}

/// Dispersion / scale estimation method (`SCALE=` in `PROC GENMOD`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DispersionMethod {
    /// Pearson chi-square divided by residual degrees of freedom (`X^2 / (n - p)`).
    Pearson,
    /// Deviance divided by residual degrees of freedom (`D / (n - p)`).
    Deviance,
    /// Maximum likelihood estimate of dispersion (Gamma, InverseGaussian, Gaussian, Tweedie).
    Mle,
    /// Fixed constant dispersion (e.g., `1.0` for Binomial/Poisson/NB2).
    Fixed(f64),
}

/// Configuration for [`fit_glm`].
#[derive(Debug, Clone)]
pub struct GlmConfig {
    /// Exponential-family distribution.
    pub family: Family,
    /// Link function.
    pub link: Link,
    /// Dispersion estimator (`None` uses family default: `1.0` for discrete, `Pearson` for continuous).
    pub dispersion: Option<DispersionMethod>,
    /// Optional prior weights `w_i > 0`.
    pub weights: Option<Vec<f64>>,
    /// Optional known linear predictor offsets.
    pub offset: Option<Vec<f64>>,
    /// IRLS convergence tolerance on parameter delta and relative deviance change.
    pub tol: f64,
    /// Maximum IRLS iterations.
    pub max_iter: usize,
    /// Number of worker threads (`1` = single-threaded, `0` = auto available parallelism).
    pub threads: usize,
    /// Automatically alias rank-deficient / collinear columns via pivoted QR instead of failing.
    pub allow_rank_deficient: bool,
}

impl Default for GlmConfig {
    fn default() -> Self {
        Self {
            family: Family::Gaussian,
            link: Link::Canonical,
            dispersion: None,
            weights: None,
            offset: None,
            tol: 1e-12,
            max_iter: 200,
            threads: 1,
            allow_rank_deficient: true,
        }
    }
}

/// Fitted GLM result (`PROC GENMOD`).
#[derive(Debug, Clone)]
pub struct GlmResult {
    /// Fitted regression coefficients `beta`.
    pub beta: Vec<f64>,
    /// Model-based (Fisher information) standard errors `sqrt(diag(phi * (X^T W X)^-1))`.
    pub std_errors: Vec<f64>,
    /// Huber-White robust sandwich standard errors.
    pub robust_std_errors: Vec<f64>,
    /// Model-based covariance matrix.
    pub cov_model: Mat,
    /// Robust sandwich covariance matrix.
    pub cov_robust: Mat,
    /// Wald z-statistics (using model-based SEs).
    pub z_stats: Vec<f64>,
    /// Two-sided Wald p-values (using model-based SEs).
    pub p_values: Vec<f64>,
    /// Fitted linear predictors `eta = X * beta + offset`.
    pub eta: Vec<f64>,
    /// Fitted mean responses `mu = g^-1(eta)`.
    pub mu: Vec<f64>,
    /// Working weights `W_i` at convergence.
    pub working_weights: Vec<f64>,
    /// Hat matrix diagonal `h_i = W_i * x_i^T (X^T W X)^-1 x_i`.
    pub hat_diag: Vec<f64>,
    /// Cook's distance per observation `(r_P_i^2 / (rank * phi)) * (h_i / (1 - h_i)^2)`.
    pub cooks_distance: Vec<f64>,
    /// Raw residuals `y_i - mu_i` (for Binomial with trials, `y_i / n_i - mu_i`).
    pub raw_residuals: Vec<f64>,
    /// Pearson residuals `sqrt(w_eff) * (y - mu) / sqrt(V(mu))`.
    pub pearson_residuals: Vec<f64>,
    /// Signed deviance residuals.
    pub deviance_residuals: Vec<f64>,
    /// Total residual deviance.
    pub deviance: f64,
    /// Null deviance (intercept-only model).
    pub null_deviance: f64,
    /// Pearson chi-square statistic.
    pub pearson_chi2: f64,
    /// Estimated (or fixed) dispersion `phi`.
    pub dispersion: f64,
    /// Log-likelihood at fitted parameters.
    pub log_likelihood: f64,
    /// Akaike Information Criterion (`-2 * ll + 2 * k`).
    pub aic: f64,
    /// Bayesian Information Criterion (`-2 * ll + k * ln(n)`).
    pub bic: f64,
    /// Estimated Negative Binomial `alpha` (`1 / theta`) if applicable.
    pub nb_alpha: Option<f64>,
    /// Standard error of `nb_alpha` (when estimated by MLE).
    pub nb_alpha_se: Option<f64>,
    /// Effective column rank of the design matrix.
    pub rank: usize,
    /// Per-column alias mask (`true` if column was dropped as collinear).
    pub aliased: Vec<bool>,
    /// Residual degrees of freedom (`n - rank`).
    pub df_resid: usize,
    /// Number of observations.
    pub n_obs: usize,
    /// Number of IRLS iterations.
    pub iterations: usize,
    /// Whether convergence criterion was met.
    pub converged: bool,
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum ResolvedLink {
    Identity,
    Log,
    Logit,
    Probit,
    CLogLog,
    Inverse,
    InverseSquared,
    Sqrt,
    Power(f64),
}

pub(crate) fn resolve_link(family: &Family, link: Link) -> Result<ResolvedLink> {
    let rl = match link {
        Link::Canonical => match family {
            Family::Gaussian => ResolvedLink::Identity,
            Family::Binomial { .. } => ResolvedLink::Logit,
            Family::Poisson | Family::NegativeBinomial { .. } => ResolvedLink::Log,
            Family::Gamma => ResolvedLink::Inverse,
            Family::InverseGaussian => ResolvedLink::InverseSquared,
            Family::Tweedie { power } => {
                let q = 1.0 - *power;
                if q.abs() < 1e-12 {
                    ResolvedLink::Log
                } else if (q - 1.0).abs() < 1e-12 {
                    ResolvedLink::Identity
                } else if (q + 1.0).abs() < 1e-12 {
                    ResolvedLink::Inverse
                } else if (q + 2.0).abs() < 1e-12 {
                    ResolvedLink::InverseSquared
                } else {
                    ResolvedLink::Power(q)
                }
            }
        },
        Link::Identity => ResolvedLink::Identity,
        Link::Log => ResolvedLink::Log,
        Link::Logit => ResolvedLink::Logit,
        Link::Probit => ResolvedLink::Probit,
        Link::CLogLog => ResolvedLink::CLogLog,
        Link::Inverse => ResolvedLink::Inverse,
        Link::InverseSquared => ResolvedLink::InverseSquared,
        Link::Sqrt => ResolvedLink::Sqrt,
        Link::Power(q) => {
            if q.abs() < 1e-12 {
                ResolvedLink::Log
            } else {
                ResolvedLink::Power(q)
            }
        }
    };
    if matches!(family, Family::Binomial { .. })
        && !matches!(
            rl,
            ResolvedLink::Logit
                | ResolvedLink::Probit
                | ResolvedLink::CLogLog
                | ResolvedLink::Log
                | ResolvedLink::Identity
        )
    {
        return Err(GenmodError::InvalidInput(
            "unsupported link for Binomial family".to_string(),
        ));
    }
    Ok(rl)
}

#[inline]
pub(crate) fn link_eta(link: ResolvedLink, mu: f64) -> f64 {
    match link {
        ResolvedLink::Identity => mu,
        ResolvedLink::Log => mu.max(1e-15).ln(),
        ResolvedLink::Logit => {
            let p = mu.clamp(1e-15, 1.0 - 1e-15);
            (p / (1.0 - p)).ln()
        }
        ResolvedLink::Probit => {
            let p = mu.clamp(1e-15, 1.0 - 1e-15);
            norm_ppf(p).unwrap_or(0.0)
        }
        ResolvedLink::CLogLog => {
            let p = mu.clamp(1e-15, 1.0 - 1e-15);
            (-(1.0 - p).ln()).ln()
        }
        ResolvedLink::Inverse => 1.0 / mu.max(1e-15),
        ResolvedLink::InverseSquared => 1.0 / (mu.max(1e-15).powi(2)),
        ResolvedLink::Sqrt => mu.max(0.0).sqrt(),
        ResolvedLink::Power(q) => mu.max(1e-15).powf(q),
    }
}

#[inline]
pub(crate) fn link_mu(link: ResolvedLink, eta: f64) -> f64 {
    match link {
        ResolvedLink::Identity => eta,
        ResolvedLink::Log => eta.clamp(-35.0, 35.0).exp(),
        ResolvedLink::Logit => expit(eta.clamp(-35.0, 35.0)).clamp(1e-15, 1.0 - 1e-15),
        ResolvedLink::Probit => norm_cdf(eta.clamp(-8.2, 8.2)).clamp(1e-15, 1.0 - 1e-15),
        ResolvedLink::CLogLog => {
            let e = eta.clamp(-35.0, 4.0).exp();
            (1.0 - (-e).exp()).clamp(1e-15, 1.0 - 1e-15)
        }
        ResolvedLink::Inverse => {
            let d = if eta.abs() < 1e-12 {
                if eta >= 0.0 {
                    1e-12
                } else {
                    -1e-12
                }
            } else {
                eta
            };
            1.0 / d
        }
        ResolvedLink::InverseSquared => {
            let e = eta.max(1e-12);
            1.0 / e.sqrt()
        }
        ResolvedLink::Sqrt => {
            let e = eta.max(1e-12);
            e * e
        }
        ResolvedLink::Power(q) => {
            let e = eta.max(1e-12);
            e.powf(1.0 / q)
        }
    }
}

/// Derivative `d(mu)/d(eta)`.
#[inline]
pub(crate) fn link_dmu_deta(link: ResolvedLink, eta: f64, mu: f64) -> f64 {
    match link {
        ResolvedLink::Identity => 1.0,
        ResolvedLink::Log => mu.max(1e-15),
        ResolvedLink::Logit => (mu * (1.0 - mu)).max(1e-15),
        ResolvedLink::Probit => norm_pdf(eta.clamp(-8.2, 8.2)).max(1e-15),
        ResolvedLink::CLogLog => {
            let e = eta.clamp(-35.0, 4.0).exp();
            ((1.0 - mu) * e).max(1e-15)
        }
        ResolvedLink::Inverse => -(mu * mu),
        ResolvedLink::InverseSquared => -0.5 * mu.powi(3),
        ResolvedLink::Sqrt => 2.0 * eta.max(1e-12),
        ResolvedLink::Power(q) => mu.max(1e-15).powf(1.0 - q) / q,
    }
}

#[inline]
pub(crate) fn variance_fn(family: &Family, mu: f64, nb_alpha: f64) -> f64 {
    match family {
        Family::Gaussian => 1.0,
        Family::Binomial { .. } => (mu * (1.0 - mu)).max(1e-15),
        Family::Poisson => mu.max(1e-15),
        Family::Gamma => (mu * mu).max(1e-15),
        Family::InverseGaussian => (mu * mu * mu).max(1e-15),
        Family::NegativeBinomial { .. } => (mu + nb_alpha * mu * mu).max(1e-15),
        Family::Tweedie { power } => mu.max(1e-15).powf(*power),
    }
}

#[inline]
pub(crate) fn unit_deviance(family: &Family, y: f64, mu: f64, nb_alpha: f64) -> f64 {
    match family {
        Family::Gaussian => (y - mu) * (y - mu),
        Family::Binomial { .. } => {
            let m = mu.clamp(1e-15, 1.0 - 1e-15);
            let t1 = if y > 0.0 { y * (y / m).ln() } else { 0.0 };
            let t2 = if y < 1.0 {
                (1.0 - y) * ((1.0 - y) / (1.0 - m)).ln()
            } else {
                0.0
            };
            2.0 * (t1 + t2).max(0.0)
        }
        Family::Poisson => {
            let m = mu.max(1e-15);
            let t = if y > 0.0 { y * (y / m).ln() } else { 0.0 };
            2.0 * (t - (y - m)).max(0.0)
        }
        Family::Gamma => {
            let m = mu.max(1e-15);
            let ys = y.max(1e-15);
            2.0 * (-(ys / m).ln() + (ys - m) / m).max(0.0)
        }
        Family::InverseGaussian => {
            let m = mu.max(1e-15);
            let ys = y.max(1e-15);
            ((ys - m) * (ys - m)) / (m * m * ys)
        }
        Family::NegativeBinomial { .. } => {
            let m = mu.max(1e-15);
            if nb_alpha <= 1e-12 {
                let t = if y > 0.0 { y * (y / m).ln() } else { 0.0 };
                2.0 * (t - (y - m)).max(0.0)
            } else {
                let theta = 1.0 / nb_alpha;
                let t1 = if y > 0.0 { y * (y / m).ln() } else { 0.0 };
                let t2 = (y + theta) * ((y + theta) / (m + theta)).ln();
                2.0 * (t1 - t2).max(0.0)
            }
        }
        Family::Tweedie { power } => {
            let p = *power;
            let m = mu.max(1e-15);
            if (p - 0.0).abs() < 1e-12 {
                (y - m) * (y - m)
            } else if (p - 1.0).abs() < 1e-12 {
                let t = if y > 0.0 { y * (y / m).ln() } else { 0.0 };
                2.0 * (t - (y - m)).max(0.0)
            } else if (p - 2.0).abs() < 1e-12 {
                let ys = y.max(1e-15);
                2.0 * (-(ys / m).ln() + (ys - m) / m).max(0.0)
            } else {
                let term1 = if y > 0.0 {
                    y.powf(2.0 - p) / ((1.0 - p) * (2.0 - p))
                } else {
                    0.0
                };
                let term2 = y * m.powf(1.0 - p) / (1.0 - p);
                let term3 = m.powf(2.0 - p) / (2.0 - p);
                2.0 * (term1 - term2 + term3).max(0.0)
            }
        }
    }
}

fn validate_glm_inputs(
    x: &Mat,
    y: &[f64],
    config: &GlmConfig,
) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>)> {
    let n = x.rows;
    let p = x.cols;
    if n == 0 || p == 0 {
        return Err(GenmodError::InvalidInput("empty design matrix".to_string()));
    }
    if n < p {
        return Err(GenmodError::InvalidInput(format!(
            "underdetermined system: n={n} < p={p}"
        )));
    }
    if y.len() != n {
        return Err(GenmodError::DimensionMismatch(format!(
            "y len {} != design rows {n}",
            y.len()
        )));
    }
    for (i, &val) in x.data.iter().enumerate() {
        if !val.is_finite() {
            return Err(GenmodError::InvalidInput(format!(
                "non-finite value in X at flat index {i}"
            )));
        }
    }
    let prior_w = match &config.weights {
        Some(w) => {
            if w.len() != n {
                return Err(GenmodError::DimensionMismatch(
                    "weights length mismatch".to_string(),
                ));
            }
            for (i, &wi) in w.iter().enumerate() {
                if !wi.is_finite() || wi <= 0.0 {
                    return Err(GenmodError::InvalidInput(format!(
                        "weight[{i}] must be finite and > 0, got {wi}"
                    )));
                }
            }
            w.clone()
        }
        None => vec![1.0; n],
    };
    let offset = match &config.offset {
        Some(o) => {
            if o.len() != n {
                return Err(GenmodError::DimensionMismatch(
                    "offset length mismatch".to_string(),
                ));
            }
            for (i, &oi) in o.iter().enumerate() {
                if !oi.is_finite() {
                    return Err(GenmodError::InvalidInput(format!(
                        "offset[{i}] must be finite"
                    )));
                }
            }
            o.clone()
        }
        None => vec![0.0; n],
    };

    let mut y_prop = Vec::with_capacity(n);
    let mut eff_w = Vec::with_capacity(n);
    match &config.family {
        Family::Gaussian => {
            for i in 0..n {
                if !y[i].is_finite() {
                    return Err(GenmodError::InvalidInput(format!("non-finite y[{i}]")));
                }
                y_prop.push(y[i]);
                eff_w.push(prior_w[i]);
            }
        }
        Family::Binomial { trials } => {
            if let Some(tr) = trials {
                if tr.len() != n {
                    return Err(GenmodError::DimensionMismatch(
                        "trials length mismatch".to_string(),
                    ));
                }
                for i in 0..n {
                    let ni = tr[i];
                    if !ni.is_finite() || ni <= 0.0 {
                        return Err(GenmodError::InvalidInput(format!(
                            "trials[{i}] must be > 0, got {ni}"
                        )));
                    }
                    if !y[i].is_finite() || y[i] < 0.0 || y[i] > ni {
                        return Err(GenmodError::InvalidInput(format!(
                            "binomial success count y[{i}]={} out of [0, {ni}]",
                            y[i]
                        )));
                    }
                    y_prop.push(y[i] / ni);
                    eff_w.push(prior_w[i] * ni);
                }
            } else {
                for i in 0..n {
                    if !y[i].is_finite() || y[i] < 0.0 || y[i] > 1.0 {
                        return Err(GenmodError::InvalidInput(format!(
                            "binomial response y[{i}]={} out of [0, 1]",
                            y[i]
                        )));
                    }
                    y_prop.push(y[i]);
                    eff_w.push(prior_w[i]);
                }
            }
        }
        Family::Poisson | Family::NegativeBinomial { .. } => {
            if let Family::NegativeBinomial { alpha: Some(a) } = config.family {
                if !a.is_finite() || a < 0.0 {
                    return Err(GenmodError::InvalidInput(format!(
                        "NegativeBinomial alpha must be >= 0, got {a}"
                    )));
                }
            }
            for i in 0..n {
                if !y[i].is_finite() || y[i] < 0.0 {
                    return Err(GenmodError::InvalidInput(format!(
                        "count response y[{i}] must be >= 0, got {}",
                        y[i]
                    )));
                }
                y_prop.push(y[i]);
                eff_w.push(prior_w[i]);
            }
        }
        Family::Gamma | Family::InverseGaussian => {
            for i in 0..n {
                if !y[i].is_finite() || y[i] <= 0.0 {
                    return Err(GenmodError::InvalidInput(format!(
                        "positive continuous response y[{i}] must be > 0, got {}",
                        y[i]
                    )));
                }
                y_prop.push(y[i]);
                eff_w.push(prior_w[i]);
            }
        }
        Family::Tweedie { power } => {
            if !power.is_finite() || (*power > 0.0 && *power < 1.0) {
                return Err(GenmodError::InvalidInput(format!(
                    "invalid Tweedie variance power {power}"
                )));
            }
            for i in 0..n {
                if !y[i].is_finite()
                    || (*power >= 1.0 && y[i] < 0.0)
                    || (*power >= 2.0 && y[i] <= 0.0)
                {
                    return Err(GenmodError::InvalidInput(format!(
                        "Tweedie response y[{i}]={} invalid for power {power}",
                        y[i]
                    )));
                }
                y_prop.push(y[i]);
                eff_w.push(prior_w[i]);
            }
        }
    }
    Ok((y_prop, eff_w, offset))
}

fn initialize_mu(family: &Family, y_prop: &[f64], eff_w: &[f64]) -> Vec<f64> {
    let n = y_prop.len();
    let mut mu0 = Vec::with_capacity(n);
    match family {
        Family::Gaussian => mu0.extend_from_slice(y_prop),
        Family::Binomial { .. } => {
            for i in 0..n {
                mu0.push((y_prop[i] * eff_w[i] + 0.5) / (eff_w[i] + 1.0));
            }
        }
        Family::Poisson | Family::NegativeBinomial { .. } | Family::Tweedie { .. } => {
            let mean_y = (y_prop.iter().sum::<f64>() / n as f64).max(0.1);
            for &yi in y_prop {
                mu0.push(if yi > 0.0 { yi } else { 0.5 * mean_y }.max(1e-3));
            }
        }
        Family::Gamma | Family::InverseGaussian => {
            for &yi in y_prop {
                mu0.push(yi.max(1e-6));
            }
        }
    }
    mu0
}

struct IrlsOutput {
    beta: Vec<f64>,
    eta: Vec<f64>,
    mu: Vec<f64>,
    w_work: Vec<f64>,
    deviance: f64,
    iterations: usize,
    converged: bool,
}

struct IrlsParams<'a> {
    x: &'a Mat,
    y_prop: &'a [f64],
    eff_w: &'a [f64],
    offset: &'a [f64],
    family: &'a Family,
    link: ResolvedLink,
    nb_alpha: f64,
    tol: f64,
    max_iter: usize,
    threads: usize,
}

fn resolve_threads(requested: usize, n: usize) -> usize {
    if n < 8_192 {
        return 1;
    }
    if requested == 0 {
        thread::available_parallelism()
            .map_or(1, |v| v.get())
            .min(n / 4_096)
            .max(1)
    } else {
        requested.min(n / 4_096).max(1)
    }
}

/// Fused single-pass accumulation of `w_work[start..end]`, upper triangle of `X^T W X`,
/// and `X^T W z` over a contiguous row slice (zero heap allocations).
#[allow(clippy::too_many_arguments)]
fn accumulate_irls_slice(
    x_data: &[f64],
    p: usize,
    y_prop: &[f64],
    eff_w: &[f64],
    offset: &[f64],
    eta: &[f64],
    mu: &[f64],
    w_work_out: &mut [f64],
    family: &Family,
    link: ResolvedLink,
    nb_alpha: f64,
    xtwx_out: &mut [f64],
    xtwz_out: &mut [f64],
) {
    let n_chunk = y_prop.len();
    xtwx_out.fill(0.0);
    xtwz_out.fill(0.0);

    match (family, link) {
        (Family::Binomial { .. }, ResolvedLink::Logit) => {
            if p <= 16 {
                let mut loc_m = [0.0_f64; 256];
                let mut loc_v = [0.0_f64; 16];
                for (i, row) in x_data.chunks_exact(p).enumerate().take(n_chunk) {
                    let m = mu[i];
                    let ew = eff_w[i];
                    let wi = (ew * m * (1.0 - m)).max(1e-18);
                    w_work_out[i] = wi;
                    let wz = wi * (eta[i] - offset[i]) + ew * (y_prop[i] - m);
                    for j in 0..p {
                        let xj = row[j];
                        loc_v[j] += wz * xj;
                        let w_xj = wi * xj;
                        let m_row = &mut loc_m[j * 16..j * 16 + p];
                        for (dst, &xk) in m_row[j..].iter_mut().zip(&row[j..]) {
                            *dst += w_xj * xk;
                        }
                    }
                }
                for j in 0..p {
                    xtwz_out[j] = loc_v[j];
                    for k in j..p {
                        xtwx_out[j * p + k] = loc_m[j * 16 + k];
                    }
                }
            } else {
                for (i, row) in x_data.chunks_exact(p).enumerate().take(n_chunk) {
                    let m = mu[i];
                    let ew = eff_w[i];
                    let wi = (ew * m * (1.0 - m)).max(1e-18);
                    w_work_out[i] = wi;
                    let wz = wi * (eta[i] - offset[i]) + ew * (y_prop[i] - m);
                    for j in 0..p {
                        let xj = row[j];
                        xtwz_out[j] += wz * xj;
                        let w_xj = wi * xj;
                        let off = j * p;
                        for (dst, &xk) in xtwx_out[off + j..off + p].iter_mut().zip(&row[j..]) {
                            *dst += w_xj * xk;
                        }
                    }
                }
            }
        }
        (Family::Poisson, ResolvedLink::Log) => {
            for i in 0..n_chunk {
                let m = mu[i].max(1e-15);
                let ew = eff_w[i];
                let wi = (ew * m).max(1e-18);
                w_work_out[i] = wi;
                let wz = wi * (eta[i] - offset[i]) + ew * (y_prop[i] - m);
                let row = &x_data[i * p..(i + 1) * p];
                for j in 0..p {
                    let xj = row[j];
                    xtwz_out[j] += wz * xj;
                    let w_xj = wi * xj;
                    let off = j * p;
                    for k in j..p {
                        xtwx_out[off + k] += w_xj * row[k];
                    }
                }
            }
        }
        (Family::Gamma, ResolvedLink::Log) => {
            for i in 0..n_chunk {
                let m = mu[i].max(1e-15);
                let wi = eff_w[i].max(1e-18);
                w_work_out[i] = wi;
                let wz = wi * ((eta[i] - offset[i]) + (y_prop[i] / m - 1.0));
                let row = &x_data[i * p..(i + 1) * p];
                for j in 0..p {
                    let xj = row[j];
                    xtwz_out[j] += wz * xj;
                    let w_xj = wi * xj;
                    let off = j * p;
                    for k in j..p {
                        xtwx_out[off + k] += w_xj * row[k];
                    }
                }
            }
        }
        (Family::Gaussian, ResolvedLink::Identity) => {
            for i in 0..n_chunk {
                let wi = eff_w[i].max(1e-18);
                w_work_out[i] = wi;
                let wz = wi * (y_prop[i] - offset[i]);
                let row = &x_data[i * p..(i + 1) * p];
                for j in 0..p {
                    let xj = row[j];
                    xtwz_out[j] += wz * xj;
                    let w_xj = wi * xj;
                    let off = j * p;
                    for k in j..p {
                        xtwx_out[off + k] += w_xj * row[k];
                    }
                }
            }
        }
        _ => {
            for i in 0..n_chunk {
                let dmu = link_dmu_deta(link, eta[i], mu[i]);
                let v = variance_fn(family, mu[i], nb_alpha);
                let wi_raw = eff_w[i] * (dmu * dmu) / v;
                let wi = if wi_raw.is_finite() && wi_raw > 1e-18 {
                    wi_raw
                } else {
                    1e-18
                };
                w_work_out[i] = wi;
                let z_i = (eta[i] - offset[i]) + (y_prop[i] - mu[i]) / dmu;
                let wz = wi * z_i;
                let row = &x_data[i * p..(i + 1) * p];
                for j in 0..p {
                    let xj = row[j];
                    xtwz_out[j] += wz * xj;
                    let w_xj = wi * xj;
                    let off = j * p;
                    for k in j..p {
                        xtwx_out[off + k] += w_xj * row[k];
                    }
                }
            }
        }
    }
}

/// Evaluates `eta = X * beta + offset`, `mu = g^-1(eta)`, and deviance over a contiguous slice.
#[allow(clippy::too_many_arguments)]
fn eval_step_slice(
    x_data: &[f64],
    p: usize,
    beta: &[f64],
    y_prop: &[f64],
    eff_w: &[f64],
    offset: &[f64],
    family: &Family,
    link: ResolvedLink,
    nb_alpha: f64,
    next_eta: &mut [f64],
    next_mu: &mut [f64],
) -> (bool, f64) {
    let n_chunk = y_prop.len();
    let mut dev_sum = 0.0;

    match (family, link) {
        (Family::Binomial { .. }, ResolvedLink::Logit) => {
            let beta = &beta[..p];
            for (i, row) in x_data.chunks_exact(p).enumerate().take(n_chunk) {
                let mut e = offset[i];
                for (&xr, &bj) in row.iter().zip(beta.iter()) {
                    e += xr * bj;
                }
                if !e.is_finite() {
                    return (false, f64::NAN);
                }
                let ec = e.clamp(-35.0, 35.0);
                // Single exp + single log computes both mu and Bernoulli deviance
                let (m, neg_ln_m, neg_ln_1mm) = if ec >= 0.0 {
                    let t = (-ec).exp();
                    let l1p = if t > 1e-4 { (1.0 + t).ln() } else { t.ln_1p() };
                    ((1.0 / (1.0 + t)).clamp(1e-15, 1.0 - 1e-15), l1p, ec + l1p)
                } else {
                    let t = ec.exp();
                    let l1p = if t > 1e-4 { (1.0 + t).ln() } else { t.ln_1p() };
                    ((t / (1.0 + t)).clamp(1e-15, 1.0 - 1e-15), -ec + l1p, l1p)
                };
                next_eta[i] = e;
                next_mu[i] = m;
                let yi = y_prop[i];
                let d_unit = if yi == 0.0 {
                    2.0 * neg_ln_1mm
                } else if yi == 1.0 {
                    2.0 * neg_ln_m
                } else {
                    let t1 = yi * (yi / m).ln();
                    let t2 = (1.0 - yi) * ((1.0 - yi) / (1.0 - m)).ln();
                    2.0 * (t1 + t2).max(0.0)
                };
                dev_sum += eff_w[i] * d_unit;
            }
            (true, dev_sum)
        }
        (Family::Poisson, ResolvedLink::Log) => {
            for i in 0..n_chunk {
                let row = &x_data[i * p..(i + 1) * p];
                let mut e = offset[i];
                for j in 0..p {
                    e += row[j] * beta[j];
                }
                if !e.is_finite() {
                    return (false, f64::NAN);
                }
                let m = e.clamp(-35.0, 35.0).exp();
                if !m.is_finite() || m <= 0.0 {
                    return (false, f64::NAN);
                }
                next_eta[i] = e;
                next_mu[i] = m;
                let yi = y_prop[i];
                let t = if yi > 0.0 { yi * (yi / m).ln() } else { 0.0 };
                dev_sum += eff_w[i] * 2.0 * (t - (yi - m)).max(0.0);
            }
            (true, dev_sum)
        }
        _ => {
            for i in 0..n_chunk {
                let row = &x_data[i * p..(i + 1) * p];
                let mut e = offset[i];
                for j in 0..p {
                    e += row[j] * beta[j];
                }
                let m = link_mu(link, e);
                if !e.is_finite()
                    || !m.is_finite()
                    || (matches!(
                        family,
                        Family::Poisson
                            | Family::Gamma
                            | Family::InverseGaussian
                            | Family::NegativeBinomial { .. }
                    ) && m <= 0.0)
                    || (matches!(family, Family::Binomial { .. }) && (m <= 0.0 || m >= 1.0))
                {
                    return (false, f64::NAN);
                }
                next_eta[i] = e;
                next_mu[i] = m;
                dev_sum += eff_w[i] * unit_deviance(family, y_prop[i], m, nb_alpha);
            }
            (true, dev_sum)
        }
    }
}

fn run_irls(params: &IrlsParams<'_>, beta_init: Option<&[f64]>) -> Result<IrlsOutput> {
    let x = params.x;
    let y_prop = params.y_prop;
    let eff_w = params.eff_w;
    let offset = params.offset;
    let family = params.family;
    let link = params.link;
    let nb_alpha = params.nb_alpha;
    let tol = params.tol;
    let max_iter = params.max_iter;
    let n = x.rows;
    let p = x.cols;
    let n_threads = resolve_threads(params.threads, n);

    let mut eta = vec![0.0; n];
    let mut mu = if let Some(b0) = beta_init {
        for i in 0..n {
            eta[i] = dot(x.row(i), b0) + offset[i];
        }
        eta.iter().map(|&e| link_mu(link, e)).collect::<Vec<f64>>()
    } else {
        let m0 = initialize_mu(family, y_prop, eff_w);
        for i in 0..n {
            eta[i] = link_eta(link, m0[i]);
        }
        m0
    };

    let mut beta = if let Some(b0) = beta_init {
        b0.to_vec()
    } else {
        vec![0.0; p]
    };

    let mut deviance = if beta_init.is_some() {
        (0..n)
            .map(|i| eff_w[i] * unit_deviance(family, y_prop[i], mu[i], nb_alpha))
            .sum::<f64>()
    } else {
        f64::INFINITY
    };

    let mut w_work = vec![1.0; n];
    let mut xtwx = Mat::zeros(p, p);
    let mut xtwz = vec![0.0; p];
    let mut delta = vec![0.0; p];
    let mut next_beta = vec![0.0; p];
    let mut next_eta = vec![0.0; n];
    let mut next_mu = vec![0.0; n];

    let mut converged = false;
    let mut iters = 0;

    for iter in 0..max_iter {
        iters = iter + 1;

        if n_threads <= 1 {
            accumulate_irls_slice(
                &x.data,
                p,
                y_prop,
                eff_w,
                offset,
                &eta,
                &mu,
                &mut w_work,
                family,
                link,
                nb_alpha,
                &mut xtwx.data,
                &mut xtwz,
            );
        } else {
            let chunk_rows = n.div_ceil(n_threads);
            let mut partials: Vec<(Vec<f64>, Vec<f64>)> = Vec::with_capacity(n_threads);
            thread::scope(|s| {
                let mut handles = Vec::with_capacity(n_threads);
                let mut w_rem = w_work.as_mut_slice();
                for t in 0..n_threads {
                    let start = t * chunk_rows;
                    if start >= n {
                        break;
                    }
                    let end = ((t + 1) * chunk_rows).min(n);
                    let len = end - start;
                    let (w_chunk, rest) = w_rem.split_at_mut(len);
                    w_rem = rest;
                    let x_slice = &x.data[start * p..end * p];
                    let y_slice = &y_prop[start..end];
                    let ew_slice = &eff_w[start..end];
                    let off_slice = &offset[start..end];
                    let eta_slice = &eta[start..end];
                    let mu_slice = &mu[start..end];
                    handles.push(s.spawn(move || {
                        let mut loc_xtwx = vec![0.0; p * p];
                        let mut loc_xtwz = vec![0.0; p];
                        accumulate_irls_slice(
                            x_slice,
                            p,
                            y_slice,
                            ew_slice,
                            off_slice,
                            eta_slice,
                            mu_slice,
                            w_chunk,
                            family,
                            link,
                            nb_alpha,
                            &mut loc_xtwx,
                            &mut loc_xtwz,
                        );
                        (loc_xtwx, loc_xtwz)
                    }));
                }
                for h in handles {
                    if let Ok(res) = h.join() {
                        partials.push(res);
                    }
                }
            });
            xtwx.data.fill(0.0);
            xtwz.fill(0.0);
            for (loc_m, loc_v) in &partials {
                for j in 0..p {
                    xtwz[j] += loc_v[j];
                    let off = j * p;
                    for k in j..p {
                        xtwx.data[off + k] += loc_m[off + k];
                    }
                }
            }
        }
        for j in 0..p {
            for k in (j + 1)..p {
                xtwx.data[k * p + j] = xtwx.data[j * p + k];
            }
        }

        let beta_prop = spd_solve_vec(&xtwx, &xtwz)?;
        for j in 0..p {
            delta[j] = beta_prop[j] - beta[j];
        }

        // Step-halving for monotone deviance decrease (from iter > 0)
        let mut step = 1.0;
        let mut accepted = false;
        let mut next_dev = deviance;

        for halve in 0..30 {
            for j in 0..p {
                next_beta[j] = beta[j] + step * delta[j];
            }

            let (valid, dev_sum) = if n_threads <= 1 {
                eval_step_slice(
                    &x.data,
                    p,
                    &next_beta,
                    y_prop,
                    eff_w,
                    offset,
                    family,
                    link,
                    nb_alpha,
                    &mut next_eta,
                    &mut next_mu,
                )
            } else {
                let chunk_rows = n.div_ceil(n_threads);
                let mut all_valid = true;
                let mut total_dev = 0.0;
                let nb_ref = &next_beta;
                thread::scope(|s| {
                    let mut handles = Vec::with_capacity(n_threads);
                    let mut eta_rem = next_eta.as_mut_slice();
                    let mut mu_rem = next_mu.as_mut_slice();
                    for t in 0..n_threads {
                        let start = t * chunk_rows;
                        if start >= n {
                            break;
                        }
                        let end = ((t + 1) * chunk_rows).min(n);
                        let len = end - start;
                        let (e_chunk, e_rest) = eta_rem.split_at_mut(len);
                        eta_rem = e_rest;
                        let (m_chunk, m_rest) = mu_rem.split_at_mut(len);
                        mu_rem = m_rest;
                        let x_slice = &x.data[start * p..end * p];
                        let y_slice = &y_prop[start..end];
                        let ew_slice = &eff_w[start..end];
                        let off_slice = &offset[start..end];
                        handles.push(s.spawn(move || {
                            eval_step_slice(
                                x_slice, p, nb_ref, y_slice, ew_slice, off_slice, family, link,
                                nb_alpha, e_chunk, m_chunk,
                            )
                        }));
                    }
                    for h in handles {
                        match h.join() {
                            Ok((ok, d)) => {
                                if !ok {
                                    all_valid = false;
                                }
                                total_dev += d;
                            }
                            Err(_) => {
                                all_valid = false;
                            }
                        }
                    }
                });
                (all_valid, total_dev)
            };

            if valid
                && dev_sum.is_finite()
                && (iter == 0 && beta_init.is_none()
                    || dev_sum <= deviance + 1e-10 * (1.0 + deviance)
                    || halve == 29)
            {
                next_dev = dev_sum;
                accepted = true;
                break;
            }
            step *= 0.5;
        }

        if !accepted {
            return Err(GenmodError::NumericalFailure(
                "IRLS step-halving failed to find valid step".to_string(),
            ));
        }

        let max_db = beta
            .iter()
            .zip(next_beta.iter())
            .map(|(a, b)| (b - a).abs())
            .fold(0.0_f64, f64::max);
        let rel_dev = (deviance - next_dev).abs() / (0.1 + next_dev);

        beta.copy_from_slice(&next_beta);
        std::mem::swap(&mut eta, &mut next_eta);
        std::mem::swap(&mut mu, &mut next_mu);
        deviance = next_dev;

        if (iter > 0 || beta_init.is_some()) && max_db <= tol && rel_dev <= tol {
            // Recompute final working weights at converged mu
            match (family, link) {
                (Family::Binomial { .. }, ResolvedLink::Logit) => {
                    for i in 0..n {
                        w_work[i] = (eff_w[i] * mu[i] * (1.0 - mu[i])).max(1e-18);
                    }
                }
                (Family::Poisson, ResolvedLink::Log) => {
                    for i in 0..n {
                        w_work[i] = (eff_w[i] * mu[i]).max(1e-18);
                    }
                }
                _ => {
                    for i in 0..n {
                        let dmu = link_dmu_deta(link, eta[i], mu[i]);
                        let v = variance_fn(family, mu[i], nb_alpha);
                        w_work[i] = (eff_w[i] * (dmu * dmu) / v).max(1e-18);
                    }
                }
            }
            converged = true;
            break;
        }
    }

    Ok(IrlsOutput {
        beta,
        eta,
        mu,
        w_work,
        deviance,
        iterations: iters,
        converged,
    })
}

/// Estimates NB2 `theta = 1 / alpha` via exact Newton-Raphson score/information on the NB2 log-likelihood.
fn estimate_nb_theta_mle(y: &[f64], mu: &[f64], w: &[f64], theta_init: f64) -> (f64, f64) {
    let mut theta = theta_init.max(1e-4);
    for _ in 0..50 {
        let mut score = 0.0;
        let mut info = 0.0;
        for i in 0..y.len() {
            let yi = y[i];
            let mui = mu[i].max(1e-15);
            let wi = w[i];
            score += wi
                * (digamma(yi + theta) - digamma(theta) + theta.ln() + 1.0
                    - (yi + theta) / (mui + theta)
                    - (mui + theta).ln());
            info += wi
                * (-trigamma(yi + theta) + trigamma(theta) - 1.0 / theta + 2.0 / (mui + theta)
                    - (yi + theta) / ((mui + theta) * (mui + theta)));
        }
        if !info.is_finite() || info <= 1e-12 {
            break;
        }
        let step = score / info;
        let mut alpha_step = 1.0;
        while theta + alpha_step * step <= 1e-5 && alpha_step > 1e-6 {
            alpha_step *= 0.5;
        }
        theta = (theta + alpha_step * step).clamp(1e-5, 1e8);
        if (alpha_step * step).abs() <= 1e-10 * (1.0 + theta) {
            break;
        }
    }
    // Observed information at final theta
    let mut info = 0.0;
    for i in 0..y.len() {
        let yi = y[i];
        let mui = mu[i].max(1e-15);
        info += w[i]
            * (-trigamma(yi + theta) + trigamma(theta) - 1.0 / theta + 2.0 / (mui + theta)
                - (yi + theta) / ((mui + theta) * (mui + theta)));
    }
    let se_theta = if info > 1e-12 {
        (1.0 / info).sqrt()
    } else {
        f64::NAN
    };
    (theta, se_theta)
}

fn compute_null_deviance(
    family: &Family,
    y_prop: &[f64],
    eff_w: &[f64],
    offset: &[f64],
    link: ResolvedLink,
    nb_alpha: f64,
) -> f64 {
    let n = y_prop.len();
    let w_sum: f64 = eff_w.iter().sum();
    let y_bar = y_prop
        .iter()
        .zip(eff_w.iter())
        .map(|(y, w)| y * w)
        .sum::<f64>()
        / w_sum;
    let has_varying_offset = offset.iter().any(|&o| (o - offset[0]).abs() > 1e-12);
    if !has_varying_offset {
        if matches!(family, Family::Binomial { .. })
            && y_prop.iter().all(|&yi| yi == 0.0 || yi == 1.0)
        {
            let m0 = y_bar.clamp(1e-15, 1.0 - 1e-15);
            let sum_wy: f64 = y_prop.iter().zip(eff_w.iter()).map(|(&y, &w)| y * w).sum();
            return -2.0 * (sum_wy * m0.ln() + (w_sum - sum_wy) * (1.0 - m0).ln());
        }
        let m0 = match family {
            Family::Binomial { .. } => y_bar.clamp(1e-15, 1.0 - 1e-15),
            Family::Poisson
            | Family::Gamma
            | Family::InverseGaussian
            | Family::NegativeBinomial { .. }
            | Family::Tweedie { .. } => y_bar.max(1e-12),
            Family::Gaussian => y_bar,
        };
        return (0..n)
            .map(|i| eff_w[i] * unit_deviance(family, y_prop[i], m0, nb_alpha))
            .sum();
    }
    let x_null = Mat::from_vec(n, 1, vec![1.0; n]);
    if let Ok(xn) = x_null {
        let irls_p = IrlsParams {
            x: &xn,
            y_prop,
            eff_w,
            offset,
            family,
            link,
            nb_alpha,
            tol: 1e-10,
            max_iter: 100,
            threads: 1,
        };
        if let Ok(out) = run_irls(&irls_p, None) {
            return out.deviance;
        }
    }
    (0..n)
        .map(|i| eff_w[i] * unit_deviance(family, y_prop[i], y_bar, nb_alpha))
        .sum()
}

fn estimate_gamma_phi_mle(y: &[f64], mu: &[f64], w: &[f64]) -> Result<f64> {
    let w_sum: f64 = w.iter().sum();
    let mut sum_log = 0.0;
    for i in 0..y.len() {
        let r = y[i] / mu[i].max(1e-15);
        sum_log += w[i] * (r - 1.0 - r.ln());
    }
    let d_bar = (2.0 * sum_log / w_sum).max(1e-12);
    let mut nu = 2.0 / d_bar;
    for _ in 0..50 {
        let g = nu.ln() - digamma(nu) - 0.5 * d_bar;
        let gp = 1.0 / nu - trigamma(nu);
        if gp.abs() < 1e-15 {
            break;
        }
        let step = g / gp;
        nu = (nu - step).clamp(1e-6, 1e8);
        if step.abs() <= 1e-12 * (1.0 + nu) {
            break;
        }
    }
    Ok(1.0 / nu)
}

fn estimate_tweedie_phi_mle(
    y: &[f64],
    mu: &[f64],
    w: &[f64],
    power: f64,
    phi_init: f64,
) -> Result<f64> {
    let log_phi_0 = phi_init.max(1e-6).ln();
    let mut lo = log_phi_0 - 4.0;
    let mut hi = log_phi_0 + 4.0;
    // Golden-section search on negative log-likelihood over log(phi)
    let eval_nll = |lp: f64| -> f64 {
        let phi = lp.exp();
        let mut ll = 0.0;
        for i in 0..y.len() {
            if let Ok(ld) = log_tweedie_density(y[i], mu[i], phi, power) {
                ll += w[i] * ld;
            } else {
                return 1e30;
            }
        }
        -ll
    };
    let gr = (5.0_f64.sqrt() - 1.0) / 2.0;
    let mut c = hi - gr * (hi - lo);
    let mut d = lo + gr * (hi - lo);
    let mut fc = eval_nll(c);
    let mut fd = eval_nll(d);
    for _ in 0..60 {
        if fc < fd {
            hi = d;
            d = c;
            fd = fc;
            c = hi - gr * (hi - lo);
            fc = eval_nll(c);
        } else {
            lo = c;
            c = d;
            fc = fd;
            d = lo + gr * (hi - lo);
            fd = eval_nll(d);
        }
        if (hi - lo) < 1e-10 {
            break;
        }
    }
    Ok((0.5 * (lo + hi)).exp())
}

struct LlInputs<'a> {
    family: &'a Family,
    y_raw: &'a [f64],
    y_prop: &'a [f64],
    mu: &'a [f64],
    prior_w: &'a [f64],
    eff_w: &'a [f64],
    phi: f64,
    nb_alpha: f64,
}

fn compute_log_likelihood(inp: &LlInputs<'_>) -> Result<f64> {
    let family = inp.family;
    let y_raw = inp.y_raw;
    let y_prop = inp.y_prop;
    let mu = inp.mu;
    let prior_w = inp.prior_w;
    let eff_w = inp.eff_w;
    let phi = inp.phi;
    let nb_alpha = inp.nb_alpha;
    let n = y_prop.len();
    let mut ll = 0.0;
    match family {
        Family::Gaussian => {
            let w_sum: f64 = prior_w.iter().sum();
            let rss: f64 = (0..n)
                .map(|i| prior_w[i] * (y_prop[i] - mu[i]).powi(2))
                .sum();
            ll = -0.5
                * (w_sum * (2.0 * PI * phi).ln() - prior_w.iter().map(|w| w.ln()).sum::<f64>()
                    + rss / phi);
        }
        Family::Binomial { trials } => {
            for i in 0..n {
                let m = mu[i].clamp(1e-15, 1.0 - 1e-15);
                let (k, tr) = if let Some(t) = trials {
                    (y_raw[i], t[i])
                } else {
                    (y_raw[i], 1.0)
                };
                let comb = if trials.is_some() {
                    let ni = tr.round();
                    let ki = k.round();
                    if (tr - ni).abs() < 1e-9 && (k - ki).abs() < 1e-9 {
                        ln_binom(ni as usize, ki as usize)
                    } else {
                        ln_gamma(tr + 1.0) - ln_gamma(k + 1.0) - ln_gamma(tr - k + 1.0)
                    }
                } else {
                    0.0
                };
                ll += prior_w[i] * (comb + k * m.ln() + (tr - k) * (1.0 - m).ln());
            }
        }
        Family::Poisson => {
            for i in 0..n {
                let m = mu[i].max(1e-15);
                let y = y_prop[i];
                ll += prior_w[i] * (y * m.ln() - m - ln_gamma(y + 1.0));
            }
        }
        Family::Gamma => {
            let shape = 1.0 / phi.max(1e-15);
            for i in 0..n {
                let m = mu[i].max(1e-15);
                let y = y_prop[i].max(1e-15);
                ll += prior_w[i]
                    * (shape * shape.ln() - ln_gamma(shape) + (shape - 1.0) * y.ln()
                        - shape * m.ln()
                        - y / (phi * m));
            }
        }
        Family::InverseGaussian => {
            for i in 0..n {
                let m = mu[i].max(1e-15);
                let y = y_prop[i].max(1e-15);
                ll += prior_w[i]
                    * (-0.5 * (2.0 * PI * phi * y.powi(3)).ln()
                        - (y - m).powi(2) / (2.0 * phi * m * m * y));
            }
        }
        Family::NegativeBinomial { .. } => {
            if nb_alpha <= 1e-12 {
                for i in 0..n {
                    let m = mu[i].max(1e-15);
                    let y = y_prop[i];
                    ll += prior_w[i] * (y * m.ln() - m - ln_gamma(y + 1.0));
                }
            } else {
                let theta = 1.0 / nb_alpha;
                for i in 0..n {
                    let m = mu[i].max(1e-15);
                    let y = y_prop[i];
                    ll += prior_w[i]
                        * (ln_gamma(y + theta) - ln_gamma(theta) - ln_gamma(y + 1.0)
                            + theta * theta.ln()
                            + y * m.ln()
                            - (y + theta) * (m + theta).ln());
                }
            }
        }
        Family::Tweedie { power } => {
            for i in 0..n {
                ll += eff_w[i] * log_tweedie_density(y_prop[i], mu[i], phi, *power)?;
            }
        }
    }
    Ok(ll)
}

/// Fits an exponential-family Generalized Linear Model (`PROC GENMOD`).
///
/// Automatically aliases linearly dependent columns via column-pivoted Householder QR when
/// `config.allow_rank_deficient` is enabled and the full-rank Cholesky system is singular.
pub fn fit_glm(x: &Mat, y: &[f64], config: &GlmConfig) -> Result<GlmResult> {
    let full_attempt = fit_glm_full_rank(x, y, config);
    let needs_rank_fallback = match &full_attempt {
        Ok(res) => !res.converged && config.allow_rank_deficient && x.cols > 1,
        Err(GenmodError::SingularMatrix(_)) => config.allow_rank_deficient && x.cols > 1,
        Err(_) => false,
    };
    if !needs_rank_fallback {
        return full_attempt;
    }

    let (active, aliased) = rank_revealing_columns(x, 1e-10)?;
    if active.is_empty() {
        return Err(GenmodError::SingularMatrix(
            "design matrix has numerical rank 0".to_string(),
        ));
    }
    if active.len() == x.cols {
        return full_attempt;
    }
    let x_red = x.select_columns(&active);
    let mut sub_cfg = config.clone();
    sub_cfg.allow_rank_deficient = false;
    let sub = fit_glm_full_rank(&x_red, y, &sub_cfg)?;

    let p = x.cols;
    let rank = active.len();
    let mut beta = vec![0.0; p];
    let mut std_errors = vec![0.0; p];
    let mut robust_std_errors = vec![0.0; p];
    let mut z_stats = vec![0.0; p];
    let mut p_values = vec![1.0; p];
    let mut cov_model = Mat::zeros(p, p);
    let mut cov_robust = Mat::zeros(p, p);

    for (ai, &gi) in active.iter().enumerate() {
        beta[gi] = sub.beta[ai];
        std_errors[gi] = sub.std_errors[ai];
        robust_std_errors[gi] = sub.robust_std_errors[ai];
        z_stats[gi] = sub.z_stats[ai];
        p_values[gi] = sub.p_values[ai];
        for (aj, &gj) in active.iter().enumerate() {
            cov_model.set(gi, gj, sub.cov_model.get(ai, aj));
            cov_robust.set(gi, gj, sub.cov_robust.get(ai, aj));
        }
    }

    Ok(GlmResult {
        beta,
        std_errors,
        robust_std_errors,
        cov_model,
        cov_robust,
        z_stats,
        p_values,
        eta: sub.eta,
        mu: sub.mu,
        working_weights: sub.working_weights,
        hat_diag: sub.hat_diag,
        cooks_distance: sub.cooks_distance,
        raw_residuals: sub.raw_residuals,
        pearson_residuals: sub.pearson_residuals,
        deviance_residuals: sub.deviance_residuals,
        deviance: sub.deviance,
        null_deviance: sub.null_deviance,
        pearson_chi2: sub.pearson_chi2,
        dispersion: sub.dispersion,
        log_likelihood: sub.log_likelihood,
        aic: sub.aic,
        bic: sub.bic,
        nb_alpha: sub.nb_alpha,
        nb_alpha_se: sub.nb_alpha_se,
        rank,
        aliased,
        df_resid: sub.df_resid,
        n_obs: sub.n_obs,
        iterations: sub.iterations,
        converged: sub.converged,
    })
}

fn fit_glm_full_rank(x: &Mat, y: &[f64], config: &GlmConfig) -> Result<GlmResult> {
    let (y_prop, eff_w, offset) = validate_glm_inputs(x, y, config)?;
    let link = resolve_link(&config.family, config.link)?;
    let n = x.rows;
    let p = x.cols;
    let n_threads = resolve_threads(config.threads, n);

    let (mut nb_alpha, mut nb_alpha_se, beta, eta, mu, w_work, deviance, iterations, converged) =
        match &config.family {
            Family::NegativeBinomial { alpha: None } => {
                // Alternating Poisson init -> theta MLE -> NB2 IRLS loop (MASS::glm.nb)
                let pois_fam = Family::Poisson;
                let pois_p = IrlsParams {
                    x,
                    y_prop: &y_prop,
                    eff_w: &eff_w,
                    offset: &offset,
                    family: &pois_fam,
                    link,
                    nb_alpha: 0.0,
                    tol: config.tol,
                    max_iter: config.max_iter,
                    threads: config.threads,
                };
                let pois_out = run_irls(&pois_p, None)?;
                let mut b = pois_out.beta;
                let mut m = pois_out.mu;
                let mut tot_it = pois_out.iterations;
                let mut theta_est = {
                    // Method of moments init for theta
                    let sum_sq: f64 = (0..n)
                        .map(|i| eff_w[i] * (y_prop[i] - m[i]).powi(2) / (m[i] * m[i]).max(1e-12))
                        .sum();
                    let df = (n - p).max(1) as f64;
                    let a0 = ((sum_sq / df) - 1.0 / (m.iter().sum::<f64>() / n as f64)).max(0.01);
                    (1.0 / a0).clamp(0.05, 1e4)
                };
                let (mut th, mut se_th) = estimate_nb_theta_mle(&y_prop, &m, &eff_w, theta_est);
                theta_est = th;
                let mut e_cur = vec![0.0; n];
                let mut w_cur = vec![1.0; n];
                let mut dev_cur = 0.0;
                let mut conv_all = false;
                for _outer in 0..30 {
                    let alpha_cur = 1.0 / theta_est;
                    let nb_p = IrlsParams {
                        x,
                        y_prop: &y_prop,
                        eff_w: &eff_w,
                        offset: &offset,
                        family: &config.family,
                        link,
                        nb_alpha: alpha_cur,
                        tol: config.tol,
                        max_iter: config.max_iter,
                        threads: config.threads,
                    };
                    let out = run_irls(&nb_p, Some(&b))?;
                    tot_it += out.iterations;
                    let (th_new, se_th_new) =
                        estimate_nb_theta_mle(&y_prop, &out.mu, &eff_w, theta_est);
                    let db = out
                        .beta
                        .iter()
                        .zip(b.iter())
                        .map(|(u, v)| (u - v).abs())
                        .fold(0.0_f64, f64::max);
                    let dth = (th_new - theta_est).abs() / (1.0 + theta_est);
                    b = out.beta;
                    e_cur = out.eta;
                    m = out.mu;
                    w_cur = out.w_work;
                    dev_cur = out.deviance;
                    theta_est = th_new;
                    th = th_new;
                    se_th = se_th_new;
                    if out.converged && db <= 1e-9 && dth <= 1e-9 {
                        conv_all = true;
                        break;
                    }
                }
                let alpha_fin = 1.0 / th;
                let alpha_se = if se_th.is_finite() {
                    Some(se_th / (th * th))
                } else {
                    None
                };
                (
                    alpha_fin, alpha_se, b, e_cur, m, w_cur, dev_cur, tot_it, conv_all,
                )
            }
            Family::NegativeBinomial { alpha: Some(a) } => {
                let p_irls = IrlsParams {
                    x,
                    y_prop: &y_prop,
                    eff_w: &eff_w,
                    offset: &offset,
                    family: &config.family,
                    link,
                    nb_alpha: *a,
                    tol: config.tol,
                    max_iter: config.max_iter,
                    threads: config.threads,
                };
                let out = run_irls(&p_irls, None)?;
                (
                    *a,
                    None,
                    out.beta,
                    out.eta,
                    out.mu,
                    out.w_work,
                    out.deviance,
                    out.iterations,
                    out.converged,
                )
            }
            _ => {
                let p_irls = IrlsParams {
                    x,
                    y_prop: &y_prop,
                    eff_w: &eff_w,
                    offset: &offset,
                    family: &config.family,
                    link,
                    nb_alpha: 0.0,
                    tol: config.tol,
                    max_iter: config.max_iter,
                    threads: config.threads,
                };
                let out = run_irls(&p_irls, None)?;
                (
                    0.0,
                    None,
                    out.beta,
                    out.eta,
                    out.mu,
                    out.w_work,
                    out.deviance,
                    out.iterations,
                    out.converged,
                )
            }
        };

    let df_resid = n.saturating_sub(p).max(1);

    // Fused pass 1: compute X^T W X, HC0 meat, residuals, and pearson_chi2 in ONE scan over X
    let mut raw_residuals = vec![0.0; n];
    let mut pearson_residuals = vec![0.0; n];
    let mut deviance_residuals = vec![0.0; n];
    let mut pearson_chi2 = 0.0;
    let mut xtwx = Mat::zeros(p, p);
    let mut meat = Mat::zeros(p, p);
    let is_binom_logit = matches!(
        (&config.family, link),
        (Family::Binomial { .. }, ResolvedLink::Logit)
    );

    if n_threads <= 1 {
        let xtwx_data = &mut xtwx.data;
        let meat_data = &mut meat.data;
        if is_binom_logit {
            let mut loc_x = [0.0_f64; 256];
            let mut loc_m = [0.0_f64; 256];
            let use_stack = p <= 16;
            for (i, row) in x.data.chunks_exact(p).enumerate().take(n) {
                let m = mu[i];
                let yi = y_prop[i];
                let ew = eff_w[i];
                let r = yi - m;
                let v = (m * (1.0 - m)).max(1e-15);
                let pr = (ew / v).sqrt() * r;
                let d_unit = if yi == 0.0 {
                    -2.0 * (1.0 - m).ln()
                } else if yi == 1.0 {
                    -2.0 * m.ln()
                } else {
                    unit_deviance(&config.family, yi, m, nb_alpha)
                };
                raw_residuals[i] = r;
                pearson_residuals[i] = pr;
                let d_sqrt = (ew * d_unit).max(0.0).sqrt();
                deviance_residuals[i] = if r >= 0.0 { d_sqrt } else { -d_sqrt };
                pearson_chi2 += pr * pr;

                let wi = w_work[i];
                let sc = ew * r;
                let s2 = sc * sc;
                if use_stack {
                    for j in 0..p {
                        let xa = row[j];
                        let wxa = wi * xa;
                        let sxa = s2 * xa;
                        let x_r = &mut loc_x[j * 16..j * 16 + p];
                        let m_r = &mut loc_m[j * 16..j * 16 + p];
                        for ((dx, dm), &xb) in
                            x_r[j..].iter_mut().zip(m_r[j..].iter_mut()).zip(&row[j..])
                        {
                            *dx += wxa * xb;
                            *dm += sxa * xb;
                        }
                    }
                } else {
                    for a in 0..p {
                        let xa = row[a];
                        let wxa = wi * xa;
                        let sxa = s2 * xa;
                        let off = a * p;
                        for b in a..p {
                            let xb = row[b];
                            xtwx_data[off + b] += wxa * xb;
                            meat_data[off + b] += sxa * xb;
                        }
                    }
                }
            }
            if use_stack {
                for j in 0..p {
                    for k in j..p {
                        xtwx_data[j * p + k] = loc_x[j * 16 + k];
                        meat_data[j * p + k] = loc_m[j * 16 + k];
                    }
                }
            }
        } else {
            for i in 0..n {
                let r = y_prop[i] - mu[i];
                let v = variance_fn(&config.family, mu[i], nb_alpha);
                let pr = eff_w[i].sqrt() * r / v.sqrt();
                let d_i = eff_w[i] * unit_deviance(&config.family, y_prop[i], mu[i], nb_alpha);
                let sign = if r >= 0.0 { 1.0 } else { -1.0 };
                raw_residuals[i] = r;
                pearson_residuals[i] = pr;
                deviance_residuals[i] = sign * d_i.max(0.0).sqrt();
                pearson_chi2 += pr * pr;

                let wi = w_work[i];
                let dmu = link_dmu_deta(link, eta[i], mu[i]);
                let score_scale = eff_w[i] * r * dmu / v;
                let s2 = score_scale * score_scale;
                let row = &x.data[i * p..(i + 1) * p];
                for a in 0..p {
                    let xa = row[a];
                    let wxa = wi * xa;
                    let sxa = s2 * xa;
                    let off = a * p;
                    for b in a..p {
                        let xb = row[b];
                        xtwx_data[off + b] += wxa * xb;
                        meat_data[off + b] += sxa * xb;
                    }
                }
            }
        }
    } else {
        let chunk_rows = n.div_ceil(n_threads);
        let fam_ref = &config.family;
        let mut chunk_results: Vec<(f64, Vec<f64>, Vec<f64>)> = Vec::with_capacity(n_threads);
        thread::scope(|s| {
            let mut handles = Vec::with_capacity(n_threads);
            let mut raw_rem = raw_residuals.as_mut_slice();
            let mut pr_rem = pearson_residuals.as_mut_slice();
            let mut dr_rem = deviance_residuals.as_mut_slice();
            for t in 0..n_threads {
                let start = t * chunk_rows;
                if start >= n {
                    break;
                }
                let end = ((t + 1) * chunk_rows).min(n);
                let len = end - start;
                let (raw_c, raw_r) = raw_rem.split_at_mut(len);
                raw_rem = raw_r;
                let (pr_c, pr_r) = pr_rem.split_at_mut(len);
                pr_rem = pr_r;
                let (dr_c, dr_r) = dr_rem.split_at_mut(len);
                dr_rem = dr_r;

                let x_slice = &x.data[start * p..end * p];
                let y_slice = &y_prop[start..end];
                let ew_slice = &eff_w[start..end];
                let eta_slice = &eta[start..end];
                let mu_slice = &mu[start..end];
                let w_slice = &w_work[start..end];
                handles.push(s.spawn(move || {
                    let mut loc_x2 = 0.0;
                    let mut loc_xtwx = vec![0.0; p * p];
                    let mut loc_meat = vec![0.0; p * p];
                    if is_binom_logit {
                        let mut sx = [0.0_f64; 256];
                        let mut sm = [0.0_f64; 256];
                        let use_stack = p <= 16;
                        for (idx, row) in x_slice.chunks_exact(p).enumerate().take(len) {
                            let m = mu_slice[idx];
                            let yi = y_slice[idx];
                            let ew = ew_slice[idx];
                            let r = yi - m;
                            let v = (m * (1.0 - m)).max(1e-15);
                            let pr = (ew / v).sqrt() * r;
                            let d_unit = if yi == 0.0 {
                                -2.0 * (1.0 - m).ln()
                            } else if yi == 1.0 {
                                -2.0 * m.ln()
                            } else {
                                unit_deviance(fam_ref, yi, m, nb_alpha)
                            };
                            raw_c[idx] = r;
                            pr_c[idx] = pr;
                            let ds = (ew * d_unit).max(0.0).sqrt();
                            dr_c[idx] = if r >= 0.0 { ds } else { -ds };
                            loc_x2 += pr * pr;

                            let wi = w_slice[idx];
                            let sc = ew * r;
                            let s2 = sc * sc;
                            if use_stack {
                                for j in 0..p {
                                    let xa = row[j];
                                    let wxa = wi * xa;
                                    let sxa = s2 * xa;
                                    let xr = &mut sx[j * 16..j * 16 + p];
                                    let mr = &mut sm[j * 16..j * 16 + p];
                                    for ((dx, dm), &xb) in
                                        xr[j..].iter_mut().zip(mr[j..].iter_mut()).zip(&row[j..])
                                    {
                                        *dx += wxa * xb;
                                        *dm += sxa * xb;
                                    }
                                }
                            } else {
                                for a in 0..p {
                                    let xa = row[a];
                                    let wxa = wi * xa;
                                    let sxa = s2 * xa;
                                    let off = a * p;
                                    for b in a..p {
                                        let xb = row[b];
                                        loc_xtwx[off + b] += wxa * xb;
                                        loc_meat[off + b] += sxa * xb;
                                    }
                                }
                            }
                        }
                        if use_stack {
                            for j in 0..p {
                                for k in j..p {
                                    loc_xtwx[j * p + k] = sx[j * 16 + k];
                                    loc_meat[j * p + k] = sm[j * 16 + k];
                                }
                            }
                        }
                    } else {
                        for idx in 0..len {
                            let r = y_slice[idx] - mu_slice[idx];
                            let v = variance_fn(fam_ref, mu_slice[idx], nb_alpha);
                            let pr = ew_slice[idx].sqrt() * r / v.sqrt();
                            let d_i = ew_slice[idx]
                                * unit_deviance(fam_ref, y_slice[idx], mu_slice[idx], nb_alpha);
                            let sign = if r >= 0.0 { 1.0 } else { -1.0 };
                            raw_c[idx] = r;
                            pr_c[idx] = pr;
                            dr_c[idx] = sign * d_i.max(0.0).sqrt();
                            loc_x2 += pr * pr;

                            let wi = w_slice[idx];
                            let dmu = link_dmu_deta(link, eta_slice[idx], mu_slice[idx]);
                            let score_scale = ew_slice[idx] * r * dmu / v;
                            let s2 = score_scale * score_scale;
                            let row = &x_slice[idx * p..(idx + 1) * p];
                            for a in 0..p {
                                let xa = row[a];
                                let wxa = wi * xa;
                                let sxa = s2 * xa;
                                let off = a * p;
                                for b in a..p {
                                    let xb = row[b];
                                    loc_xtwx[off + b] += wxa * xb;
                                    loc_meat[off + b] += sxa * xb;
                                }
                            }
                        }
                    }
                    (loc_x2, loc_xtwx, loc_meat)
                }));
            }
            for h in handles {
                if let Ok(res) = h.join() {
                    chunk_results.push(res);
                }
            }
        });
        for (loc_x2, loc_x, loc_m) in &chunk_results {
            pearson_chi2 += loc_x2;
            for a in 0..p {
                let off = a * p;
                for b in a..p {
                    xtwx.data[off + b] += loc_x[off + b];
                    meat.data[off + b] += loc_m[off + b];
                }
            }
        }
    }
    for a in 0..p {
        for b in (a + 1)..p {
            xtwx.data[b * p + a] = xtwx.data[a * p + b];
            meat.data[b * p + a] = meat.data[a * p + b];
        }
    }
    let xtwx_inv = lu_inv(&xtwx)?;

    let disp_method = config.dispersion.unwrap_or(match config.family {
        Family::Binomial { .. } | Family::Poisson | Family::NegativeBinomial { .. } => {
            DispersionMethod::Fixed(1.0)
        }
        Family::Gaussian | Family::Gamma | Family::InverseGaussian | Family::Tweedie { .. } => {
            DispersionMethod::Pearson
        }
    });

    let dispersion = match disp_method {
        DispersionMethod::Fixed(phi) => {
            if !phi.is_finite() || phi <= 0.0 {
                return Err(GenmodError::InvalidInput(
                    "fixed dispersion must be > 0".to_string(),
                ));
            }
            phi
        }
        DispersionMethod::Pearson => pearson_chi2 / df_resid as f64,
        DispersionMethod::Deviance => deviance / df_resid as f64,
        DispersionMethod::Mle => match config.family {
            Family::Gaussian | Family::InverseGaussian => {
                let w_sum: f64 = config.weights.as_ref().map_or(n as f64, |w| w.iter().sum());
                deviance / w_sum.max(1e-12)
            }
            Family::Gamma => {
                let pw_slice = config.weights.as_deref().unwrap_or(&eff_w);
                estimate_gamma_phi_mle(&y_prop, &mu, pw_slice)?
            }
            Family::Tweedie { power } => {
                let p_est = (pearson_chi2 / df_resid as f64).max(1e-6);
                estimate_tweedie_phi_mle(&y_prop, &mu, &eff_w, power, p_est)?
            }
            Family::Binomial { .. } | Family::Poisson | Family::NegativeBinomial { .. } => 1.0,
        },
    };

    // Fused pass 2: hat_diag and cooks_distance in a single cache-friendly pass
    let p_phi = (p as f64) * dispersion.max(1e-15);
    let mut hat_diag = vec![0.0; n];
    let mut cooks_distance = vec![0.0; n];
    if n_threads <= 1 {
        for i in 0..n {
            let row = &x.data[i * p..(i + 1) * p];
            let h = (w_work[i] * quad_form_sym(&xtwx_inv, row)).clamp(0.0, 1.0);
            hat_diag[i] = h;
            let hc = h.min(1.0 - 1e-12);
            let omh = 1.0 - hc;
            let pr = pearson_residuals[i];
            cooks_distance[i] = (pr * pr / p_phi) * (hc / (omh * omh));
        }
    } else {
        let chunk_rows = n.div_ceil(n_threads);
        let inv_ref = &xtwx_inv;
        thread::scope(|s| {
            let mut h_rem = hat_diag.as_mut_slice();
            let mut c_rem = cooks_distance.as_mut_slice();
            for t in 0..n_threads {
                let start = t * chunk_rows;
                if start >= n {
                    break;
                }
                let end = ((t + 1) * chunk_rows).min(n);
                let len = end - start;
                let (h_c, h_r) = h_rem.split_at_mut(len);
                h_rem = h_r;
                let (c_c, c_r) = c_rem.split_at_mut(len);
                c_rem = c_r;
                let x_slice = &x.data[start * p..end * p];
                let w_slice = &w_work[start..end];
                let pr_slice = &pearson_residuals[start..end];
                s.spawn(move || {
                    for idx in 0..len {
                        let row = &x_slice[idx * p..(idx + 1) * p];
                        let h = (w_slice[idx] * quad_form_sym(inv_ref, row)).clamp(0.0, 1.0);
                        h_c[idx] = h;
                        let hc = h.min(1.0 - 1e-12);
                        let omh = 1.0 - hc;
                        let pr = pr_slice[idx];
                        c_c[idx] = (pr * pr / p_phi) * (hc / (omh * omh));
                    }
                });
            }
        });
    }

    let mut cov_model = Mat::zeros(p, p);
    for i in 0..(p * p) {
        cov_model.data[i] = dispersion * xtwx_inv.data[i];
    }
    let cov_robust = xtwx_inv.mul_mat(&meat)?.mul_mat(&xtwx_inv)?;

    let std_errors: Vec<f64> = (0..p)
        .map(|j| cov_model.get(j, j).max(0.0).sqrt())
        .collect();
    let robust_std_errors: Vec<f64> = (0..p)
        .map(|j| cov_robust.get(j, j).max(0.0).sqrt())
        .collect();
    let z_stats: Vec<f64> = beta
        .iter()
        .zip(std_errors.iter())
        .map(|(b, se)| if *se > 0.0 { b / se } else { 0.0 })
        .collect();
    let p_values: Vec<f64> = z_stats.iter().map(|&z| two_sided_norm_p(z)).collect();

    let null_deviance =
        compute_null_deviance(&config.family, &y_prop, &eff_w, &offset, link, nb_alpha);
    let log_likelihood = if matches!(config.family, Family::Binomial { trials: None })
        && y.iter().all(|&yi| yi == 0.0 || yi == 1.0)
    {
        -0.5 * deviance
    } else {
        let owned_pw;
        let pw_slice: &[f64] = match (&config.family, &config.weights) {
            (_, Some(w)) => w.as_slice(),
            (Family::Binomial { trials: Some(_) }, None) => {
                owned_pw = vec![1.0; n];
                &owned_pw
            }
            (_, None) => &eff_w,
        };
        compute_log_likelihood(&LlInputs {
            family: &config.family,
            y_raw: y,
            y_prop: &y_prop,
            mu: &mu,
            prior_w: pw_slice,
            eff_w: &eff_w,
            phi: dispersion,
            nb_alpha,
        })?
    };

    let k_params = p as f64
        + match config.family {
            Family::Gaussian | Family::Gamma | Family::InverseGaussian | Family::Tweedie { .. } => {
                1.0
            }
            Family::NegativeBinomial { alpha: None } => 1.0,
            _ => 0.0,
        };
    let aic = -2.0 * log_likelihood + 2.0 * k_params;
    let bic = -2.0 * log_likelihood + k_params * (n as f64).ln();

    if !matches!(config.family, Family::NegativeBinomial { .. }) {
        nb_alpha = 0.0;
        nb_alpha_se = None;
    }

    Ok(GlmResult {
        beta,
        std_errors,
        robust_std_errors,
        cov_model,
        cov_robust,
        z_stats,
        p_values,
        eta,
        mu,
        working_weights: w_work,
        hat_diag,
        cooks_distance,
        raw_residuals,
        pearson_residuals,
        deviance_residuals,
        deviance,
        null_deviance,
        pearson_chi2,
        dispersion,
        log_likelihood,
        aic,
        bic,
        nb_alpha: if matches!(config.family, Family::NegativeBinomial { .. }) {
            Some(nb_alpha)
        } else {
            None
        },
        nb_alpha_se,
        rank: p,
        aliased: vec![false; p],
        df_resid: n.saturating_sub(p),
        n_obs: n,
        iterations,
        converged,
    })
}

/// Computes exact profile-likelihood confidence intervals `[lower, upper]` for each GLM coefficient.
///
/// Solves `2 * (ll_hat - ll_profile(beta_j)) = chi2_{1, level}` via bracketed Brent root-finding
/// with inner constrained IRLS/Newton optimization over `beta_{-j}`.
pub fn glm_profile_likelihood_cis(
    x: &Mat,
    y: &[f64],
    config: &GlmConfig,
    fit: &GlmResult,
    level: f64,
) -> Result<Vec<(f64, f64)>> {
    if level <= 0.0 || level >= 1.0 {
        return Err(GenmodError::InvalidInput(
            "confidence level must be in (0, 1)".to_string(),
        ));
    }
    let (y_prop, eff_w, offset) = validate_glm_inputs(x, y, config)?;
    let link = resolve_link(&config.family, config.link)?;
    let n = x.rows;
    let p = x.cols;
    let prior_w = config.weights.clone().unwrap_or_else(|| vec![1.0; n]);
    let nb_alpha = fit.nb_alpha.unwrap_or(0.0);
    let crit = crate::math::chi2_ppf(level, 1.0)?;
    let ll_hat = fit.log_likelihood;
    let disp = fit.dispersion;
    let w_sum: f64 = prior_w.iter().sum();
    let fixed_disp = matches!(config.dispersion, Some(DispersionMethod::Fixed(_)));
    let _ = chi2_sf(crit, 1.0);

    // For fixed-dispersion or discrete families, profile deviance / log-likelihood ratio:
    // Use scaled deviance ratio D(beta_j) - D_hat = crit * disp (or 2 * (ll_hat - ll) = crit).
    let eval_prof = |col_j: usize, val_j: f64, warm: &[f64]| -> Result<(f64, Vec<f64>)> {
        if p == 1 {
            let mut mu = Vec::with_capacity(n);
            for (i, &off_i) in offset.iter().enumerate() {
                let e = x.get(i, 0) * val_j + off_i;
                mu.push(link_mu(link, e));
            }
            let stat = match config.family {
                Family::Gaussian if !fixed_disp => {
                    let dev_sub: f64 = (0..n)
                        .map(|i| {
                            eff_w[i] * unit_deviance(&config.family, y_prop[i], mu[i], nb_alpha)
                        })
                        .sum();
                    w_sum * (dev_sub / fit.deviance.max(1e-15)).ln()
                }
                Family::Gaussian
                | Family::Binomial { .. }
                | Family::Poisson
                | Family::NegativeBinomial { .. } => {
                    let ll = compute_log_likelihood(&LlInputs {
                        family: &config.family,
                        y_raw: y,
                        y_prop: &y_prop,
                        mu: &mu,
                        prior_w: &prior_w,
                        eff_w: &eff_w,
                        phi: disp,
                        nb_alpha,
                    })?;
                    2.0 * (ll_hat - ll)
                }
                _ => {
                    let dev_sub: f64 = (0..n)
                        .map(|i| {
                            eff_w[i] * unit_deviance(&config.family, y_prop[i], mu[i], nb_alpha)
                        })
                        .sum();
                    (dev_sub - fit.deviance) / disp.max(1e-15)
                }
            };
            return Ok((stat - crit, vec![val_j]));
        }
        let mut x_sub = Mat::zeros(n, p - 1);
        let mut off_sub = Vec::with_capacity(n);
        let mut b_sub_init = Vec::with_capacity(p - 1);
        for (i, &off_i) in offset.iter().enumerate() {
            let mut c_out = 0;
            for c in 0..p {
                if c == col_j {
                    continue;
                }
                x_sub.set(i, c_out, x.get(i, c));
                c_out += 1;
            }
            off_sub.push(off_i + x.get(i, col_j) * val_j);
        }
        for (c, &wc) in warm.iter().enumerate() {
            if c != col_j {
                b_sub_init.push(wc);
            }
        }
        let irls_p = IrlsParams {
            x: &x_sub,
            y_prop: &y_prop,
            eff_w: &eff_w,
            offset: &off_sub,
            family: &config.family,
            link,
            nb_alpha,
            tol: 1e-11,
            max_iter: 150,
            threads: 1,
        };
        let sub_out = run_irls(&irls_p, Some(&b_sub_init))?;
        let stat = match config.family {
            Family::Gaussian if !fixed_disp => {
                // Profile over sigma^2 with prior weights: (sum w_i) * ln(dev_sub / dev_hat)
                w_sum * (sub_out.deviance / fit.deviance.max(1e-15)).ln()
            }
            Family::Gaussian => (sub_out.deviance - fit.deviance) / disp.max(1e-15),
            Family::Binomial { .. } | Family::Poisson | Family::NegativeBinomial { .. } => {
                let ll = compute_log_likelihood(&LlInputs {
                    family: &config.family,
                    y_raw: y,
                    y_prop: &y_prop,
                    mu: &sub_out.mu,
                    prior_w: &prior_w,
                    eff_w: &eff_w,
                    phi: disp,
                    nb_alpha,
                })?;
                2.0 * (ll_hat - ll)
            }
            _ => (sub_out.deviance - fit.deviance) / disp.max(1e-15),
        };
        let mut full_b = Vec::with_capacity(p);
        let mut idx = 0;
        for c in 0..p {
            if c == col_j {
                full_b.push(val_j);
            } else {
                full_b.push(sub_out.beta[idx]);
                idx += 1;
            }
        }
        Ok((stat - crit, full_b))
    };

    let z_wald = norm_ppf(0.5 + 0.5 * level)?;
    let mut bounds = Vec::with_capacity(p);
    for j in 0..p {
        let b_hat = fit.beta[j];
        let se = fit.std_errors[j].max(1e-4);
        let step0 = z_wald * se;

        // Upper bound
        let mut hi = b_hat + step0;
        for _ in 0..25 {
            if let Ok((v, _)) = eval_prof(j, hi, &fit.beta) {
                if v > 0.0 {
                    break;
                }
            }
            hi += step0;
        }
        let upper = brent_root(
            |v| eval_prof(j, v, &fit.beta).map(|(r, _)| r),
            b_hat,
            hi,
            1e-10,
            80,
        )?;

        // Lower bound
        let mut lo = b_hat - step0;
        for _ in 0..25 {
            if let Ok((v, _)) = eval_prof(j, lo, &fit.beta) {
                if v > 0.0 {
                    break;
                }
            }
            lo -= step0;
        }
        let lower = brent_root(
            |v| eval_prof(j, v, &fit.beta).map(|(r, _)| r),
            lo,
            b_hat,
            1e-10,
            80,
        )?;

        bounds.push((lower, upper));
    }

    Ok(bounds)
}
