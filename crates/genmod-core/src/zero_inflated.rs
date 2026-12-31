//! Zero-Inflated Poisson (ZIP) and Zero-Inflated Negative Binomial (ZINB) GLMs.

use crate::error::{GenmodError, Result};
use crate::glm::{fit_glm, Family, GlmConfig, Link};
use crate::linalg::{dot, lu_inv, spd_solve_vec, Mat};
use crate::math::{bfgs_minimize, digamma, expit, ln_gamma, norm_cdf, norm_pdf, two_sided_norm_p};

/// Zero-inflation link function for structural zero probability `pi_i`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ZeroLink {
    /// Logit link `logit(pi) = Z * gamma`.
    Logit,
    /// Probit link `Phi^-1(pi) = Z * gamma`.
    Probit,
    /// Complementary log-log link `ln(-ln(1 - pi)) = Z * gamma`.
    CLogLog,
}

/// Zero-inflated count distribution family.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ZeroInflatedKind {
    /// Zero-Inflated Poisson (ZIP).
    Zip,
    /// Zero-Inflated Negative Binomial NB2 (ZINB).
    Zinb,
}

/// Configuration for [`fit_zero_inflated`].
#[derive(Debug, Clone)]
pub struct ZeroInflatedConfig {
    /// ZIP or ZINB.
    pub kind: ZeroInflatedKind,
    /// Link function for the zero-inflation submodel.
    pub zero_link: ZeroLink,
    /// Optional observation weights `w_i > 0`.
    pub weights: Option<Vec<f64>>,
    /// Optional offset for count linear predictor.
    pub count_offset: Option<Vec<f64>>,
    /// Optional offset for zero-inflation linear predictor.
    pub zero_offset: Option<Vec<f64>>,
    /// Convergence tolerance on gradient infinity norm.
    pub tol: f64,
    /// Maximum optimizer iterations.
    pub max_iter: usize,
}

impl Default for ZeroInflatedConfig {
    fn default() -> Self {
        Self {
            kind: ZeroInflatedKind::Zip,
            zero_link: ZeroLink::Logit,
            weights: None,
            count_offset: None,
            zero_offset: None,
            tol: 1e-10,
            max_iter: 400,
        }
    }
}

/// Fitted ZIP or ZINB model result.
#[derive(Debug, Clone)]
pub struct ZeroInflatedResult {
    /// Model kind (`Zip` or `Zinb`).
    pub kind: ZeroInflatedKind,
    /// Count-component coefficients `beta` (`log(mu) = X * beta + count_offset`).
    pub beta_count: Vec<f64>,
    /// Standard errors for `beta_count`.
    pub se_count: Vec<f64>,
    /// Zero-inflation coefficients `gamma` (`g_z(pi) = Z * gamma + zero_offset`).
    pub gamma_zero: Vec<f64>,
    /// Standard errors for `gamma_zero`.
    pub se_zero: Vec<f64>,
    /// `ln(alpha)` parameter for ZINB (`None` for ZIP), where `Var_NB = mu + alpha * mu^2`.
    pub log_alpha: Option<f64>,
    /// Standard error of `log_alpha` for ZINB.
    pub se_log_alpha: Option<f64>,
    /// Estimated NB2 overdispersion `alpha = exp(log_alpha)` for ZINB.
    pub alpha: Option<f64>,
    /// Full joint covariance matrix over `[beta_count, gamma_zero (, log_alpha)]`.
    pub cov_joint: Mat,
    /// Fitted count means `mu_i` (conditional on at-risk state).
    pub mu_count: Vec<f64>,
    /// Fitted structural zero probabilities `pi_i`.
    pub pi_zero: Vec<f64>,
    /// Overall marginal fitted expectations `(1 - pi_i) * mu_i`.
    pub fitted_mean: Vec<f64>,
    /// Log-likelihood at MLE.
    pub log_likelihood: f64,
    /// AIC (`-2 * ll + 2 * k`).
    pub aic: f64,
    /// BIC (`-2 * ll + k * ln(n)`).
    pub bic: f64,
    /// Vuong closeness test z-statistic vs non-zero-inflated baseline (Poisson or NB2).
    /// Positive values favor the zero-inflated model.
    pub vuong_z: f64,
    /// Two-sided p-value for the Vuong test.
    pub vuong_p: f64,
    /// Number of observations.
    pub n_obs: usize,
    /// Optimizer iterations.
    pub iterations: usize,
    /// Whether convergence criterion was met.
    pub converged: bool,
}

#[inline]
fn zero_eval(link: ZeroLink, eta_z: f64) -> (f64, f64) {
    match link {
        ZeroLink::Logit => {
            let e = eta_z.clamp(-30.0, 30.0);
            let pi = expit(e).clamp(1e-15, 1.0 - 1e-15);
            (pi, (pi * (1.0 - pi)).max(1e-15))
        }
        ZeroLink::Probit => {
            let e = eta_z.clamp(-8.0, 8.0);
            let pi = norm_cdf(e).clamp(1e-15, 1.0 - 1e-15);
            (pi, norm_pdf(e).max(1e-15))
        }
        ZeroLink::CLogLog => {
            let e = eta_z.clamp(-30.0, 3.5);
            let ex = e.exp();
            let pi = (1.0 - (-ex).exp()).clamp(1e-15, 1.0 - 1e-15);
            (pi, ((1.0 - pi) * ex).max(1e-15))
        }
    }
}

fn to_glm_link(link: ZeroLink) -> Link {
    match link {
        ZeroLink::Logit => Link::Logit,
        ZeroLink::Probit => Link::Probit,
        ZeroLink::CLogLog => Link::CLogLog,
    }
}

struct ZiEvalData<'a> {
    x: &'a Mat,
    z: &'a Mat,
    y: &'a [f64],
    w: &'a [f64],
    off_c: &'a [f64],
    off_z: &'a [f64],
    kind: ZeroInflatedKind,
    zero_link: ZeroLink,
}

fn eval_zi_nll_and_grad(data: &ZiEvalData<'_>, params: &[f64]) -> Result<(f64, Vec<f64>)> {
    let n = data.x.rows;
    let pc = data.x.cols;
    let pz = data.z.cols;
    let beta = &params[0..pc];
    let gamma = &params[pc..pc + pz];
    let (alpha, theta) = match data.kind {
        ZeroInflatedKind::Zip => (0.0, 0.0),
        ZeroInflatedKind::Zinb => {
            let la = params[pc + pz].clamp(-18.0, 12.0);
            let a = la.exp();
            (a, 1.0 / a)
        }
    };

    let mut ll = 0.0;
    let mut grad_beta = vec![0.0; pc];
    let mut grad_gamma = vec![0.0; pz];
    let mut grad_la = 0.0;

    for i in 0..n {
        let wi = data.w[i];
        let yi = data.y[i];
        let eta_c = (dot(data.x.row(i), beta) + data.off_c[i]).clamp(-25.0, 25.0);
        let mu = eta_c.exp();
        let eta_z = dot(data.z.row(i), gamma) + data.off_z[i];
        let (pi, dpi_detaz) = zero_eval(data.zero_link, eta_z);
        let one_minus_pi = (1.0 - pi).max(1e-15);

        match data.kind {
            ZeroInflatedKind::Zip => {
                if yi == 0.0 {
                    let f0 = (-mu).exp();
                    let p0 = (pi + one_minus_pi * f0).max(1e-300);
                    ll += wi * p0.ln();

                    let d_log_dpi = (1.0 - f0) / p0;
                    let d_log_detac = -one_minus_pi * mu * f0 / p0;

                    let x_row = data.x.row(i);
                    let z_row = data.z.row(i);
                    let gz = wi * d_log_dpi * dpi_detaz;
                    let gc = wi * d_log_detac;
                    for j in 0..pc {
                        grad_beta[j] += gc * x_row[j];
                    }
                    for j in 0..pz {
                        grad_gamma[j] += gz * z_row[j];
                    }
                } else {
                    let log_pois = yi * eta_c - mu - ln_gamma(yi + 1.0);
                    ll += wi * (one_minus_pi.ln() + log_pois);

                    let d_log_dpi = -1.0 / one_minus_pi;
                    let d_log_detac = yi - mu;
                    let x_row = data.x.row(i);
                    let z_row = data.z.row(i);
                    let gz = wi * d_log_dpi * dpi_detaz;
                    let gc = wi * d_log_detac;
                    for j in 0..pc {
                        grad_beta[j] += gc * x_row[j];
                    }
                    for j in 0..pz {
                        grad_gamma[j] += gz * z_row[j];
                    }
                }
            }
            ZeroInflatedKind::Zinb => {
                let th_mu = theta + mu;
                let log_q0 = theta * (theta.ln() - th_mu.ln());
                let q0 = log_q0.exp();
                if yi == 0.0 {
                    let p0 = (pi + one_minus_pi * q0).max(1e-300);
                    ll += wi * p0.ln();

                    let d_log_dpi = (1.0 - q0) / p0;
                    let dq0_detac = -q0 * theta * mu / th_mu;
                    let d_log_detac = one_minus_pi * dq0_detac / p0;
                    // d(log_q0)/d(theta) = ln(theta) - ln(theta+mu) + 1 - theta/(theta+mu)
                    // d(theta)/d(log_alpha) = -theta
                    let dlogq0_dtheta = theta.ln() - th_mu.ln() + mu / th_mu;
                    let dq0_dla = -theta * q0 * dlogq0_dtheta;
                    let d_log_dla = one_minus_pi * dq0_dla / p0;

                    let x_row = data.x.row(i);
                    let z_row = data.z.row(i);
                    let gz = wi * d_log_dpi * dpi_detaz;
                    let gc = wi * d_log_detac;
                    for j in 0..pc {
                        grad_beta[j] += gc * x_row[j];
                    }
                    for j in 0..pz {
                        grad_gamma[j] += gz * z_row[j];
                    }
                    grad_la += wi * d_log_dla;
                } else {
                    let log_nb = ln_gamma(yi + theta) - ln_gamma(theta) - ln_gamma(yi + 1.0)
                        + theta * theta.ln()
                        + yi * mu.ln()
                        - (yi + theta) * th_mu.ln();
                    ll += wi * (one_minus_pi.ln() + log_nb);

                    let d_log_dpi = -1.0 / one_minus_pi;
                    let d_log_detac = yi - (yi + theta) * mu / th_mu;
                    let d_lognb_dtheta = digamma(yi + theta) - digamma(theta) + theta.ln() + 1.0
                        - th_mu.ln()
                        - (yi + theta) / th_mu;
                    let d_log_dla = -theta * d_lognb_dtheta;

                    let x_row = data.x.row(i);
                    let z_row = data.z.row(i);
                    let gz = wi * d_log_dpi * dpi_detaz;
                    let gc = wi * d_log_detac;
                    for j in 0..pc {
                        grad_beta[j] += gc * x_row[j];
                    }
                    for j in 0..pz {
                        grad_gamma[j] += gz * z_row[j];
                    }
                    grad_la += wi * d_log_dla;
                }
                let _ = alpha;
            }
        }
    }

    if !ll.is_finite() {
        return Err(GenmodError::NumericalFailure(
            "non-finite log-likelihood in zero-inflated model".to_string(),
        ));
    }

    let mut neg_grad = Vec::with_capacity(params.len());
    for g in grad_beta {
        neg_grad.push(-g);
    }
    for g in grad_gamma {
        neg_grad.push(-g);
    }
    if matches!(data.kind, ZeroInflatedKind::Zinb) {
        neg_grad.push(-grad_la);
    }
    Ok((-ll, neg_grad))
}

/// Computes exact observed Hessian of the negative log-likelihood via central differences of analytical gradient,
/// then performs damped Newton polish and returns inverse Hessian.
fn polish_and_hessian(
    data: &ZiEvalData<'_>,
    params: &mut Vec<f64>,
    tol: f64,
) -> Result<(f64, Mat, bool)> {
    let k = params.len();
    let compute_hess = |p_cur: &[f64]| -> Result<Mat> {
        let mut h = Mat::zeros(k, k);
        for j in 0..k {
            let eps = 1e-6 * p_cur[j].abs().max(1.0);
            let mut p_plus = p_cur.to_vec();
            let mut p_minus = p_cur.to_vec();
            p_plus[j] += eps;
            p_minus[j] -= eps;
            let (_, gp) = eval_zi_nll_and_grad(data, &p_plus)?;
            let (_, gm) = eval_zi_nll_and_grad(data, &p_minus)?;
            for i in 0..k {
                h.set(i, j, (gp[i] - gm[i]) / (2.0 * eps));
            }
        }
        // Symmetrize
        for i in 0..k {
            for j in (i + 1)..k {
                let avg = 0.5 * (h.get(i, j) + h.get(j, i));
                h.set(i, j, avg);
                h.set(j, i, avg);
            }
        }
        Ok(h)
    };

    let mut converged = false;
    let mut f_cur = eval_zi_nll_and_grad(data, params)?.0;

    for _ in 0..25 {
        let (fv, g) = eval_zi_nll_and_grad(data, params)?;
        f_cur = fv;
        let g_inf = g.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        if g_inf <= tol {
            converged = true;
            break;
        }
        let h = compute_hess(params)?;
        let neg_g: Vec<f64> = g.iter().map(|v| -v).collect();
        let step = match spd_solve_vec(&h, &neg_g) {
            Ok(s) => s,
            Err(_) => break,
        };
        let slope = dot(&g, &step);
        if slope >= 0.0 {
            break;
        }
        let mut alpha = 1.0;
        let mut accepted = false;
        for _ in 0..30 {
            let cand: Vec<f64> = params
                .iter()
                .zip(step.iter())
                .map(|(a, b)| a + alpha * b)
                .collect();
            if let Ok((fc, _)) = eval_zi_nll_and_grad(data, &cand) {
                if fc.is_finite() && fc <= f_cur + 1e-4 * alpha * slope {
                    *params = cand;
                    f_cur = fc;
                    accepted = true;
                    break;
                }
            }
            alpha *= 0.5;
        }
        if !accepted {
            break;
        }
    }

    let (_, g_final) = eval_zi_nll_and_grad(data, params)?;
    if g_final.iter().map(|v| v.abs()).fold(0.0_f64, f64::max) <= tol * 10.0 {
        converged = true;
    }
    let hess = compute_hess(params)?;
    let cov = lu_inv(&hess)?;
    Ok((f_cur, cov, converged))
}

/// Fits a Zero-Inflated Poisson (ZIP) or Zero-Inflated Negative Binomial (ZINB) GLM.
pub fn fit_zero_inflated(
    x_count: &Mat,
    z_zero: &Mat,
    y: &[f64],
    config: &ZeroInflatedConfig,
) -> Result<ZeroInflatedResult> {
    let n = x_count.rows;
    let pc = x_count.cols;
    let pz = z_zero.cols;
    if n == 0 || pc == 0 || pz == 0 {
        return Err(GenmodError::InvalidInput(
            "empty design matrix in zero-inflated model".to_string(),
        ));
    }
    if z_zero.rows != n {
        return Err(GenmodError::DimensionMismatch(format!(
            "z_zero rows {} != x_count rows {n}",
            z_zero.rows
        )));
    }
    if y.len() != n {
        return Err(GenmodError::DimensionMismatch(
            "y length mismatch".to_string(),
        ));
    }
    for (i, &yi) in y.iter().enumerate() {
        if !yi.is_finite() || yi < 0.0 {
            return Err(GenmodError::InvalidInput(format!(
                "zero-inflated count y[{i}] must be >= 0, got {yi}"
            )));
        }
    }
    let w = match &config.weights {
        Some(ws) => {
            if ws.len() != n {
                return Err(GenmodError::DimensionMismatch("weights len".to_string()));
            }
            for (i, &wi) in ws.iter().enumerate() {
                if !wi.is_finite() || wi <= 0.0 {
                    return Err(GenmodError::InvalidInput(format!(
                        "weight[{i}] must be > 0"
                    )));
                }
            }
            ws.clone()
        }
        None => vec![1.0; n],
    };
    let off_c = match &config.count_offset {
        Some(o) => {
            if o.len() != n {
                return Err(GenmodError::DimensionMismatch(
                    "count_offset len".to_string(),
                ));
            }
            o.clone()
        }
        None => vec![0.0; n],
    };
    let off_z = match &config.zero_offset {
        Some(o) => {
            if o.len() != n {
                return Err(GenmodError::DimensionMismatch(
                    "zero_offset len".to_string(),
                ));
            }
            o.clone()
        }
        None => vec![0.0; n],
    };

    // Fit non-zero-inflated baseline for initialization & Vuong test
    let base_fam = match config.kind {
        ZeroInflatedKind::Zip => Family::Poisson,
        ZeroInflatedKind::Zinb => Family::NegativeBinomial { alpha: None },
    };
    let base_glm = fit_glm(
        x_count,
        y,
        &GlmConfig {
            family: base_fam,
            link: Link::Log,
            weights: Some(w.clone()),
            offset: Some(off_c.clone()),
            ..Default::default()
        },
    )?;

    // Initialize zero-inflation model from y == 0 indicator
    let y_is_zero: Vec<f64> = y
        .iter()
        .map(|&v| if v == 0.0 { 1.0 } else { 0.0 })
        .collect();
    let zero_init_glm = fit_glm(
        z_zero,
        &y_is_zero,
        &GlmConfig {
            family: Family::Binomial { trials: None },
            link: to_glm_link(config.zero_link),
            weights: Some(w.clone()),
            offset: Some(off_z.clone()),
            ..Default::default()
        },
    );
    let mut beta_cur = base_glm.beta.clone();
    let mut gamma_cur = match zero_init_glm {
        Ok(g) => g.beta,
        Err(_) => vec![0.0; pz],
    };
    let mut log_alpha_cur = base_glm.nb_alpha.map(|a| a.max(1e-4).ln()).unwrap_or(-1.0);

    // 15 warm-start EM iterations for clean global basin alignment
    let mut tau = vec![0.0; n];
    for _em in 0..15 {
        let theta_em = (-log_alpha_cur.clamp(-12.0, 10.0)).exp();
        for i in 0..n {
            let mu = (dot(x_count.row(i), &beta_cur) + off_c[i])
                .clamp(-25.0, 25.0)
                .exp();
            let (pi, _) = zero_eval(config.zero_link, dot(z_zero.row(i), &gamma_cur) + off_z[i]);
            if y[i] == 0.0 {
                let f0 = match config.kind {
                    ZeroInflatedKind::Zip => (-mu).exp(),
                    ZeroInflatedKind::Zinb => {
                        (theta_em * (theta_em.ln() - (theta_em + mu).ln())).exp()
                    }
                };
                tau[i] = pi / (pi + (1.0 - pi) * f0).max(1e-300);
            } else {
                tau[i] = 0.0;
            }
        }
        let w_count: Vec<f64> = (0..n).map(|i| (w[i] * (1.0 - tau[i])).max(1e-8)).collect();
        if let Ok(c_fit) = fit_glm(
            x_count,
            y,
            &GlmConfig {
                family: match config.kind {
                    ZeroInflatedKind::Zip => Family::Poisson,
                    ZeroInflatedKind::Zinb => Family::NegativeBinomial { alpha: None },
                },
                link: Link::Log,
                weights: Some(w_count),
                offset: Some(off_c.clone()),
                max_iter: 30,
                ..Default::default()
            },
        ) {
            beta_cur = c_fit.beta;
            if let Some(a) = c_fit.nb_alpha {
                log_alpha_cur = a.max(1e-6).ln();
            }
        }
        if let Ok(z_fit) = fit_glm(
            z_zero,
            &tau,
            &GlmConfig {
                family: Family::Binomial { trials: None },
                link: to_glm_link(config.zero_link),
                weights: Some(w.clone()),
                offset: Some(off_z.clone()),
                max_iter: 30,
                ..Default::default()
            },
        ) {
            gamma_cur = z_fit.beta;
        }
    }

    let mut params = Vec::with_capacity(pc + pz + 1);
    params.extend_from_slice(&beta_cur);
    params.extend_from_slice(&gamma_cur);
    if matches!(config.kind, ZeroInflatedKind::Zinb) {
        params.push(log_alpha_cur);
    }

    let eval_data = ZiEvalData {
        x: x_count,
        z: z_zero,
        y,
        w: &w,
        off_c: &off_c,
        off_z: &off_z,
        kind: config.kind,
        zero_link: config.zero_link,
    };

    let bfgs = bfgs_minimize(
        &params,
        |p| eval_zi_nll_and_grad(&eval_data, p),
        config.tol,
        config.max_iter,
    )?;
    params = bfgs.x;

    let (nll_final, cov_joint, newton_conv) =
        polish_and_hessian(&eval_data, &mut params, config.tol)?;
    let log_likelihood = -nll_final;
    let converged = bfgs.converged || newton_conv;

    let beta_count = params[0..pc].to_vec();
    let gamma_zero = params[pc..pc + pz].to_vec();
    let (log_alpha, alpha, se_log_alpha) = match config.kind {
        ZeroInflatedKind::Zip => (None, None, None),
        ZeroInflatedKind::Zinb => {
            let la = params[pc + pz];
            let se_la = cov_joint.get(pc + pz, pc + pz).max(0.0).sqrt();
            (Some(la), Some(la.exp()), Some(se_la))
        }
    };

    let se_count: Vec<f64> = (0..pc)
        .map(|j| cov_joint.get(j, j).max(0.0).sqrt())
        .collect();
    let se_zero: Vec<f64> = (0..pz)
        .map(|j| cov_joint.get(pc + j, pc + j).max(0.0).sqrt())
        .collect();

    let mut mu_count = Vec::with_capacity(n);
    let mut pi_zero = Vec::with_capacity(n);
    let mut fitted_mean = Vec::with_capacity(n);
    let theta_fin = alpha.map(|a| 1.0 / a).unwrap_or(0.0);

    // Observation-level log-likelihood differences for Vuong test
    let mut m_diff = Vec::with_capacity(n);
    let base_theta = base_glm.nb_alpha.map(|a| 1.0 / a).unwrap_or(0.0);

    for i in 0..n {
        let eta_c = (dot(x_count.row(i), &beta_count) + off_c[i]).clamp(-25.0, 25.0);
        let mu = eta_c.exp();
        let (pi, _) = zero_eval(config.zero_link, dot(z_zero.row(i), &gamma_zero) + off_z[i]);
        mu_count.push(mu);
        pi_zero.push(pi);
        fitted_mean.push((1.0 - pi) * mu);

        let ll_zi_i = match config.kind {
            ZeroInflatedKind::Zip => {
                if y[i] == 0.0 {
                    (pi + (1.0 - pi) * (-mu).exp()).max(1e-300).ln()
                } else {
                    (1.0 - pi).max(1e-15).ln() + y[i] * eta_c - mu - ln_gamma(y[i] + 1.0)
                }
            }
            ZeroInflatedKind::Zinb => {
                let th_mu = theta_fin + mu;
                if y[i] == 0.0 {
                    let q0 = (theta_fin * (theta_fin.ln() - th_mu.ln())).exp();
                    (pi + (1.0 - pi) * q0).max(1e-300).ln()
                } else {
                    (1.0 - pi).max(1e-15).ln() + ln_gamma(y[i] + theta_fin)
                        - ln_gamma(theta_fin)
                        - ln_gamma(y[i] + 1.0)
                        + theta_fin * theta_fin.ln()
                        + y[i] * mu.ln()
                        - (y[i] + theta_fin) * th_mu.ln()
                }
            }
        };

        let mu_b = base_glm.mu[i].max(1e-15);
        let ll_base_i = match config.kind {
            ZeroInflatedKind::Zip => y[i] * mu_b.ln() - mu_b - ln_gamma(y[i] + 1.0),
            ZeroInflatedKind::Zinb => {
                if base_theta <= 0.0 {
                    y[i] * mu_b.ln() - mu_b - ln_gamma(y[i] + 1.0)
                } else {
                    ln_gamma(y[i] + base_theta) - ln_gamma(base_theta) - ln_gamma(y[i] + 1.0)
                        + base_theta * base_theta.ln()
                        + y[i] * mu_b.ln()
                        - (y[i] + base_theta) * (mu_b + base_theta).ln()
                }
            }
        };
        m_diff.push(ll_zi_i - ll_base_i);
    }

    let k_total = params.len() as f64;
    let aic = -2.0 * log_likelihood + 2.0 * k_total;
    let bic = -2.0 * log_likelihood + k_total * (n as f64).ln();

    let mean_m = m_diff.iter().sum::<f64>() / n as f64;
    let var_m = m_diff
        .iter()
        .map(|d| (d - mean_m) * (d - mean_m))
        .sum::<f64>()
        / (n.saturating_sub(1).max(1) as f64);
    let vuong_z = if var_m > 1e-18 {
        (n as f64).sqrt() * mean_m / var_m.sqrt()
    } else {
        0.0
    };
    let vuong_p = two_sided_norm_p(vuong_z);

    Ok(ZeroInflatedResult {
        kind: config.kind,
        beta_count,
        se_count,
        gamma_zero,
        se_zero,
        log_alpha,
        se_log_alpha,
        alpha,
        cov_joint,
        mu_count,
        pi_zero,
        fitted_mean,
        log_likelihood,
        aic,
        bic,
        vuong_z,
        vuong_p,
        n_obs: n,
        iterations: bfgs.iterations,
        converged,
    })
}
