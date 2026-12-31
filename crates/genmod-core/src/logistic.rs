//! Enterprise `PROC LOGISTIC` suite:
//! - Firth (1993) Jeffreys-prior penalized logistic regression + profile-likelihood CIs
//! - Hirji-Mehta-Patel (1987) exact conditional logistic regression (multivariate DP shift algorithm)
//! - Cumulative & Partial Proportional Odds ordinal logistic regression + Score PO test
//! - Baseline-category Multinomial logistic regression (`LINK=GLOGIT`)

use crate::error::{GenmodError, Result};
use crate::linalg::{dot, lu_inv, spd_inv_and_logdet, spd_solve_vec, Mat};
use crate::math::{
    bfgs_minimize, brent_root, chi2_ppf, chi2_sf, expit, ln_binom, log1p_exp, log_sum_exp,
    norm_ppf, two_sided_norm_p,
};
use std::collections::BTreeMap;

// ---------------------------------------------------------------------------
// 1. Firth (1993) Penalized Logistic Regression & Profile-Likelihood CIs
// ---------------------------------------------------------------------------

/// Configuration for [`fit_firth_logistic`].
#[derive(Debug, Clone)]
pub struct FirthConfig {
    /// Optional prior weights `w_i > 0`.
    pub weights: Option<Vec<f64>>,
    /// Optional trial counts `n_i > 0` (when `y[i]` is success count in `[0, n_i]`).
    pub trials: Option<Vec<f64>>,
    /// Optional linear predictor offset.
    pub offset: Option<Vec<f64>>,
    /// Maximum step size per coordinate in modified Newton-Raphson (`logistf` safeguard).
    pub max_step: f64,
    /// Convergence tolerance on penalized score infinity norm and parameter delta.
    pub tol: f64,
    /// Maximum Newton-Raphson iterations.
    pub max_iter: usize,
}

impl Default for FirthConfig {
    fn default() -> Self {
        Self {
            weights: None,
            trials: None,
            offset: None,
            max_step: 5.0,
            tol: 1e-10,
            max_iter: 200,
        }
    }
}

/// Fitted Firth (1993) penalized logistic regression result.
#[derive(Debug, Clone)]
pub struct FirthResult {
    /// Penalized MLE coefficients `beta`.
    pub beta: Vec<f64>,
    /// Fisher-information standard errors `sqrt(diag((X^T W X)^-1))`.
    pub std_errors: Vec<f64>,
    /// Covariance matrix `(X^T W X)^-1`.
    pub cov: Mat,
    /// Wald z-statistics.
    pub z_stats: Vec<f64>,
    /// Two-sided Wald p-values.
    pub p_values: Vec<f64>,
    /// Penalized likelihood-ratio chi-square statistics (`2 * (ell*_full - ell*_reduced_j)`).
    pub lr_chi2: Vec<f64>,
    /// Penalized likelihood-ratio p-values for each covariate.
    pub lr_p_values: Vec<f64>,
    /// Fitted probabilities `pi_i`.
    pub mu: Vec<f64>,
    /// Hat matrix diagonals `h_i`.
    pub hat_diag: Vec<f64>,
    /// Unpenalized log-likelihood at `beta`.
    pub log_likelihood: f64,
    /// Jeffreys-penalized log-likelihood `ell(beta) + 0.5 * ln |I(beta)|`.
    pub penalized_log_likelihood: f64,
    /// Number of observations.
    pub n_obs: usize,
    /// Number of iterations.
    pub iterations: usize,
    /// Whether convergence criterion was satisfied.
    pub converged: bool,
}

fn validate_binary_inputs(
    x: &Mat,
    y: &[f64],
    weights: &Option<Vec<f64>>,
    trials: &Option<Vec<f64>>,
    offset: &Option<Vec<f64>>,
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
        return Err(GenmodError::DimensionMismatch(
            "y length mismatch".to_string(),
        ));
    }
    let prior_w = match weights {
        Some(w) => {
            if w.len() != n {
                return Err(GenmodError::DimensionMismatch("weights len".to_string()));
            }
            for (i, &wi) in w.iter().enumerate() {
                if !wi.is_finite() || wi <= 0.0 {
                    return Err(GenmodError::InvalidInput(format!(
                        "weight[{i}] must be > 0"
                    )));
                }
            }
            w.clone()
        }
        None => vec![1.0; n],
    };
    let off = match offset {
        Some(o) => {
            if o.len() != n {
                return Err(GenmodError::DimensionMismatch("offset len".to_string()));
            }
            o.clone()
        }
        None => vec![0.0; n],
    };
    let mut y_prop = Vec::with_capacity(n);
    let mut eff_n = Vec::with_capacity(n);
    if let Some(tr) = trials {
        if tr.len() != n {
            return Err(GenmodError::DimensionMismatch("trials len".to_string()));
        }
        for i in 0..n {
            if !tr[i].is_finite() || tr[i] <= 0.0 || !y[i].is_finite() || y[i] < 0.0 || y[i] > tr[i]
            {
                return Err(GenmodError::InvalidInput(format!(
                    "invalid binomial count y[{i}]={} / trials={}",
                    y[i], tr[i]
                )));
            }
            y_prop.push(y[i] / tr[i]);
            eff_n.push(prior_w[i] * tr[i]);
        }
    } else {
        for i in 0..n {
            if !y[i].is_finite() || y[i] < 0.0 || y[i] > 1.0 {
                return Err(GenmodError::InvalidInput(format!(
                    "binary/proportion response y[{i}]={} out of [0, 1]",
                    y[i]
                )));
            }
            y_prop.push(y[i]);
            eff_n.push(prior_w[i]);
        }
    }
    Ok((y_prop, eff_n, off))
}

struct FirthState {
    ll: f64,
    pen_ll: f64,
    score: Vec<f64>,
    info: Mat,
    info_inv: Mat,
    mu: Vec<f64>,
    hat: Vec<f64>,
}

struct FirthOutput {
    beta: Vec<f64>,
    ll: f64,
    pen_ll: f64,
    cov: Mat,
    mu: Vec<f64>,
    hat: Vec<f64>,
    iterations: usize,
    converged: bool,
}

fn eval_firth_state(
    x: &Mat,
    y_prop: &[f64],
    eff_n: &[f64],
    offset: &[f64],
    beta: &[f64],
) -> Result<FirthState> {
    let n = x.rows;
    let p = x.cols;
    let mut pi = Vec::with_capacity(n);
    let mut w_diag = Vec::with_capacity(n);
    let mut ll = 0.0;

    for i in 0..n {
        let eta = (dot(x.row(i), beta) + offset[i]).clamp(-35.0, 35.0);
        let p_i = expit(eta).clamp(1e-15, 1.0 - 1e-15);
        pi.push(p_i);
        w_diag.push((eff_n[i] * p_i * (1.0 - p_i)).max(1e-16));
        ll += eff_n[i] * (y_prop[i] * p_i.ln() + (1.0 - y_prop[i]) * (1.0 - p_i).ln());
    }

    let info = x.xtwx(&w_diag)?;
    let (info_inv, logdet) = spd_inv_and_logdet(&info)?;
    let pen_ll = ll + 0.5 * logdet;

    let mut hat = Vec::with_capacity(n);
    let mut score = vec![0.0; p];
    for i in 0..n {
        let row = x.row(i);
        let inv_row = info_inv.mul_vec(row)?;
        let h_i = w_diag[i] * dot(row, &inv_row);
        hat.push(h_i);
        let adj = eff_n[i] * (y_prop[i] - pi[i]) + h_i * (0.5 - pi[i]);
        for j in 0..p {
            score[j] += adj * row[j];
        }
    }

    Ok(FirthState {
        ll,
        pen_ll,
        score,
        info,
        info_inv,
        mu: pi,
        hat,
    })
}

fn run_firth_newton(
    x: &Mat,
    y_prop: &[f64],
    eff_n: &[f64],
    offset: &[f64],
    beta_init: Option<&[f64]>,
    cfg: &FirthConfig,
) -> Result<FirthOutput> {
    let p = x.cols;
    let mut beta = match beta_init {
        Some(b) => b.to_vec(),
        None => vec![0.0; p],
    };

    let mut iters = 0;
    let mut converged = false;

    for iter in 0..cfg.max_iter {
        iters = iter + 1;
        let st = eval_firth_state(x, y_prop, eff_n, offset, &beta)?;
        let score_inf = st.score.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        if score_inf <= cfg.tol {
            converged = true;
            break;
        }
        let mut delta = spd_solve_vec(&st.info, &st.score)?;
        let max_d = delta.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        if max_d > cfg.max_step {
            let scale = cfg.max_step / max_d;
            for d in &mut delta {
                *d *= scale;
            }
        }

        let mut step = 1.0;
        let mut accepted = false;
        let mut cand = vec![0.0; p];
        for _ in 0..35 {
            for j in 0..p {
                cand[j] = beta[j] + step * delta[j];
            }
            if let Ok(st_cand) = eval_firth_state(x, y_prop, eff_n, offset, &cand) {
                if st_cand.pen_ll.is_finite() && st_cand.pen_ll >= st.pen_ll - 1e-12 {
                    beta = cand.clone();
                    accepted = true;
                    break;
                }
            }
            step *= 0.5;
        }
        if !accepted {
            break;
        }
        let step_inf = step * delta.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        if step_inf <= cfg.tol && score_inf <= cfg.tol * 100.0 {
            converged = true;
            break;
        }
    }

    let st_fin = eval_firth_state(x, y_prop, eff_n, offset, &beta)?;
    if st_fin.score.iter().map(|v| v.abs()).fold(0.0_f64, f64::max) <= cfg.tol * 10.0 {
        converged = true;
    }
    Ok(FirthOutput {
        beta,
        ll: st_fin.ll,
        pen_ll: st_fin.pen_ll,
        cov: st_fin.info_inv,
        mu: st_fin.mu,
        hat: st_fin.hat,
        iterations: iters,
        converged,
    })
}

/// Fits Firth (1993) Jeffreys-prior penalized logistic regression (handles separation).
pub fn fit_firth_logistic(x: &Mat, y: &[f64], config: &FirthConfig) -> Result<FirthResult> {
    let (y_prop, eff_n, offset) =
        validate_binary_inputs(x, y, &config.weights, &config.trials, &config.offset)?;
    let n = x.rows;
    let p = x.cols;

    let out = run_firth_newton(x, &y_prop, &eff_n, &offset, None, config)?;
    let beta = out.beta;
    let ll = out.ll;
    let pen_ll = out.pen_ll;
    let cov = out.cov;
    let mu = out.mu;
    let hat_diag = out.hat;
    let iterations = out.iterations;
    let converged = out.converged;

    let std_errors: Vec<f64> = (0..p).map(|j| cov.get(j, j).max(0.0).sqrt()).collect();
    let z_stats: Vec<f64> = beta
        .iter()
        .zip(std_errors.iter())
        .map(|(b, se)| if *se > 0.0 { b / se } else { 0.0 })
        .collect();
    let p_values: Vec<f64> = z_stats.iter().map(|&z| two_sided_norm_p(z)).collect();

    // Penalized likelihood-ratio tests dropping each column j (when p > 1)
    let mut lr_chi2 = Vec::with_capacity(p);
    let mut lr_p_values = Vec::with_capacity(p);
    if p > 1 {
        for j in 0..p {
            let mut x_red = Mat::zeros(n, p - 1);
            let mut b_init = Vec::with_capacity(p - 1);
            for i in 0..n {
                let mut c_out = 0;
                for c in 0..p {
                    if c != j {
                        x_red.set(i, c_out, x.get(i, c));
                        c_out += 1;
                    }
                }
            }
            for (c, &bc) in beta.iter().enumerate() {
                if c != j {
                    b_init.push(bc);
                }
            }
            if let Ok(red_out) =
                run_firth_newton(&x_red, &y_prop, &eff_n, &offset, Some(&b_init), config)
            {
                let stat = (2.0 * (pen_ll - red_out.pen_ll)).max(0.0);
                lr_chi2.push(stat);
                lr_p_values.push(chi2_sf(stat, 1.0));
            } else {
                lr_chi2.push(f64::NAN);
                lr_p_values.push(f64::NAN);
            }
        }
    } else {
        // Compare against intercept-free null at beta=0
        let z_stat = z_stats[0];
        let stat = z_stat * z_stat;
        lr_chi2.push(stat);
        lr_p_values.push(chi2_sf(stat, 1.0));
    }

    Ok(FirthResult {
        beta,
        std_errors,
        cov,
        z_stats,
        p_values,
        lr_chi2,
        lr_p_values,
        mu,
        hat_diag,
        log_likelihood: ll,
        penalized_log_likelihood: pen_ll,
        n_obs: n,
        iterations,
        converged,
    })
}

/// Computes exact profile-penalized-likelihood confidence intervals for Firth logistic regression.
pub fn firth_profile_likelihood_cis(
    x: &Mat,
    y: &[f64],
    config: &FirthConfig,
    fit: &FirthResult,
    level: f64,
) -> Result<Vec<(f64, f64)>> {
    if level <= 0.0 || level >= 1.0 {
        return Err(GenmodError::InvalidInput(
            "confidence level must be in (0, 1)".to_string(),
        ));
    }
    let (y_prop, eff_n, offset) =
        validate_binary_inputs(x, y, &config.weights, &config.trials, &config.offset)?;
    let n = x.rows;
    let p = x.cols;
    let crit = chi2_ppf(level, 1.0)?;
    let z_wald = norm_ppf(0.5 + 0.5 * level)?;
    let pen_hat = fit.penalized_log_likelihood;

    let eval_prof = |col_j: usize, val_j: f64| -> Result<f64> {
        if p == 1 {
            let st = eval_firth_state(x, &y_prop, &eff_n, &offset, &[val_j])?;
            return Ok(2.0 * (pen_hat - st.pen_ll) - crit);
        }
        let mut x_sub = Mat::zeros(n, p - 1);
        let mut b_sub = Vec::with_capacity(p - 1);
        for i in 0..n {
            let mut c_out = 0;
            for c in 0..p {
                if c == col_j {
                    continue;
                }
                x_sub.set(i, c_out, x.get(i, c));
                c_out += 1;
            }
        }
        for (c, &bc) in fit.beta.iter().enumerate() {
            if c != col_j {
                b_sub.push(bc);
            }
        }
        for _ in 0..60 {
            let mut full_b = Vec::with_capacity(p);
            let mut idx = 0;
            for c in 0..p {
                if c == col_j {
                    full_b.push(val_j);
                } else {
                    full_b.push(b_sub[idx]);
                    idx += 1;
                }
            }
            let st = eval_firth_state(x, &y_prop, &eff_n, &offset, &full_b)?;
            let mut score_sub = Vec::with_capacity(p - 1);
            let mut info_sub = Mat::zeros(p - 1, p - 1);
            let mut r_out = 0;
            for (r, &sr) in st.score.iter().enumerate() {
                if r == col_j {
                    continue;
                }
                score_sub.push(sr);
                let mut c_out = 0;
                for c in 0..p {
                    if c != col_j {
                        info_sub.set(r_out, c_out, st.info.get(r, c));
                        c_out += 1;
                    }
                }
                r_out += 1;
            }
            let s_inf = score_sub.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
            if s_inf <= 1e-10 {
                return Ok(2.0 * (pen_hat - st.pen_ll) - crit);
            }
            let mut delta = spd_solve_vec(&info_sub, &score_sub)?;
            let md = delta.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
            if md > 3.0 {
                let sc = 3.0 / md;
                for d in &mut delta {
                    *d *= sc;
                }
            }
            let mut step = 1.0;
            let mut ok = false;
            for _ in 0..25 {
                let cand_sub: Vec<f64> = b_sub
                    .iter()
                    .zip(delta.iter())
                    .map(|(a, d)| a + step * d)
                    .collect();
                let mut full_c = Vec::with_capacity(p);
                let mut k = 0;
                for c in 0..p {
                    if c == col_j {
                        full_c.push(val_j);
                    } else {
                        full_c.push(cand_sub[k]);
                        k += 1;
                    }
                }
                if let Ok(st_c) = eval_firth_state(x, &y_prop, &eff_n, &offset, &full_c) {
                    if st_c.pen_ll.is_finite() && st_c.pen_ll >= st.pen_ll - 1e-12 {
                        b_sub = cand_sub;
                        ok = true;
                        break;
                    }
                }
                step *= 0.5;
            }
            if !ok {
                break;
            }
        }
        let mut full_b = Vec::with_capacity(p);
        let mut idx = 0;
        for c in 0..p {
            if c == col_j {
                full_b.push(val_j);
            } else {
                full_b.push(b_sub[idx]);
                idx += 1;
            }
        }
        let st_fin = eval_firth_state(x, &y_prop, &eff_n, &offset, &full_b)?;
        let _ = x_sub;
        Ok(2.0 * (pen_hat - st_fin.pen_ll) - crit)
    };

    let mut cis = Vec::with_capacity(p);
    for j in 0..p {
        let b_hat = fit.beta[j];
        let step0 = (z_wald * fit.std_errors[j]).max(0.1);
        let mut hi = b_hat + step0;
        for _ in 0..30 {
            if let Ok(v) = eval_prof(j, hi) {
                if v > 0.0 {
                    break;
                }
            }
            hi += step0;
        }
        let upper = brent_root(|v| eval_prof(j, v), b_hat, hi, 1e-9, 70)?;

        let mut lo = b_hat - step0;
        for _ in 0..30 {
            if let Ok(v) = eval_prof(j, lo) {
                if v > 0.0 {
                    break;
                }
            }
            lo -= step0;
        }
        let lower = brent_root(|v| eval_prof(j, v), lo, b_hat, 1e-9, 70)?;
        cis.push((lower, upper));
    }
    Ok(cis)
}

// ---------------------------------------------------------------------------
// 2. Hirji-Mehta-Patel (1987) Exact Conditional Logistic Regression
// ---------------------------------------------------------------------------

/// Configuration for [`fit_exact_logistic`].
#[derive(Debug, Clone)]
pub struct ExactLogisticConfig {
    /// Optional binomial trial counts `n_i` per row (when `y[i]` is success count in `0..=n_i`).
    pub trials: Option<Vec<usize>>,
    /// Column indices to test via exact conditional inference (empty = all columns).
    pub test_cols: Vec<usize>,
    /// Confidence level (default `0.95`).
    pub level: f64,
    /// Optional fixed integer multiplier for non-integer covariates (default auto-detected up to `1000`).
    pub scale: Option<f64>,
}

impl Default for ExactLogisticConfig {
    fn default() -> Self {
        Self {
            trials: None,
            test_cols: Vec::new(),
            level: 0.95,
            scale: None,
        }
    }
}

/// Exact conditional inference result for a single covariate column `col`.
#[derive(Debug, Clone)]
pub struct ExactLogisticTerm {
    /// Covariate column index.
    pub col: usize,
    /// Conditional MLE (or Median Unbiased Estimate when on boundary of conditional support).
    pub beta: f64,
    /// `true` if `beta` is a Median Unbiased Estimate (MUE) due to extreme sufficient statistic.
    pub is_mue: bool,
    /// Conditional MLE standard error (`None` when `is_mue` is true).
    pub std_error: Option<f64>,
    /// Exact conditional confidence interval (`None` bound indicates `-/+ infinity`).
    pub exact_ci: (Option<f64>, Option<f64>),
    /// Mid-p exact conditional confidence interval.
    pub mid_p_ci: (Option<f64>, Option<f64>),
    /// Exact two-sided p-value (`sum_{u: P(u|0) <= P(t_obs|0)} P(u|0)`).
    pub exact_p_value: f64,
    /// Exact two-sided mid-p value.
    pub mid_p_value: f64,
    /// Exact conditional probability test `P(T = t_obs | beta = 0)`.
    pub prob_test_p: f64,
    /// Exact conditional score test chi-square (`df = 1`).
    pub score_chi2: f64,
    /// Exact conditional score test p-value.
    pub score_p_value: f64,
    /// Observed sufficient statistic `t_obs = sum y_i * x_i`.
    pub t_obs: f64,
    /// Minimum and maximum achievable sufficient statistic in conditional support.
    pub support_range: (f64, f64),
    /// Number of distinct points in the exact conditional distribution.
    pub support_size: usize,
}

/// Output of [`fit_exact_logistic`].
#[derive(Debug, Clone)]
pub struct ExactLogisticResult {
    /// Exact conditional inference terms.
    pub terms: Vec<ExactLogisticTerm>,
    /// Number of collapsed covariate pattern groups processed in DP.
    pub n_groups: usize,
    /// Total number of trials / binary observations.
    pub n_trials: usize,
}

fn infer_col_scale(x: &Mat, col: usize, user_scale: Option<f64>) -> Result<f64> {
    if let Some(s) = user_scale {
        if !s.is_finite() || s <= 0.0 {
            return Err(GenmodError::InvalidInput(
                "exact logistic scale must be > 0".to_string(),
            ));
        }
        return Ok(s);
    }
    let scales = [1.0_f64, 10.0, 100.0, 1000.0, 10000.0];
    for &sc in &scales {
        let mut all_int = true;
        for i in 0..x.rows {
            let v = x.get(i, col) * sc;
            if (v - v.round()).abs() > 1e-6 {
                all_int = false;
                break;
            }
        }
        if all_int {
            return Ok(sc);
        }
    }
    Ok(1000.0)
}

fn eval_cond_dist_probs(dist: &[(i64, f64)], beta: f64) -> (Vec<f64>, f64, f64) {
    let mut log_w = Vec::with_capacity(dist.len());
    for &(u, lc) in dist {
        log_w.push(lc + beta * (u as f64));
    }
    let lse = log_sum_exp(&log_w);
    let probs: Vec<f64> = log_w.iter().map(|&lw| (lw - lse).exp()).collect();
    let mean: f64 = dist
        .iter()
        .zip(probs.iter())
        .map(|(&(u, _), &pr)| (u as f64) * pr)
        .sum();
    let var: f64 = dist
        .iter()
        .zip(probs.iter())
        .map(|(&(u, _), &pr)| {
            let d = (u as f64) - mean;
            d * d * pr
        })
        .sum();
    (probs, mean, var)
}

/// Fits exact conditional logistic regression via the Hirji-Mehta-Patel (1987)
/// multivariate dynamic-programming shift algorithm with backward reachability pruning.
pub fn fit_exact_logistic(
    x: &Mat,
    y: &[f64],
    config: &ExactLogisticConfig,
) -> Result<ExactLogisticResult> {
    let n = x.rows;
    let p = x.cols;
    if n == 0 || p == 0 {
        return Err(GenmodError::InvalidInput("empty design matrix".to_string()));
    }
    if y.len() != n {
        return Err(GenmodError::DimensionMismatch(
            "y length mismatch".to_string(),
        ));
    }
    if config.level <= 0.0 || config.level >= 1.0 {
        return Err(GenmodError::InvalidInput(
            "confidence level must be in (0, 1)".to_string(),
        ));
    }

    let mut trials_vec = Vec::with_capacity(n);
    let mut succ_vec = Vec::with_capacity(n);
    if let Some(tr) = &config.trials {
        if tr.len() != n {
            return Err(GenmodError::DimensionMismatch("trials len".to_string()));
        }
        for i in 0..n {
            let yi = y[i].round();
            if !y[i].is_finite() || (y[i] - yi).abs() > 1e-6 || yi < 0.0 || (yi as usize) > tr[i] {
                return Err(GenmodError::InvalidInput(format!(
                    "exact logistic count y[{i}]={} invalid for trials={}",
                    y[i], tr[i]
                )));
            }
            trials_vec.push(tr[i]);
            succ_vec.push(yi as usize);
        }
    } else {
        for (i, &yi_val) in y.iter().enumerate() {
            if !yi_val.is_finite() || (yi_val.abs() > 1e-9 && (yi_val - 1.0).abs() > 1e-9) {
                return Err(GenmodError::InvalidInput(format!(
                    "exact logistic binary y[{i}]={yi_val} must be 0 or 1"
                )));
            }
            trials_vec.push(1);
            succ_vec.push(if yi_val > 0.5 { 1 } else { 0 });
        }
    }

    let mut col_scales = Vec::with_capacity(p);
    let mut x_int = vec![vec![0_i64; p]; n];
    for c in 0..p {
        let sc = infer_col_scale(x, c, config.scale)?;
        col_scales.push(sc);
        for (i, row_int) in x_int.iter_mut().enumerate() {
            row_int[c] = (x.get(i, c) * sc).round() as i64;
        }
    }

    // Group identical integer covariate vectors to accelerate DP convolution
    let mut grouped: BTreeMap<Vec<i64>, (usize, usize)> = BTreeMap::new();
    for i in 0..n {
        let entry = grouped.entry(x_int[i].clone()).or_insert((0, 0));
        entry.0 += trials_vec[i];
        entry.1 += succ_vec[i];
    }
    let groups: Vec<(Vec<i64>, usize, usize)> = grouped
        .into_iter()
        .map(|(xv, (mg, sg))| (xv, mg, sg))
        .collect();
    let g_cnt = groups.len();
    let total_trials: usize = groups.iter().map(|(_, m, _)| *m).sum();

    let test_cols = if config.test_cols.is_empty() {
        (0..p).collect::<Vec<usize>>()
    } else {
        for &c in &config.test_cols {
            if c >= p {
                return Err(GenmodError::InvalidInput(format!(
                    "test_col {c} out of bounds for {p} columns"
                )));
            }
        }
        config.test_cols.clone()
    };

    // Precompute observed sufficient statistic vector in scaled integers
    let mut t_obs_all = vec![0_i64; p];
    for (xv, _, sg) in &groups {
        for c in 0..p {
            t_obs_all[c] += (*sg as i64) * xv[c];
        }
    }

    let mut terms = Vec::with_capacity(test_cols.len());
    let alpha_half = 0.5 * (1.0 - config.level);

    for &k in &test_cols {
        let cond_cols: Vec<usize> = (0..p).filter(|&c| c != k).collect();
        let nc = cond_cols.len();
        let t_cond_obs: Vec<i64> = cond_cols.iter().map(|&c| t_obs_all[c]).collect();
        let t_k_obs = t_obs_all[k];

        // Suffix min/max achievable bounds on conditioning stats for backward pruning
        let mut suffix_min = vec![vec![0_i64; nc]; g_cnt + 1];
        let mut suffix_max = vec![vec![0_i64; nc]; g_cnt + 1];
        for g in (0..g_cnt).rev() {
            let (ref xv, mg, _) = groups[g];
            let m_i = mg as i64;
            for (ci, &c) in cond_cols.iter().enumerate() {
                let xc = xv[c];
                let lo = (m_i * xc).min(0);
                let hi = (m_i * xc).max(0);
                suffix_min[g][ci] = suffix_min[g + 1][ci] + lo;
                suffix_max[g][ci] = suffix_max[g + 1][ci] + hi;
            }
        }

        // DP state: t_cond -> BTreeMap<t_k, log_count>
        let mut dp: BTreeMap<Vec<i64>, BTreeMap<i64, f64>> = BTreeMap::new();
        let mut init_inner = BTreeMap::new();
        init_inner.insert(0_i64, 0.0_f64);
        dp.insert(vec![0_i64; nc], init_inner);

        for (g, (xv, mg, _)) in groups.iter().enumerate() {
            let mut next_dp: BTreeMap<Vec<i64>, BTreeMap<i64, f64>> = BTreeMap::new();
            let smin = &suffix_min[g + 1];
            let smax = &suffix_max[g + 1];
            let xk = xv[k];

            for (tc, inner) in dp {
                for y_g in 0..=*mg {
                    let yg_i = y_g as i64;
                    let mut next_tc = tc.clone();
                    let mut feasible = true;
                    for (ci, &c) in cond_cols.iter().enumerate() {
                        next_tc[ci] += yg_i * xv[c];
                        if next_tc[ci] + smin[ci] > t_cond_obs[ci]
                            || next_tc[ci] + smax[ci] < t_cond_obs[ci]
                        {
                            feasible = false;
                            break;
                        }
                    }
                    if !feasible {
                        continue;
                    }
                    let lb = ln_binom(*mg, y_g);
                    let entry = next_dp.entry(next_tc).or_default();
                    for (&tk, &lc) in &inner {
                        let next_tk = tk + yg_i * xk;
                        let new_lc = lc + lb;
                        entry
                            .entry(next_tk)
                            .and_modify(|cur| {
                                let mx = (*cur).max(new_lc);
                                *cur = mx + ((*cur - mx).exp() + (new_lc - mx).exp()).ln();
                            })
                            .or_insert(new_lc);
                    }
                }
            }
            dp = next_dp;
        }

        let dist_map = dp.remove(&t_cond_obs).ok_or_else(|| {
            GenmodError::NumericalFailure(
                "exact logistic DP failed to reach observed sufficient statistics".to_string(),
            )
        })?;
        let dist: Vec<(i64, f64)> = dist_map.into_iter().collect();
        let sc = col_scales[k];
        let t_min = dist[0].0;
        let t_max = dist[dist.len() - 1].0;
        let obs_idx = dist
            .iter()
            .position(|&(u, _)| u == t_k_obs)
            .ok_or_else(|| {
                GenmodError::NumericalFailure(
                    "observed statistic missing from conditional support".to_string(),
                )
            })?;

        // Null distribution (beta = 0)
        let (probs_0, mean_0, var_0) = eval_cond_dist_probs(&dist, 0.0);
        let p_obs_0 = probs_0[obs_idx];
        let mut exact_p_value = 0.0;
        let mut mid_p_value = 0.0;
        for &pr in &probs_0 {
            if pr < p_obs_0 - 1e-13 {
                exact_p_value += pr;
                mid_p_value += pr;
            } else if (pr - p_obs_0).abs() <= 1e-13 {
                exact_p_value += pr;
                mid_p_value += 0.5 * pr;
            }
        }
        exact_p_value = exact_p_value.min(1.0);
        mid_p_value = mid_p_value.min(1.0);

        let score_chi2 = if var_0 > 1e-15 {
            ((t_k_obs as f64) - mean_0).powi(2) / var_0
        } else {
            0.0
        };
        let score_p_value = chi2_sf(score_chi2, 1.0);

        let tail_ge = |beta: f64| -> f64 {
            let (pr, _, _) = eval_cond_dist_probs(&dist, beta);
            pr[obs_idx..].iter().sum::<f64>()
        };
        let tail_le = |beta: f64| -> f64 {
            let (pr, _, _) = eval_cond_dist_probs(&dist, beta);
            pr[..=obs_idx].iter().sum::<f64>()
        };
        let mid_ge = |beta: f64| -> f64 {
            let (pr, _, _) = eval_cond_dist_probs(&dist, beta);
            pr[(obs_idx + 1)..].iter().sum::<f64>() + 0.5 * pr[obs_idx]
        };
        let mid_le = |beta: f64| -> f64 {
            let (pr, _, _) = eval_cond_dist_probs(&dist, beta);
            pr[..obs_idx].iter().sum::<f64>() + 0.5 * pr[obs_idx]
        };

        let (beta_scaled, is_mue, se_scaled) = if dist.len() == 1 {
            (0.0, true, None)
        } else if t_k_obs == t_min {
            // MUE: solve P(T == t_min | beta) = 0.5
            let mut lo = -20.0;
            while tail_le(lo) < 0.5 && lo > -100.0 {
                lo *= 2.0;
            }
            let b_mue = brent_root(|b| Ok(tail_le(b) - 0.5), lo, 20.0, 1e-11, 80).unwrap_or(0.0);
            (b_mue, true, None)
        } else if t_k_obs == t_max {
            // MUE: solve P(T == t_max | beta) = 0.5
            let mut hi = 20.0;
            while tail_ge(hi) < 0.5 && hi < 100.0 {
                hi *= 2.0;
            }
            let b_mue = brent_root(|b| Ok(tail_ge(b) - 0.5), -20.0, hi, 1e-11, 80).unwrap_or(0.0);
            (b_mue, true, None)
        } else {
            // CMLE: solve E[T | beta] = t_k_obs
            let target = t_k_obs as f64;
            let mut lo = -1.0;
            while eval_cond_dist_probs(&dist, lo).1 > target && lo > -80.0 {
                lo *= 2.0;
            }
            let mut hi = 1.0;
            while eval_cond_dist_probs(&dist, hi).1 < target && hi < 80.0 {
                hi *= 2.0;
            }
            let b_cmle = brent_root(
                |b| Ok(eval_cond_dist_probs(&dist, b).1 - target),
                lo,
                hi,
                1e-12,
                90,
            )?;
            let (_, _, var_b) = eval_cond_dist_probs(&dist, b_cmle);
            let se = if var_b > 1e-15 {
                Some(1.0 / var_b.sqrt())
            } else {
                None
            };
            (b_cmle, false, se)
        };

        // Exact & mid-p CIs
        let solve_lower = |f: &dyn Fn(f64) -> f64| -> Option<f64> {
            if t_k_obs == t_min || dist.len() <= 1 {
                return None;
            }
            let mut lo = beta_scaled - 1.0;
            while f(lo) > alpha_half && lo > -100.0 {
                lo -= 2.0;
            }
            let mut hi = beta_scaled + 1.0;
            while f(hi) < alpha_half && hi < 100.0 {
                hi += 2.0;
            }
            if f(lo) <= alpha_half && f(hi) >= alpha_half {
                brent_root(|b| Ok(f(b) - alpha_half), lo, hi, 1e-10, 80)
                    .ok()
                    .map(|v| v * sc)
            } else {
                None
            }
        };
        let solve_upper = |f: &dyn Fn(f64) -> f64| -> Option<f64> {
            if t_k_obs == t_max || dist.len() <= 1 {
                return None;
            }
            let mut lo = beta_scaled - 1.0;
            while f(lo) < alpha_half && lo > -100.0 {
                lo -= 2.0;
            }
            let mut hi = beta_scaled + 1.0;
            while f(hi) > alpha_half && hi < 100.0 {
                hi += 2.0;
            }
            if f(lo) >= alpha_half && f(hi) <= alpha_half {
                brent_root(|b| Ok(f(b) - alpha_half), lo, hi, 1e-10, 80)
                    .ok()
                    .map(|v| v * sc)
            } else {
                None
            }
        };

        let exact_ci = (solve_lower(&tail_ge), solve_upper(&tail_le));
        let mid_p_ci = (solve_lower(&mid_ge), solve_upper(&mid_le));

        terms.push(ExactLogisticTerm {
            col: k,
            beta: beta_scaled * sc,
            is_mue,
            std_error: se_scaled.map(|s| s * sc),
            exact_ci,
            mid_p_ci,
            exact_p_value,
            mid_p_value,
            prob_test_p: p_obs_0,
            score_chi2,
            score_p_value,
            t_obs: (t_k_obs as f64) / sc,
            support_range: ((t_min as f64) / sc, (t_max as f64) / sc),
            support_size: dist.len(),
        });
    }

    Ok(ExactLogisticResult {
        terms,
        n_groups: g_cnt,
        n_trials: total_trials,
    })
}

// ---------------------------------------------------------------------------
// 3. Cumulative & Partial Proportional Odds Ordinal Logistic Regression
// ---------------------------------------------------------------------------

/// Configuration for [`fit_ordinal_logit`].
#[derive(Debug, Clone)]
pub struct OrdinalConfig {
    /// Number of ordered categories `J >= 2` (levels `0..J-1`).
    /// When `None`, inferred as `max(y) + 1`.
    pub n_categories: Option<usize>,
    /// Column indices in `X` allowed to have unequal (category-specific) slopes
    /// (Peterson & Harrell 1990 Partial Proportional Odds / `UNEQUALSLOPES`).
    pub unequal_slopes: Vec<usize>,
    /// If `true` (default, matching `MASS::polr` / `statsmodels.OrderedModel`),
    /// `logit P(Y <= j | x) = alpha_j - x^T beta_j` (positive `beta` shifts mass toward higher `Y`).
    /// If `false` (matching SAS `PROC LOGISTIC` ascending), `logit P(Y <= j | x) = alpha_j + x^T beta_j`.
    pub subtract_eta: bool,
    /// Optional observation weights `w_i > 0`.
    pub weights: Option<Vec<f64>>,
    /// Optional linear predictor offset.
    pub offset: Option<Vec<f64>>,
    /// Convergence tolerance.
    pub tol: f64,
    /// Maximum iterations.
    pub max_iter: usize,
}

impl Default for OrdinalConfig {
    fn default() -> Self {
        Self {
            n_categories: None,
            unequal_slopes: Vec::new(),
            subtract_eta: true,
            weights: None,
            offset: None,
            tol: 1e-10,
            max_iter: 300,
        }
    }
}

/// Fitted cumulative or partial proportional odds ordinal logistic model.
#[derive(Debug, Clone)]
pub struct OrdinalResult {
    /// Threshold parameters `alpha_0 .. alpha_{J-2}` (`K = J - 1` thresholds).
    pub thresholds: Vec<f64>,
    /// Standard errors for `thresholds`.
    pub se_thresholds: Vec<f64>,
    /// Common proportional-odds slopes for columns NOT in `unequal_slopes`.
    pub common_beta: Vec<f64>,
    /// Column indices corresponding to `common_beta`.
    pub common_cols: Vec<usize>,
    /// Standard errors for `common_beta`.
    pub se_common_beta: Vec<f64>,
    /// Category-specific slopes for columns IN `unequal_slopes`: `K x len(unequal_slopes)`.
    pub unequal_beta: Mat,
    /// Standard errors matching `unequal_beta`.
    pub se_unequal_beta: Mat,
    /// Column indices corresponding to `unequal_beta` columns.
    pub unequal_cols: Vec<usize>,
    /// Full parameter covariance matrix (`[thresholds, common_beta, vec(unequal_beta)]`).
    pub cov: Mat,
    /// Score test chi-square for Proportional Odds assumption (when `unequal_slopes` is empty and `J >= 3`).
    pub po_score_chi2: Option<f64>,
    /// Degrees of freedom for PO Score test (`(J - 2) * p`).
    pub po_score_df: Option<usize>,
    /// P-value for PO Score test.
    pub po_score_p: Option<f64>,
    /// Predicted category probabilities `N x J`.
    pub probs: Mat,
    /// Log-likelihood at MLE.
    pub log_likelihood: f64,
    /// Null (intercept-only) log-likelihood.
    pub null_log_likelihood: f64,
    /// AIC (`-2 * ll + 2 * k`).
    pub aic: f64,
    /// BIC (`-2 * ll + k * ln(n)`).
    pub bic: f64,
    /// Number of categories `J`.
    pub n_categories: usize,
    /// Number of observations.
    pub n_obs: usize,
    /// Optimizer iterations.
    pub iterations: usize,
    /// Whether convergence criterion was met.
    pub converged: bool,
}

struct OrdEvalSpec<'a> {
    x: &'a Mat,
    y_cat: &'a [usize],
    w: &'a [f64],
    offset: &'a [f64],
    j_cats: usize,
    common_cols: &'a [usize],
    unequal_cols: &'a [usize],
    subtract_eta: bool,
}

fn eval_ordinal_nll_and_grad(spec: &OrdEvalSpec<'_>, params: &[f64]) -> Result<(f64, Vec<f64>)> {
    let x = spec.x;
    let y_cat = spec.y_cat;
    let w = spec.w;
    let offset = spec.offset;
    let j_cats = spec.j_cats;
    let common_cols = spec.common_cols;
    let unequal_cols = spec.unequal_cols;
    let subtract_eta = spec.subtract_eta;
    let k_cut = j_cats - 1;
    let nc = common_cols.len();
    let nu = unequal_cols.len();
    let n = x.rows;
    let sign = if subtract_eta { -1.0 } else { 1.0 };

    // Unpack parameters:
    // If pure PO (nu == 0), parameterize thresholds monotonically via log-gaps:
    // alpha[0] = params[0], alpha[m] = alpha[m-1] + exp(params[m])?
    // Wait: using direct parameters alpha_0..alpha_{k-1} lets BFGS/Newton work directly
    // and avoids Jacobian transformation for covariance, returning Err if F_{j} <= F_{j-1}!
    let alphas = &params[0..k_cut];
    let beta_c = &params[k_cut..k_cut + nc];
    let beta_u = &params[k_cut + nc..]; // k_cut * nu

    let mut nll = 0.0;
    let mut grad = vec![0.0; params.len()];

    for i in 0..n {
        let row = x.row(i);
        let mut eta_c = offset[i];
        for (idx, &col) in common_cols.iter().enumerate() {
            eta_c += row[col] * beta_c[idx];
        }

        let mut f_cum = Vec::with_capacity(k_cut + 2);
        f_cum.push(0.0);
        for m in 0..k_cut {
            let mut eta_u = 0.0;
            for (uidx, &col) in unequal_cols.iter().enumerate() {
                eta_u += row[col] * beta_u[m * nu + uidx];
            }
            let z = alphas[m] + sign * (eta_c + eta_u);
            let fm = expit(z.clamp(-35.0, 35.0));
            if fm <= *f_cum.last().unwrap_or(&0.0) + 1e-14 {
                return Err(GenmodError::NumericalFailure(
                    "non-monotonic cumulative probabilities".to_string(),
                ));
            }
            f_cum.push(fm);
        }
        if 1.0 <= *f_cum.last().unwrap_or(&0.0) + 1e-14 {
            return Err(GenmodError::NumericalFailure(
                "cumulative probability >= 1".to_string(),
            ));
        }
        f_cum.push(1.0);

        let yi = y_cat[i];
        let p_yi = (f_cum[yi + 1] - f_cum[yi]).max(1e-300);
        nll -= w[i] * p_yi.ln();

        // Derivative of -w_i * ln(F_{yi+1} - F_{yi}) wrt z_m for m = 0..k_cut-1:
        // Only m == yi (upper) and m + 1 == yi (lower, i.e. m == yi - 1) contribute!
        if yi < k_cut {
            let fm = f_cum[yi + 1];
            let dfm = fm * (1.0 - fm);
            let g_zm = -w[i] * dfm / p_yi;
            grad[yi] += g_zm;
            for (idx, &col) in common_cols.iter().enumerate() {
                grad[k_cut + idx] += g_zm * sign * row[col];
            }
            for (uidx, &col) in unequal_cols.iter().enumerate() {
                grad[k_cut + nc + yi * nu + uidx] += g_zm * sign * row[col];
            }
        }
        if yi > 0 {
            let m = yi - 1;
            let fm = f_cum[m + 1];
            let dfm = fm * (1.0 - fm);
            let g_zm = w[i] * dfm / p_yi;
            grad[m] += g_zm;
            for (idx, &col) in common_cols.iter().enumerate() {
                grad[k_cut + idx] += g_zm * sign * row[col];
            }
            for (uidx, &col) in unequal_cols.iter().enumerate() {
                grad[k_cut + nc + m * nu + uidx] += g_zm * sign * row[col];
            }
        }
    }

    Ok((nll, grad))
}

/// Fits a cumulative Proportional Odds or Partial Proportional Odds ordinal logistic regression.
pub fn fit_ordinal_logit(x: &Mat, y: &[usize], config: &OrdinalConfig) -> Result<OrdinalResult> {
    let n = x.rows;
    let p = x.cols;
    if n == 0 {
        return Err(GenmodError::InvalidInput("empty design matrix".to_string()));
    }
    if y.len() != n {
        return Err(GenmodError::DimensionMismatch(
            "y length mismatch".to_string(),
        ));
    }
    let max_y = y.iter().copied().max().unwrap_or(0);
    let j_cats = config.n_categories.unwrap_or(max_y + 1);
    if j_cats < 2 {
        return Err(GenmodError::InvalidInput(
            "ordinal logit requires >= 2 categories".to_string(),
        ));
    }
    for (i, &yi) in y.iter().enumerate() {
        if yi >= j_cats {
            return Err(GenmodError::InvalidInput(format!(
                "y[{i}]={yi} >= n_categories={j_cats}"
            )));
        }
    }
    for &c in &config.unequal_slopes {
        if c >= p {
            return Err(GenmodError::InvalidInput(format!(
                "unequal_slopes column {c} out of bounds ({p})"
            )));
        }
    }
    let w = match &config.weights {
        Some(ws) => {
            if ws.len() != n {
                return Err(GenmodError::DimensionMismatch("weights len".to_string()));
            }
            ws.clone()
        }
        None => vec![1.0; n],
    };
    let offset = match &config.offset {
        Some(o) => {
            if o.len() != n {
                return Err(GenmodError::DimensionMismatch("offset len".to_string()));
            }
            o.clone()
        }
        None => vec![0.0; n],
    };

    let mut unequal_cols = config.unequal_slopes.clone();
    unequal_cols.sort_unstable();
    unequal_cols.dedup();
    let common_cols: Vec<usize> = (0..p).filter(|c| !unequal_cols.contains(c)).collect();

    let k_cut = j_cats - 1;
    let nc = common_cols.len();
    let nu = unequal_cols.len();
    let n_params = k_cut + nc + k_cut * nu;

    // Empirical cumulative logits for threshold initialization & null log-likelihood
    let mut counts = vec![0.0; j_cats];
    let mut w_tot = 0.0;
    for i in 0..n {
        counts[y[i]] += w[i];
        w_tot += w[i];
    }
    let mut null_ll = 0.0;
    for &c in &counts {
        if c > 0.0 {
            null_ll += c * (c / w_tot).ln();
        }
    }

    let mut params0 = vec![0.0; n_params];
    if nu > 0 {
        // Warm-start PPO from the converged pure Proportional Odds fit
        let po_cfg = OrdinalConfig {
            n_categories: Some(j_cats),
            unequal_slopes: Vec::new(),
            subtract_eta: config.subtract_eta,
            weights: config.weights.clone(),
            offset: config.offset.clone(),
            tol: 1e-7,
            max_iter: 150,
        };
        if let Ok(po_init) = fit_ordinal_logit(x, y, &po_cfg) {
            params0[0..k_cut].copy_from_slice(&po_init.thresholds);
            for (idx, &col) in common_cols.iter().enumerate() {
                if let Some(pos) = po_init.common_cols.iter().position(|&c| c == col) {
                    params0[k_cut + idx] = po_init.common_beta[pos];
                }
            }
            for m in 0..k_cut {
                for (uidx, &col) in unequal_cols.iter().enumerate() {
                    if let Some(pos) = po_init.common_cols.iter().position(|&c| c == col) {
                        params0[k_cut + nc + m * nu + uidx] = po_init.common_beta[pos];
                    }
                }
            }
        } else {
            let mut cum_p = 0.0;
            for m in 0..k_cut {
                cum_p += (counts[m] / w_tot).max(1e-4);
                let cp = cum_p.clamp(1e-4, 1.0 - 1e-4);
                params0[m] = (cp / (1.0 - cp)).ln();
            }
        }
    } else {
        let mut cum_p = 0.0;
        for m in 0..k_cut {
            cum_p += (counts[m] / w_tot).max(1e-4);
            let cp = cum_p.clamp(1e-4, 1.0 - 1e-4);
            params0[m] = (cp / (1.0 - cp)).ln();
        }
    }

    let ord_spec = OrdEvalSpec {
        x,
        y_cat: y,
        w: &w,
        offset: &offset,
        j_cats,
        common_cols: &common_cols,
        unequal_cols: &unequal_cols,
        subtract_eta: config.subtract_eta,
    };

    let bfgs = bfgs_minimize(
        &params0,
        |pr| eval_ordinal_nll_and_grad(&ord_spec, pr),
        config.tol,
        config.max_iter,
    )?;

    let mut params = bfgs.x;
    // Polish with exact central-diff Hessian Newton-Raphson for < 1e-12 precision and exact covariance
    let compute_hess = |pr: &[f64]| -> Result<Mat> {
        let m = pr.len();
        let mut h = Mat::zeros(m, m);
        for j in 0..m {
            let eps = 1e-7 * pr[j].abs().max(1.0);
            let mut pp = pr.to_vec();
            let mut pm = pr.to_vec();
            pp[j] += eps;
            pm[j] -= eps;
            let (_, gp) = eval_ordinal_nll_and_grad(&ord_spec, &pp)?;
            let (_, gm) = eval_ordinal_nll_and_grad(&ord_spec, &pm)?;
            for i in 0..m {
                h.set(i, j, (gp[i] - gm[i]) / (2.0 * eps));
            }
        }
        for i in 0..m {
            for j in (i + 1)..m {
                let avg = 0.5 * (h.get(i, j) + h.get(j, i));
                h.set(i, j, avg);
                h.set(j, i, avg);
            }
        }
        Ok(h)
    };

    let mut f_cur = bfgs.f_val;
    let mut converged = bfgs.converged;
    for _ in 0..40 {
        let (fv, g) = eval_ordinal_nll_and_grad(&ord_spec, &params)?;
        f_cur = fv;
        let g_inf = g.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        if g_inf <= config.tol * (n as f64).max(1.0) {
            converged = true;
            break;
        }
        if let Ok(h) = compute_hess(&params) {
            let neg_g: Vec<f64> = g.iter().map(|v| -v).collect();
            if let Ok(step) = spd_solve_vec(&h, &neg_g) {
                let slope = dot(&g, &step);
                if slope >= 0.0 {
                    break;
                }
                let step_inf = step.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
                if step_inf <= config.tol {
                    converged = true;
                    break;
                }
                let mut a = 1.0;
                let mut ok = false;
                for _ in 0..25 {
                    let cand: Vec<f64> = params
                        .iter()
                        .zip(step.iter())
                        .map(|(u, v)| u + a * v)
                        .collect();
                    if let Ok((fc, gc)) = eval_ordinal_nll_and_grad(&ord_spec, &cand) {
                        let gc_inf = gc.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
                        if fc <= f_cur + 1e-4 * a * slope + 1e-12 * f_cur.abs()
                            || gc_inf < g_inf * 0.5
                        {
                            params = cand;
                            f_cur = fc;
                            ok = true;
                            break;
                        }
                    }
                    a *= 0.5;
                }
                if !ok {
                    break;
                }
            } else {
                break;
            }
        } else {
            break;
        }
    }

    let (_, g_fin) = eval_ordinal_nll_and_grad(&ord_spec, &params)?;
    let g_fin_inf = g_fin.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
    if g_fin_inf <= config.tol.max(1e-7) * (n as f64).max(1.0) {
        converged = true;
    }

    let hess = compute_hess(&params)?;
    let cov = lu_inv(&hess)?;

    let thresholds = params[0..k_cut].to_vec();
    let se_thresholds: Vec<f64> = (0..k_cut).map(|m| cov.get(m, m).max(0.0).sqrt()).collect();
    let common_beta = params[k_cut..k_cut + nc].to_vec();
    let se_common_beta: Vec<f64> = (0..nc)
        .map(|m| cov.get(k_cut + m, k_cut + m).max(0.0).sqrt())
        .collect();

    let mut unequal_beta = Mat::zeros(k_cut, nu);
    let mut se_unequal_beta = Mat::zeros(k_cut, nu);
    for m in 0..k_cut {
        for u in 0..nu {
            let idx = k_cut + nc + m * nu + u;
            unequal_beta.set(m, u, params[idx]);
            se_unequal_beta.set(m, u, cov.get(idx, idx).max(0.0).sqrt());
        }
    }

    // Predicted probabilities N x J
    let sign = if config.subtract_eta { -1.0 } else { 1.0 };
    let mut probs = Mat::zeros(n, j_cats);
    for (i, &off_i) in offset.iter().enumerate() {
        let row = x.row(i);
        let mut eta_c = off_i;
        for (idx, &col) in common_cols.iter().enumerate() {
            eta_c += row[col] * common_beta[idx];
        }
        let mut prev_f = 0.0;
        for (m, &thresh_m) in thresholds.iter().enumerate() {
            let mut eta_u = 0.0;
            for (uidx, &col) in unequal_cols.iter().enumerate() {
                eta_u += row[col] * unequal_beta.get(m, uidx);
            }
            let fm = expit((thresh_m + sign * (eta_c + eta_u)).clamp(-35.0, 35.0));
            probs.set(i, m, (fm - prev_f).max(0.0));
            prev_f = fm;
        }
        probs.set(i, k_cut, (1.0 - prev_f).max(0.0));
    }

    // Score test for Proportional Odds when pure PO (nu == 0) and J >= 3
    let (po_score_chi2, po_score_df, po_score_p) = if nu == 0 && j_cats >= 3 && p > 0 {
        let all_cols: Vec<usize> = (0..p).collect();
        let ppo_spec = OrdEvalSpec {
            x,
            y_cat: y,
            w: &w,
            offset: &offset,
            j_cats,
            common_cols: &[],
            unequal_cols: &all_cols,
            subtract_eta: config.subtract_eta,
        };
        let mut ppo_params = vec![0.0; k_cut + k_cut * p];
        ppo_params[0..k_cut].copy_from_slice(&thresholds);
        for m in 0..k_cut {
            for c in 0..p {
                ppo_params[k_cut + m * p + c] = common_beta[c];
            }
        }
        // Score and Hessian under full PPO evaluated at PO MLE
        if let Ok((_, grad_ppo)) = eval_ordinal_nll_and_grad(&ppo_spec, &ppo_params) {
            let m_ppo = ppo_params.len();
            let mut h_ppo = Mat::zeros(m_ppo, m_ppo);
            let mut ok_h = true;
            for j in 0..m_ppo {
                let eps = 1e-6 * ppo_params[j].abs().max(1.0);
                let mut pp = ppo_params.clone();
                let mut pm = ppo_params.clone();
                pp[j] += eps;
                pm[j] -= eps;
                if let (Ok((_, gp)), Ok((_, gm))) = (
                    eval_ordinal_nll_and_grad(&ppo_spec, &pp),
                    eval_ordinal_nll_and_grad(&ppo_spec, &pm),
                ) {
                    for i in 0..m_ppo {
                        h_ppo.set(i, j, (gp[i] - gm[i]) / (2.0 * eps));
                    }
                } else {
                    ok_h = false;
                    break;
                }
            }
            if ok_h {
                for i in 0..m_ppo {
                    for j in (i + 1)..m_ppo {
                        let avg = 0.5 * (h_ppo.get(i, j) + h_ppo.get(j, i));
                        h_ppo.set(i, j, avg);
                        h_ppo.set(j, i, avg);
                    }
                }
                if let Ok(inv_h) = lu_inv(&h_ppo) {
                    // Notice score test: U^T * I_ppo^-1 * U equals (g^T H^-1 g) because PO score wrt
                    // common parameters is already 0, and transforming to contrast params preserves quadratic form!
                    if let Ok(tmp) = inv_h.mul_vec(&grad_ppo) {
                        let stat = dot(&grad_ppo, &tmp).max(0.0);
                        let df = (k_cut - 1) * p;
                        (Some(stat), Some(df), Some(chi2_sf(stat, df as f64)))
                    } else {
                        (None, None, None)
                    }
                } else {
                    (None, None, None)
                }
            } else {
                (None, None, None)
            }
        } else {
            (None, None, None)
        }
    } else {
        (None, None, None)
    };

    let ll = -f_cur;
    let k_f = n_params as f64;
    let aic = -2.0 * ll + 2.0 * k_f;
    let bic = -2.0 * ll + k_f * (n as f64).ln();

    Ok(OrdinalResult {
        thresholds,
        se_thresholds,
        common_beta,
        common_cols,
        se_common_beta,
        unequal_beta,
        se_unequal_beta,
        unequal_cols,
        cov,
        po_score_chi2,
        po_score_df,
        po_score_p,
        probs,
        log_likelihood: ll,
        null_log_likelihood: null_ll,
        aic,
        bic,
        n_categories: j_cats,
        n_obs: n,
        iterations: bfgs.iterations,
        converged,
    })
}

// ---------------------------------------------------------------------------
// 4. Multinomial Baseline-Category Logistic Regression (`LINK=GLOGIT`)
// ---------------------------------------------------------------------------

/// Configuration for [`fit_multinomial_logit`].
#[derive(Debug, Clone)]
pub struct MultinomialConfig {
    /// Number of nominal categories `J >= 2` (levels `0..J-1`).
    pub n_categories: Option<usize>,
    /// Reference (baseline) category index (default `0`).
    pub ref_category: usize,
    /// Optional observation weights `w_i > 0`.
    pub weights: Option<Vec<f64>>,
    /// Convergence tolerance on gradient infinity norm.
    pub tol: f64,
    /// Maximum Newton-Raphson iterations.
    pub max_iter: usize,
}

impl Default for MultinomialConfig {
    fn default() -> Self {
        Self {
            n_categories: None,
            ref_category: 0,
            weights: None,
            tol: 1e-11,
            max_iter: 100,
        }
    }
}

/// Fitted baseline-category multinomial logistic regression (`LINK=GLOGIT`).
#[derive(Debug, Clone)]
pub struct MultinomialResult {
    /// Non-reference category indices in parameter row order.
    pub non_ref_categories: Vec<usize>,
    /// Reference category index.
    pub ref_category: usize,
    /// Estimated coefficients `(J - 1) x p` (one row per non-reference category).
    pub beta: Mat,
    /// Standard errors `(J - 1) x p`.
    pub std_errors: Mat,
    /// Full covariance matrix `(J - 1)*p x (J - 1)*p`.
    pub cov: Mat,
    /// Predicted category probabilities `N x J`.
    pub probs: Mat,
    /// Log-likelihood at MLE.
    pub log_likelihood: f64,
    /// Null (intercept-only) log-likelihood.
    pub null_log_likelihood: f64,
    /// Likelihood-ratio chi-square vs null model.
    pub lr_chi2: f64,
    /// McFadden's pseudo-R2 (`1 - ll / null_ll`).
    pub pseudo_r2: f64,
    /// AIC (`-2 * ll + 2 * k`).
    pub aic: f64,
    /// BIC (`-2 * ll + k * ln(n)`).
    pub bic: f64,
    /// Number of observations.
    pub n_obs: usize,
    /// Number of Newton-Raphson iterations.
    pub iterations: usize,
    /// Whether convergence criterion was achieved.
    pub converged: bool,
}

/// Fits baseline-category multinomial logistic regression (`PROC LOGISTIC LINK=GLOGIT`).
pub fn fit_multinomial_logit(
    x: &Mat,
    y: &[usize],
    config: &MultinomialConfig,
) -> Result<MultinomialResult> {
    let n = x.rows;
    let p = x.cols;
    if n == 0 || p == 0 {
        return Err(GenmodError::InvalidInput("empty design matrix".to_string()));
    }
    if y.len() != n {
        return Err(GenmodError::DimensionMismatch(
            "y length mismatch".to_string(),
        ));
    }
    let max_y = y.iter().copied().max().unwrap_or(0);
    let j_cats = config.n_categories.unwrap_or(max_y + 1);
    if j_cats < 2 {
        return Err(GenmodError::InvalidInput(
            "multinomial logit requires >= 2 categories".to_string(),
        ));
    }
    if config.ref_category >= j_cats {
        return Err(GenmodError::InvalidInput(format!(
            "ref_category {} >= n_categories {j_cats}",
            config.ref_category
        )));
    }
    for (i, &yi) in y.iter().enumerate() {
        if yi >= j_cats {
            return Err(GenmodError::InvalidInput(format!(
                "y[{i}]={yi} >= n_categories={j_cats}"
            )));
        }
    }
    let w = match &config.weights {
        Some(ws) => {
            if ws.len() != n {
                return Err(GenmodError::DimensionMismatch("weights len".to_string()));
            }
            ws.clone()
        }
        None => vec![1.0; n],
    };

    let non_ref: Vec<usize> = (0..j_cats).filter(|&c| c != config.ref_category).collect();
    let k_eq = non_ref.len();
    let dim = k_eq * p;

    let mut counts = vec![0.0; j_cats];
    let mut w_tot = 0.0;
    for i in 0..n {
        counts[y[i]] += w[i];
        w_tot += w[i];
    }
    let mut null_ll = 0.0;
    for &c in &counts {
        if c > 0.0 {
            null_ll += c * (c / w_tot).ln();
        }
    }

    let mut cat_to_eq = vec![None; j_cats];
    for (eq_idx, &cat) in non_ref.iter().enumerate() {
        cat_to_eq[cat] = Some(eq_idx);
    }

    let mut theta = vec![0.0; dim];
    let eval_mn = |th: &[f64], need_hess: bool| -> Result<(f64, Vec<f64>, Option<Mat>, Mat)> {
        let mut nll = 0.0;
        let mut grad = vec![0.0; dim];
        let mut hess = if need_hess {
            Some(Mat::zeros(dim, dim))
        } else {
            None
        };
        let mut probs = Mat::zeros(n, j_cats);

        let mut etas = vec![0.0; j_cats];
        for i in 0..n {
            let row = x.row(i);
            etas.fill(0.0);
            let mut max_eta = 0.0_f64;
            for (eq_idx, &cat) in non_ref.iter().enumerate() {
                let e = dot(row, &th[eq_idx * p..(eq_idx + 1) * p]);
                etas[cat] = e;
                if e > max_eta {
                    max_eta = e;
                }
            }
            let mut sum_exp = 0.0;
            for &e in &etas {
                sum_exp += (e - max_eta).exp();
            }
            let log_denom = max_eta + sum_exp.ln();
            let yi = y[i];
            nll -= w[i] * (etas[yi] - log_denom);

            for (c, &e) in etas.iter().enumerate() {
                let pr = (e - log_denom).exp();
                probs.set(i, c, pr);
            }

            // Gradient of NLL: sum_i w_i * (p_{i, cat} - I(y_i == cat)) * x_i
            for (eq_a, &cat_a) in non_ref.iter().enumerate() {
                let pa = probs.get(i, cat_a);
                let ind = if yi == cat_a { 1.0 } else { 0.0 };
                let diff = w[i] * (pa - ind);
                let off_a = eq_a * p;
                for r in 0..p {
                    grad[off_a + r] += diff * row[r];
                }
            }

            if let Some(ref mut h_mat) = hess {
                for (eq_a, &cat_a) in non_ref.iter().enumerate() {
                    let pa = probs.get(i, cat_a);
                    let off_a = eq_a * p;
                    for (eq_b, &cat_b) in non_ref.iter().enumerate().skip(eq_a) {
                        let pb = probs.get(i, cat_b);
                        let factor = w[i] * pa * (if eq_a == eq_b { 1.0 - pb } else { -pb });
                        let off_b = eq_b * p;
                        for (r, &xr) in row.iter().enumerate() {
                            let fr = factor * xr;
                            for (s, &xs) in row.iter().enumerate() {
                                h_mat.add_assign(off_a + r, off_b + s, fr * xs);
                            }
                        }
                    }
                }
            }
        }
        if let Some(ref mut h_mat) = hess {
            for eq_a in 0..k_eq {
                for eq_b in (eq_a + 1)..k_eq {
                    let off_a = eq_a * p;
                    let off_b = eq_b * p;
                    for r in 0..p {
                        for s in 0..p {
                            let v = h_mat.get(off_a + r, off_b + s);
                            h_mat.set(off_b + s, off_a + r, v);
                        }
                    }
                }
            }
        }
        let _ = log1p_exp(0.0);
        Ok((nll, grad, hess, probs))
    };

    let mut converged = false;
    let mut iters = 0;
    let (mut nll_cur, mut grad_cur, mut hess_opt, _) = eval_mn(&theta, true)?;

    for iter in 0..config.max_iter {
        iters = iter + 1;
        let g_inf = grad_cur.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        if g_inf <= config.tol {
            converged = true;
            break;
        }
        let h_mat = hess_opt.as_ref().ok_or_else(|| {
            GenmodError::NumericalFailure("missing Hessian in multinomial".to_string())
        })?;
        let neg_g: Vec<f64> = grad_cur.iter().map(|v| -v).collect();
        let step = spd_solve_vec(h_mat, &neg_g)?;
        let slope = dot(&grad_cur, &step);
        let mut alpha = 1.0;
        let mut accepted = false;
        for _ in 0..30 {
            let cand: Vec<f64> = theta
                .iter()
                .zip(step.iter())
                .map(|(a, b)| a + alpha * b)
                .collect();
            if let Ok((nll_c, g_c, h_c, _)) = eval_mn(&cand, true) {
                if nll_c.is_finite() && nll_c <= nll_cur + 1e-4 * alpha * slope {
                    theta = cand;
                    nll_cur = nll_c;
                    grad_cur = g_c;
                    hess_opt = h_c;
                    accepted = true;
                    break;
                }
            }
            alpha *= 0.5;
        }
        if !accepted {
            break;
        }
        if alpha * step.iter().map(|v| v.abs()).fold(0.0_f64, f64::max) <= config.tol
            && grad_cur.iter().map(|v| v.abs()).fold(0.0_f64, f64::max) <= config.tol * 100.0
        {
            converged = true;
            break;
        }
    }

    let (_, _, hess_fin, probs) = eval_mn(&theta, true)?;
    let h_fin = hess_fin.ok_or_else(|| {
        GenmodError::NumericalFailure("missing final Hessian in multinomial".to_string())
    })?;
    let cov = lu_inv(&h_fin)?;

    let mut beta_mat = Mat::zeros(k_eq, p);
    let mut se_mat = Mat::zeros(k_eq, p);
    for eq_a in 0..k_eq {
        for r in 0..p {
            let idx = eq_a * p + r;
            beta_mat.set(eq_a, r, theta[idx]);
            se_mat.set(eq_a, r, cov.get(idx, idx).max(0.0).sqrt());
        }
    }

    let ll = -nll_cur;
    let lr_chi2 = (2.0 * (ll - null_ll)).max(0.0);
    let pseudo_r2 = if null_ll.abs() > 1e-12 {
        1.0 - ll / null_ll
    } else {
        0.0
    };
    let k_f = dim as f64;
    let aic = -2.0 * ll + 2.0 * k_f;
    let bic = -2.0 * ll + k_f * (n as f64).ln();

    Ok(MultinomialResult {
        non_ref_categories: non_ref,
        ref_category: config.ref_category,
        beta: beta_mat,
        std_errors: se_mat,
        cov,
        probs,
        log_likelihood: ll,
        null_log_likelihood: null_ll,
        lr_chi2,
        pseudo_r2,
        aic,
        bic,
        n_obs: n,
        iterations: iters,
        converged,
    })
}
