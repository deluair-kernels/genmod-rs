//! Generalized Estimating Equations (`PROC GENMOD REPEATED`), small-sample bias-corrected
//! sandwich covariance estimators, `QIC`/`QICu`, Alternating Logistic Regressions (`ALR`),
//! and Inverse-Probability-Weighted GEE (`WGEE`) for MAR missingness.

use crate::error::{GenmodError, Result};
use crate::glm::{
    fit_glm, link_dmu_deta, link_mu, resolve_link, variance_fn, DispersionMethod, Family,
    GlmConfig, Link,
};
use crate::linalg::{
    dot, ensure_corr_pd, lu_inv, lu_solve_vec, spd_inv_and_logdet, spd_solve_vec, symmetric_power,
    Mat,
};
use crate::math::{expit, norm_cdf, two_sided_norm_p};
use std::collections::BTreeMap;

/// Working correlation structure for GEE (`TYPE=` in `PROC GENMOD REPEATED`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CorrStructure {
    /// Independence (`R_i = I`).
    Independence,
    /// Exchangeable / compound symmetry (`R_{jk} = alpha` for `j != k`).
    Exchangeable,
    /// First-order autoregressive (`R_{jk} = alpha^|t_j - t_k|`).
    Ar1,
    /// m-Dependent Toeplitz banded correlation (`R_{jk} = alpha_{|t_j - t_k|}` for lag `<= m`).
    MDependent(usize),
    /// Unstructured working correlation matrix `R`.
    Unstructured,
}

/// Configuration for [`fit_gee`].
#[derive(Debug, Clone)]
pub struct GeeConfig {
    /// Marginal exponential-family distribution.
    pub family: Family,
    /// Marginal link function.
    pub link: Link,
    /// Working correlation structure.
    pub corr: CorrStructure,
    /// Dispersion estimation method (`None` uses Pearson `X^2 / (N - p)`).
    pub dispersion: Option<DispersionMethod>,
    /// Optional cluster-level weights (length `N`, constant within cluster, or observation weights).
    pub weights: Option<Vec<f64>>,
    /// Optional linear predictor offset.
    pub offset: Option<Vec<f64>>,
    /// Optional within-cluster integer time/wave index (used for `AR(1)`, `MDEP`, `UN`).
    pub time: Option<Vec<i64>>,
    /// Fay-Graubard upper bound `b` (default `0.75`).
    pub fay_graubard_bound: f64,
    /// Convergence tolerance on `||delta_beta||_inf`.
    pub tol: f64,
    /// Maximum GEE scoring iterations.
    pub max_iter: usize,
}

impl Default for GeeConfig {
    fn default() -> Self {
        Self {
            family: Family::Gaussian,
            link: Link::Canonical,
            corr: CorrStructure::Exchangeable,
            dispersion: None,
            weights: None,
            offset: None,
            time: None,
            fay_graubard_bound: 0.75,
            tol: 1e-7,
            max_iter: 200,
        }
    }
}

/// GEE fit output with model-based, Liang-Zeger, Mancl-DeRouen, Kauermann-Carroll,
/// and Fay-Graubard standard errors and `QIC`/`QICu`.
#[derive(Debug, Clone)]
pub struct GeeResult {
    /// Estimated marginal regression coefficients `beta`.
    pub beta: Vec<f64>,
    /// Model-based (naive) standard errors.
    pub se_model: Vec<f64>,
    /// Liang & Zeger (1986) empirical sandwich standard errors.
    pub se_sandwich: Vec<f64>,
    /// Mancl & DeRouen (2001) bias-corrected sandwich standard errors.
    pub se_mancl_derouen: Vec<f64>,
    /// Kauermann & Carroll (2001) bias-corrected sandwich standard errors.
    pub se_kauermann_carroll: Vec<f64>,
    /// Fay & Graubard (2001) bias-corrected sandwich standard errors.
    pub se_fay_graubard: Vec<f64>,
    /// Wald z-statistics (using Liang-Zeger sandwich SEs).
    pub z_stats: Vec<f64>,
    /// Two-sided p-values (using Liang-Zeger sandwich SEs).
    pub p_values: Vec<f64>,
    /// Model-based covariance `phi * B^-1`.
    pub cov_model: Mat,
    /// Liang-Zeger robust sandwich covariance.
    pub cov_sandwich: Mat,
    /// Mancl-DeRouen small-sample bias-corrected covariance.
    pub cov_mancl_derouen: Mat,
    /// Kauermann-Carroll small-sample bias-corrected covariance.
    pub cov_kauermann_carroll: Mat,
    /// Fay-Graubard small-sample bias-corrected covariance.
    pub cov_fay_graubard: Mat,
    /// Working correlation parameters (e.g. `[alpha]` for EXCH/AR1, lags for MDEP, or lower triangle for UN).
    pub dep_params: Vec<f64>,
    /// Representative working correlation matrix (`T_max x T_max`).
    pub working_corr: Mat,
    /// Estimated dispersion / scale parameter `phi`.
    pub dispersion: f64,
    /// Pan (2001) Quasi-likelihood under the Independence model Criterion (`QIC`).
    pub qic: f64,
    /// Pan (2001) simplified `QICu = -2 * Q_I + 2 * p`.
    pub qicu: f64,
    /// Quasi-likelihood under independence evaluated at GEE `beta`.
    pub quasi_likelihood: f64,
    /// Fitted marginal linear predictors `eta`.
    pub eta: Vec<f64>,
    /// Fitted marginal means `mu`.
    pub mu: Vec<f64>,
    /// Number of clusters `K`.
    pub n_clusters: usize,
    /// Total number of observations `N`.
    pub n_obs: usize,
    /// Number of GEE iterations.
    pub iterations: usize,
    /// Whether convergence was achieved.
    pub converged: bool,
}

#[derive(Debug, Clone)]
struct ClusterSlice {
    obs_indices: Vec<usize>,
    times: Vec<i64>,
    slots: Vec<usize>,
}

fn build_clusters(cluster_ids: &[i64], time: Option<&[i64]>) -> Result<(Vec<ClusterSlice>, usize)> {
    let n = cluster_ids.len();
    if n == 0 {
        return Err(GenmodError::InvalidInput("empty cluster_ids".to_string()));
    }
    if let Some(t) = time {
        if t.len() != n {
            return Err(GenmodError::DimensionMismatch(
                "time vector length mismatch".to_string(),
            ));
        }
    }

    let mut groups: BTreeMap<i64, Vec<usize>> = BTreeMap::new();
    for (i, &cid) in cluster_ids.iter().enumerate() {
        groups.entry(cid).or_default().push(i);
    }

    // Determine global slot mapping if explicit times exist
    let mut time_to_slot: BTreeMap<i64, usize> = BTreeMap::new();
    let mut max_size = 0usize;
    if let Some(t) = time {
        for &tv in t {
            time_to_slot.entry(tv).or_insert(0);
        }
        for (slot_idx, (_, val)) in time_to_slot.iter_mut().enumerate() {
            *val = slot_idx;
        }
        max_size = time_to_slot.len();
    }

    let mut clusters = Vec::with_capacity(groups.len());
    for (_, mut idxs) in groups {
        if let Some(t) = time {
            idxs.sort_by_key(|&i| t[i]);
            let times: Vec<i64> = idxs.iter().map(|&i| t[i]).collect();
            for w in times.windows(2) {
                if w[0] == w[1] {
                    return Err(GenmodError::InvalidInput(format!(
                        "duplicate time {} within cluster {}",
                        w[0], cluster_ids[idxs[0]]
                    )));
                }
            }
            let slots: Vec<usize> = times.iter().map(|tv| time_to_slot[tv]).collect();
            clusters.push(ClusterSlice {
                obs_indices: idxs,
                times,
                slots,
            });
        } else {
            let ni = idxs.len();
            if ni > max_size {
                max_size = ni;
            }
            let times: Vec<i64> = (0..ni as i64).collect();
            let slots: Vec<usize> = (0..ni).collect();
            clusters.push(ClusterSlice {
                obs_indices: idxs,
                times,
                slots,
            });
        }
    }

    Ok((clusters, max_size.max(1)))
}

fn quasi_likelihood_obs(family: &Family, y: f64, mu: f64, nb_alpha: f64) -> f64 {
    match family {
        Family::Gaussian => -0.5 * (y - mu) * (y - mu),
        Family::Binomial { .. } => {
            let m = mu.clamp(1e-15, 1.0 - 1e-15);
            y * m.ln() + (1.0 - y) * (1.0 - m).ln()
        }
        Family::Poisson => {
            let m = mu.max(1e-15);
            y * m.ln() - m
        }
        Family::Gamma => {
            let m = mu.max(1e-15);
            -y / m - m.ln()
        }
        Family::InverseGaussian => {
            let m = mu.max(1e-15);
            -y / (2.0 * m * m) + 1.0 / m
        }
        Family::NegativeBinomial { .. } => {
            let m = mu.max(1e-15);
            if nb_alpha <= 1e-12 {
                y * m.ln() - m
            } else {
                let k = 1.0 / nb_alpha;
                y * (nb_alpha * m / (1.0 + nb_alpha * m)).ln() - k * (1.0 + nb_alpha * m).ln()
            }
        }
        Family::Tweedie { power } => {
            let p = *power;
            let m = mu.max(1e-15);
            if (p - 1.0).abs() < 1e-12 {
                y * m.ln() - m
            } else if (p - 2.0).abs() < 1e-12 {
                -y / m - m.ln()
            } else {
                y * m.powf(1.0 - p) / (1.0 - p) - m.powf(2.0 - p) / (2.0 - p)
            }
        }
    }
}

fn estimate_working_corr(
    corr: CorrStructure,
    clusters: &[ClusterSlice],
    pearson_r: &[f64],
    phi: f64,
    p_cols: usize,
    t_max: usize,
) -> Result<(Vec<f64>, Mat)> {
    let n_obs = pearson_r.len() as f64;
    let p_f = p_cols as f64;
    let _ = n_obs;

    match corr {
        CorrStructure::Independence => Ok((vec![], Mat::identity(t_max))),
        CorrStructure::Exchangeable => {
            let mut sum_pairs = 0.0;
            let mut n_pairs = 0.0;
            for cl in clusters {
                let ni = cl.obs_indices.len();
                if ni < 2 {
                    continue;
                }
                let mut s_r = 0.0;
                let mut s_r2 = 0.0;
                for &idx in &cl.obs_indices {
                    let r = pearson_r[idx];
                    s_r += r;
                    s_r2 += r * r;
                }
                sum_pairs += 0.5 * (s_r * s_r - s_r2);
                n_pairs += 0.5 * ((ni * (ni - 1)) as f64);
            }
            let denom = phi * (n_pairs - p_f).max(1.0);
            let min_alpha = if t_max > 1 {
                -1.0 / ((t_max - 1) as f64) + 1e-4
            } else {
                -0.99
            };
            let alpha = if n_pairs > 0.0 {
                (sum_pairs / denom).clamp(min_alpha, 0.99)
            } else {
                0.0
            };
            let mat_dim = t_max.min(64);
            let mut r_mat = Mat::identity(mat_dim);
            for i in 0..mat_dim {
                for j in 0..mat_dim {
                    if i != j {
                        r_mat.set(i, j, alpha);
                    }
                }
            }
            Ok((vec![alpha], r_mat))
        }
        CorrStructure::Ar1 => {
            let mut sum_lag1 = 0.0;
            let mut n_lag1 = 0.0;
            for cl in clusters {
                let ni = cl.obs_indices.len();
                for a in 0..ni {
                    for b in (a + 1)..ni {
                        if (cl.times[b] - cl.times[a]).abs() == 1 {
                            sum_lag1 += pearson_r[cl.obs_indices[a]] * pearson_r[cl.obs_indices[b]];
                            n_lag1 += 1.0;
                        }
                    }
                }
            }
            let denom = phi * (n_lag1 - p_f).max(1.0);
            let alpha = if n_lag1 > 0.0 {
                (sum_lag1 / denom).clamp(-0.98, 0.98)
            } else {
                0.0
            };
            let mat_dim = t_max.min(64);
            let mut r_mat = Mat::identity(mat_dim);
            for i in 0..mat_dim {
                for j in 0..mat_dim {
                    if i != j {
                        let lag = (i as i64 - j as i64).abs() as i32;
                        r_mat.set(i, j, alpha.powi(lag));
                    }
                }
            }
            Ok((vec![alpha], r_mat))
        }
        CorrStructure::MDependent(m) => {
            let mut alphas = vec![0.0; m];
            for lag in 1..=m {
                let mut sum_l = 0.0;
                let mut cnt_l = 0.0;
                for cl in clusters {
                    let ni = cl.obs_indices.len();
                    for a in 0..ni {
                        for b in (a + 1)..ni {
                            if (cl.times[b] - cl.times[a]).unsigned_abs() as usize == lag {
                                sum_l +=
                                    pearson_r[cl.obs_indices[a]] * pearson_r[cl.obs_indices[b]];
                                cnt_l += 1.0;
                            }
                        }
                    }
                }
                if cnt_l > 0.0 {
                    alphas[lag - 1] = (sum_l / (phi * (cnt_l - p_f).max(1.0))).clamp(-0.98, 0.98);
                }
            }
            let mut r_mat = Mat::identity(t_max);
            for i in 0..t_max {
                for j in 0..t_max {
                    if i != j {
                        let lag = (i as i64 - j as i64).unsigned_abs() as usize;
                        if lag >= 1 && lag <= m {
                            r_mat.set(i, j, alphas[lag - 1]);
                        }
                    }
                }
            }
            let r_pd = ensure_corr_pd(&r_mat, 1e-4)?;
            Ok((alphas, r_pd))
        }
        CorrStructure::Unstructured => {
            let mut sum_ij = Mat::zeros(t_max, t_max);
            let mut sum_ii = Mat::zeros(t_max, t_max);
            let mut sum_jj = Mat::zeros(t_max, t_max);
            for cl in clusters {
                let ni = cl.obs_indices.len();
                for a in 0..ni {
                    for b in (a + 1)..ni {
                        let sa = cl.slots[a];
                        let sb = cl.slots[b];
                        let ra = pearson_r[cl.obs_indices[a]];
                        let rb = pearson_r[cl.obs_indices[b]];
                        sum_ij.add_assign(sa, sb, ra * rb);
                        sum_ij.add_assign(sb, sa, ra * rb);
                        sum_ii.add_assign(sa, sb, ra * ra);
                        sum_ii.add_assign(sb, sa, rb * rb);
                        sum_jj.add_assign(sa, sb, rb * rb);
                        sum_jj.add_assign(sb, sa, ra * ra);
                    }
                }
            }
            let _ = phi;
            let mut r_mat = Mat::identity(t_max);
            let mut params = Vec::new();
            for i in 0..t_max {
                for j in (i + 1)..t_max {
                    let denom = (sum_ii.get(i, j) * sum_jj.get(i, j)).sqrt();
                    let val = if denom > 1e-15 {
                        (sum_ij.get(i, j) / denom).clamp(-0.98, 0.98)
                    } else {
                        0.0
                    };
                    r_mat.set(i, j, val);
                    r_mat.set(j, i, val);
                    params.push(val);
                }
            }
            let r_pd = ensure_corr_pd(&r_mat, 1e-4)?;
            Ok((params, r_pd))
        }
    }
}

fn build_cluster_working_corr(
    corr: CorrStructure,
    cl: &ClusterSlice,
    dep_params: &[f64],
    global_r: &Mat,
) -> Result<Mat> {
    let ni = cl.obs_indices.len();
    let mut r_i = Mat::identity(ni);
    match corr {
        CorrStructure::Independence => Ok(r_i),
        CorrStructure::Exchangeable => {
            let alpha = dep_params.first().copied().unwrap_or(0.0);
            for a in 0..ni {
                for b in 0..ni {
                    if a != b {
                        r_i.set(a, b, alpha);
                    }
                }
            }
            ensure_corr_pd(&r_i, 1e-6)
        }
        CorrStructure::Ar1 => {
            let alpha = dep_params.first().copied().unwrap_or(0.0);
            for a in 0..ni {
                for b in (a + 1)..ni {
                    let dt = (cl.times[b] - cl.times[a]).abs() as i32;
                    let val = alpha.powi(dt);
                    r_i.set(a, b, val);
                    r_i.set(b, a, val);
                }
            }
            ensure_corr_pd(&r_i, 1e-6)
        }
        CorrStructure::MDependent(m) => {
            for a in 0..ni {
                for b in (a + 1)..ni {
                    let dt = (cl.times[b] - cl.times[a]).unsigned_abs() as usize;
                    if dt >= 1 && dt <= m {
                        let val = dep_params[dt - 1];
                        r_i.set(a, b, val);
                        r_i.set(b, a, val);
                    }
                }
            }
            ensure_corr_pd(&r_i, 1e-6)
        }
        CorrStructure::Unstructured => {
            for a in 0..ni {
                for b in (a + 1)..ni {
                    let val = global_r.get(cl.slots[a], cl.slots[b]);
                    r_i.set(a, b, val);
                    r_i.set(b, a, val);
                }
            }
            ensure_corr_pd(&r_i, 1e-6)
        }
    }
}

/// Computes cluster-level `bread_i = D_i^T V_i^-1 W_i D_i` (`p x p`) and
/// `score_i = D_i^T V_i^-1 W_i e_i` (`p`) using closed-form `O(n_i * p)` inversion for
/// `Independence`, `Exchangeable` (Sherman-Morrison), and unit-spaced `Ar1` (tridiagonal).
#[allow(clippy::too_many_arguments)]
fn cluster_bread_and_score(
    x: &Mat,
    y: &[f64],
    eta: &[f64],
    mu: &[f64],
    prior_w: &[f64],
    ipw_weights: Option<&[f64]>,
    family: &Family,
    link: crate::glm::ResolvedLink,
    nb_alpha: f64,
    corr: CorrStructure,
    cl: &ClusterSlice,
    dep_params: &[f64],
    global_r: &Mat,
) -> Result<(Mat, Vec<f64>)> {
    let ni = cl.obs_indices.len();
    let p = x.cols;
    let mut g_data = vec![0.0; ni * p];
    let mut w_diag = vec![0.0; ni];
    let mut rw = vec![0.0; ni];

    for (a, &idx) in cl.obs_indices.iter().enumerate() {
        let dmu = link_dmu_deta(link, eta[idx], mu[idx]);
        let v = variance_fn(family, mu[idx], nb_alpha);
        let a_inv_sqrt = 1.0 / v.sqrt();
        let wi = prior_w[idx] * ipw_weights.map_or(1.0, |w| w[idx]);
        w_diag[a] = wi;
        rw[a] = a_inv_sqrt * wi * (y[idx] - mu[idx]);
        let scale = a_inv_sqrt * dmu;
        let row = x.row(idx);
        let off = a * p;
        for j in 0..p {
            g_data[off + j] = scale * row[j];
        }
    }

    let mut bread_i = Mat::zeros(p, p);
    let mut score_i = vec![0.0; p];

    match corr {
        CorrStructure::Independence => {
            for a in 0..ni {
                let ga = &g_data[a * p..(a + 1) * p];
                let wi = w_diag[a];
                let rwa = rw[a];
                for r in 0..p {
                    score_i[r] += ga[r] * rwa;
                    let wgr = wi * ga[r];
                    let off = r * p;
                    for c in 0..p {
                        bread_i.data[off + c] += wgr * ga[c];
                    }
                }
            }
            return Ok((bread_i, score_i));
        }
        CorrStructure::Exchangeable => {
            let alpha_raw = dep_params.first().copied().unwrap_or(0.0);
            let min_a = if ni > 1 {
                -1.0 / ((ni - 1) as f64) + 1e-6
            } else {
                -0.99
            };
            let a = alpha_raw.clamp(min_a, 0.99);
            let c0 = 1.0 / (1.0 - a);
            let c1 = a / ((1.0 - a) * (1.0 + ((ni as f64) - 1.0) * a));

            let mut sum_g = vec![0.0; p];
            let mut sum_gw = vec![0.0; p];
            let mut sum_rw = 0.0;
            for k in 0..ni {
                let gk = &g_data[k * p..(k + 1) * p];
                let wk = w_diag[k];
                let rwk = rw[k];
                sum_rw += rwk;
                for r in 0..p {
                    let gkr = gk[r];
                    sum_g[r] += gkr;
                    sum_gw[r] += wk * gkr;
                    score_i[r] += c0 * gkr * rwk;
                    let c0_wgr = c0 * wk * gkr;
                    let off = r * p;
                    for c in 0..p {
                        bread_i.data[off + c] += c0_wgr * gk[c];
                    }
                }
            }
            for r in 0..p {
                score_i[r] -= c1 * sum_g[r] * sum_rw;
                let c1_sr = c1 * sum_g[r];
                let off = r * p;
                for c in 0..p {
                    bread_i.data[off + c] -= c1_sr * sum_gw[c];
                }
            }
            return Ok((bread_i, score_i));
        }
        CorrStructure::Ar1 => {
            let unit_spaced = cl.times.windows(2).all(|w| (w[1] - w[0]).abs() == 1);
            if unit_spaced {
                let a = dep_params
                    .first()
                    .copied()
                    .unwrap_or(0.0)
                    .clamp(-0.98, 0.98);
                if ni == 1 {
                    let g0 = &g_data[0..p];
                    let w0 = w_diag[0];
                    let rw0 = rw[0];
                    for r in 0..p {
                        score_i[r] = g0[r] * rw0;
                        let off = r * p;
                        for c in 0..p {
                            bread_i.data[off + c] = w0 * g0[r] * g0[c];
                        }
                    }
                    return Ok((bread_i, score_i));
                }
                let s = 1.0 / (1.0 - a * a);
                let diag_end = s;
                let diag_mid = (1.0 + a * a) * s;
                let off_val = -a * s;

                for k in 0..ni {
                    let dk = if k == 0 || k + 1 == ni {
                        diag_end
                    } else {
                        diag_mid
                    };
                    let gk = &g_data[k * p..(k + 1) * p];
                    let mut rinv_rw_k = dk * rw[k];
                    if k > 0 {
                        rinv_rw_k += off_val * rw[k - 1];
                    }
                    if k + 1 < ni {
                        rinv_rw_k += off_val * rw[k + 1];
                    }
                    for r in 0..p {
                        score_i[r] += gk[r] * rinv_rw_k;
                    }
                    for c in 0..p {
                        let mut rinv_gw_kc = dk * w_diag[k] * gk[c];
                        if k > 0 {
                            rinv_gw_kc += off_val * w_diag[k - 1] * g_data[(k - 1) * p + c];
                        }
                        if k + 1 < ni {
                            rinv_gw_kc += off_val * w_diag[k + 1] * g_data[(k + 1) * p + c];
                        }
                        for r in 0..p {
                            bread_i.data[r * p + c] += gk[r] * rinv_gw_kc;
                        }
                    }
                }
                return Ok((bread_i, score_i));
            }
        }
        CorrStructure::MDependent(_) | CorrStructure::Unstructured => {}
    }

    // Dense fallback for MDependent, Unstructured, or non-unit-spaced AR(1)
    let r_i = build_cluster_working_corr(corr, cl, dep_params, global_r)?;
    let (r_inv, _) = spd_inv_and_logdet(&r_i)?;
    let mut rinv_rw = vec![0.0; ni];
    for (a, out_v) in rinv_rw.iter_mut().enumerate().take(ni) {
        let r_row = r_inv.row(a);
        let mut s_v = 0.0;
        for (b, &rb) in r_row.iter().enumerate().take(ni) {
            s_v += rb * rw[b];
        }
        *out_v = s_v;
    }
    for a in 0..ni {
        let ga = &g_data[a * p..(a + 1) * p];
        let val = rinv_rw[a];
        for r in 0..p {
            score_i[r] += ga[r] * val;
        }
        let r_row = r_inv.row(a);
        for c in 0..p {
            let mut rinv_gw_ac = 0.0;
            for b in 0..ni {
                rinv_gw_ac += r_row[b] * w_diag[b] * g_data[b * p + c];
            }
            for r in 0..p {
                bread_i.data[r * p + c] += ga[r] * rinv_gw_ac;
            }
        }
    }
    Ok((bread_i, score_i))
}

/// Core cluster-weighted GEE solver shared by [`fit_gee`] and [`fit_wgee`].
fn solve_gee_core(
    x: &Mat,
    y: &[f64],
    cluster_ids: &[i64],
    config: &GeeConfig,
    ipw_weights: Option<&[f64]>,
) -> Result<GeeResult> {
    let n = x.rows;
    let p = x.cols;
    if n == 0 || p == 0 {
        return Err(GenmodError::InvalidInput("empty design matrix".to_string()));
    }
    if y.len() != n || cluster_ids.len() != n {
        return Err(GenmodError::DimensionMismatch(
            "X, y, and cluster_ids must have identical row counts".to_string(),
        ));
    }
    let prior_w = match &config.weights {
        Some(w) => {
            if w.len() != n {
                return Err(GenmodError::DimensionMismatch("weights len".to_string()));
            }
            w.clone()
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
    if let Some(ipw) = ipw_weights {
        if ipw.len() != n {
            return Err(GenmodError::DimensionMismatch(
                "ipw_weights length mismatch".to_string(),
            ));
        }
        for (i, &wi) in ipw.iter().enumerate() {
            if !wi.is_finite() || wi <= 0.0 {
                return Err(GenmodError::InvalidInput(format!(
                    "ipw_weight[{i}] must be > 0, got {wi}"
                )));
            }
        }
    }

    let (clusters, t_max) = build_clusters(cluster_ids, config.time.as_deref())?;
    let link = resolve_link(&config.family, config.link)?;

    // Initialize with independence GLM (incorporating ipw_weights if present)
    let init_w: Vec<f64> = if let Some(ipw) = ipw_weights {
        (0..n).map(|i| prior_w[i] * ipw[i]).collect()
    } else {
        prior_w.clone()
    };

    let init_glm = fit_glm(
        x,
        y,
        &GlmConfig {
            family: config.family.clone(),
            link: config.link,
            dispersion: config.dispersion,
            weights: Some(init_w),
            offset: Some(offset.clone()),
            tol: 1e-10,
            max_iter: 100,
            ..Default::default()
        },
    )?;

    let mut beta = init_glm.beta;
    let nb_alpha = init_glm.nb_alpha.unwrap_or(0.0);
    let disp_method = config.dispersion.unwrap_or(DispersionMethod::Pearson);

    let mut eta = vec![0.0; n];
    let mut mu = vec![0.0; n];
    let mut pearson_r = vec![0.0; n];
    let mut prev_global_r: Option<Mat> = None;
    let mut converged = false;
    let mut iters = 0;

    let eval_mean_and_phi = |b_vec: &[f64],
                             eta_out: &mut [f64],
                             mu_out: &mut [f64],
                             pr_out: &mut [f64]|
     -> Result<f64> {
        let mut x2 = 0.0;
        let mut w_tot = 0.0;
        for i in 0..n {
            let e = dot(x.row(i), b_vec) + offset[i];
            let m = link_mu(link, e);
            if !m.is_finite() {
                return Err(GenmodError::NumericalFailure(
                    "non-finite mean in GEE".to_string(),
                ));
            }
            eta_out[i] = e;
            mu_out[i] = m;
            let v = variance_fn(&config.family, m, nb_alpha);
            let wi = prior_w[i] * ipw_weights.map_or(1.0, |w| w[i]);
            let r = (y[i] - m) / v.sqrt();
            pr_out[i] = r;
            x2 += wi * r * r;
            w_tot += wi;
        }
        let w_df = (w_tot * (n.saturating_sub(p).max(1) as f64) / (n as f64)).max(1e-12);
        let phi_val = match disp_method {
            DispersionMethod::Fixed(c) => c,
            DispersionMethod::Pearson | DispersionMethod::Mle => (x2 / w_df).max(1e-12),
            DispersionMethod::Deviance => {
                let dev: f64 = (0..n)
                    .map(|i| {
                        let wi = prior_w[i] * ipw_weights.map_or(1.0, |w| w[i]);
                        wi * crate::glm::unit_deviance(&config.family, y[i], mu_out[i], nb_alpha)
                    })
                    .sum();
                (dev / w_df).max(1e-12)
            }
        };
        Ok(phi_val)
    };

    for iter in 0..config.max_iter {
        iters = iter + 1;
        let phi = eval_mean_and_phi(&beta, &mut eta, &mut mu, &mut pearson_r)?;
        let (dep_params, est_r) =
            estimate_working_corr(config.corr, &clusters, &pearson_r, phi, p, t_max)?;
        let global_r = if let (Some(prev_r), true) = (&prev_global_r, iter >= 10) {
            if matches!(
                config.corr,
                CorrStructure::Unstructured | CorrStructure::MDependent(_)
            ) {
                let mut mixed = Mat::zeros(est_r.rows, est_r.cols);
                for i in 0..est_r.data.len() {
                    mixed.data[i] = 0.5 * prev_r.data[i] + 0.5 * est_r.data[i];
                }
                ensure_corr_pd(&mixed, 1e-4)?
            } else {
                est_r
            }
        } else {
            est_r
        };
        prev_global_r = Some(global_r.clone());

        let mut bread = Mat::zeros(p, p);
        let mut score = vec![0.0; p];

        for cl in &clusters {
            let (bread_i, score_i) = cluster_bread_and_score(
                x,
                y,
                &eta,
                &mu,
                &prior_w,
                ipw_weights,
                &config.family,
                link,
                nb_alpha,
                config.corr,
                cl,
                &dep_params,
                &global_r,
            )?;

            for r in 0..p {
                score[r] += score_i[r];
                for c in 0..p {
                    bread.add_assign(r, c, bread_i.get(r, c));
                }
            }
        }

        let delta = if ipw_weights.is_some() {
            lu_solve_vec(&bread, &score)?
        } else {
            spd_solve_vec(&bread, &score)?
        };

        let max_step = delta.iter().map(|d| d.abs()).fold(0.0_f64, f64::max);
        let mut step_scale = 1.0;
        let mut next_beta = beta.clone();
        for _ in 0..20 {
            let mut valid = true;
            for j in 0..p {
                next_beta[j] = beta[j] + step_scale * delta[j];
                if !next_beta[j].is_finite() {
                    valid = false;
                    break;
                }
            }
            if valid {
                // Verify all means stay in valid domain
                let mut ok_mu = true;
                for (i, &off_i) in offset.iter().enumerate() {
                    let e = dot(x.row(i), &next_beta) + off_i;
                    let m = link_mu(link, e);
                    if !m.is_finite() {
                        ok_mu = false;
                        break;
                    }
                }
                if ok_mu {
                    break;
                }
            }
            step_scale *= 0.5;
        }
        let rel_step = delta
            .iter()
            .zip(beta.iter())
            .map(|(d, b)| (step_scale * d).abs() / b.abs().max(1.0))
            .fold(0.0_f64, f64::max);
        beta = next_beta;
        if step_scale * max_step <= config.tol || rel_step <= config.tol {
            converged = true;
            break;
        }
    }

    // Finalize mean, phi, and working correlation at converged beta
    let phi = eval_mean_and_phi(&beta, &mut eta, &mut mu, &mut pearson_r)?;
    let (dep_params, global_r) =
        estimate_working_corr(config.corr, &clusters, &pearson_r, phi, p, t_max)?;

    // Compute all 5 covariance matrices: Model, LZ Sandwich, Mancl-DeRouen, Kauermann-Carroll, Fay-Graubard.
    // Uses exact O(p^3) Woodbury (MD) and spectral (KC) identities when cluster weights are uniform
    // (or ni > 64), and dense n_i x n_i fallback only for small clusters with varying IPW weights.
    let mut bread = Mat::zeros(p, p);
    struct DenseWgeeCluster {
        d_mat: Mat,
        v_inv: Mat,
        v_inv_half: Mat,
        v_half: Mat,
        w_diag: Vec<f64>,
        raw_e_vec: Vec<f64>,
    }
    struct ClusterTerm {
        score_i: Vec<f64>,
        bread_i: Mat,
        dense_wgee: Option<DenseWgeeCluster>,
    }
    let mut terms = Vec::with_capacity(clusters.len());

    for cl in &clusters {
        let ni = cl.obs_indices.len();
        let w0 = prior_w[cl.obs_indices[0]] * ipw_weights.map_or(1.0, |w| w[cl.obs_indices[0]]);
        let uniform_w = cl.obs_indices.iter().all(|&idx| {
            let wi = prior_w[idx] * ipw_weights.map_or(1.0, |w| w[idx]);
            (wi - w0).abs() <= 1e-12 * w0.abs().max(1.0)
        });

        let (bread_i, score_i) = cluster_bread_and_score(
            x,
            y,
            &eta,
            &mu,
            &prior_w,
            ipw_weights,
            &config.family,
            link,
            nb_alpha,
            config.corr,
            cl,
            &dep_params,
            &global_r,
        )?;

        for r in 0..p {
            for c in 0..p {
                bread.add_assign(r, c, bread_i.get(r, c));
            }
        }

        let dense_wgee = if !uniform_w && ni <= 64 {
            let r_i = build_cluster_working_corr(config.corr, cl, &dep_params, &global_r)?;
            let (r_inv, _) = spd_inv_and_logdet(&r_i)?;
            let mut d_mat = Mat::zeros(ni, p);
            let mut a_inv_sqrt = vec![0.0; ni];
            let mut w_diag = vec![0.0; ni];
            let mut raw_e_vec = vec![0.0; ni];
            for (a, &idx) in cl.obs_indices.iter().enumerate() {
                let dmu = link_dmu_deta(link, eta[idx], mu[idx]);
                let v = variance_fn(&config.family, mu[idx], nb_alpha);
                a_inv_sqrt[a] = 1.0 / v.sqrt();
                w_diag[a] = prior_w[idx] * ipw_weights.map_or(1.0, |w| w[idx]);
                raw_e_vec[a] = y[idx] - mu[idx];
                let row = x.row(idx);
                for (j, &xj) in row.iter().enumerate() {
                    d_mat.set(a, j, dmu * xj);
                }
            }
            let mut v_inv = Mat::zeros(ni, ni);
            for a in 0..ni {
                for b in 0..ni {
                    v_inv.set(a, b, a_inv_sqrt[a] * r_inv.get(a, b) * a_inv_sqrt[b]);
                }
            }
            let v_inv_half = symmetric_power(&v_inv, 0.5, 1e-12)?;
            let v_half = symmetric_power(&v_inv, -0.5, 1e-12)?;
            Some(DenseWgeeCluster {
                d_mat,
                v_inv,
                v_inv_half,
                v_half,
                w_diag,
                raw_e_vec,
            })
        } else {
            None
        };

        terms.push(ClusterTerm {
            score_i,
            bread_i,
            dense_wgee,
        });
    }

    let bread_inv = lu_inv(&bread)?;
    let mut bread_sym = Mat::zeros(p, p);
    for r in 0..p {
        for c in 0..p {
            bread_sym.set(r, c, 0.5 * (bread.get(r, c) + bread.get(c, r)));
        }
    }
    let bread_half = symmetric_power(&bread_sym, 0.5, 1e-12)?;
    let bread_inv_half = symmetric_power(&bread_sym, -0.5, 1e-12)?;

    let mut cov_model = Mat::zeros(p, p);
    for i in 0..(p * p) {
        cov_model.data[i] = phi * bread_inv.data[i];
    }

    let mut meat_lz = Mat::zeros(p, p);
    let mut meat_md = Mat::zeros(p, p);
    let mut meat_kc = Mat::zeros(p, p);
    let mut meat_fg = Mat::zeros(p, p);
    let fg_bound = config.fay_graubard_bound.clamp(0.05, 0.99);

    for t in &terms {
        // 1. Liang-Zeger
        for r in 0..p {
            for c in 0..p {
                meat_lz.add_assign(r, c, t.score_i[r] * t.score_i[c]);
            }
        }

        if let Some(dw) = &t.dense_wgee {
            let d_mat = &dw.d_mat;
            let v_inv = &dw.v_inv;
            let v_inv_half = &dw.v_inv_half;
            let v_half = &dw.v_half;
            let w_diag = &dw.w_diag;
            let raw_e_vec = &dw.raw_e_vec;
            let ni = d_mat.rows;
            let mut v_inv_w = Mat::zeros(ni, ni);
            for a in 0..ni {
                for (b, &wb) in w_diag.iter().enumerate().take(ni) {
                    v_inv_w.set(a, b, v_inv.get(a, b) * wb);
                }
            }
            let dt_vinv_w = d_mat.transpose().mul_mat(&v_inv_w)?;
            let d_binv_dt = d_mat.mul_mat(&bread_inv)?.mul_mat(&d_mat.transpose())?;
            let h_ii = d_binv_dt.mul_mat(&v_inv_w)?;
            let mut i_minus_h = Mat::identity(ni);
            for a in 0..ni {
                for b in 0..ni {
                    i_minus_h.add_assign(a, b, -h_ii.get(a, b));
                }
            }

            let e_md = match lu_solve_vec(&i_minus_h, raw_e_vec) {
                Ok(v) => v,
                Err(_) => {
                    let mut reg = i_minus_h.clone();
                    for a in 0..ni {
                        reg.add_assign(a, a, 1e-6);
                    }
                    lu_solve_vec(&reg, raw_e_vec)?
                }
            };
            let u_md = dt_vinv_w.mul_vec(&e_md)?;
            for r in 0..p {
                for c in 0..p {
                    meat_md.add_assign(r, c, u_md[r] * u_md[c]);
                }
            }

            let vh_dbdt_vh = v_inv_half.mul_mat(&d_binv_dt)?.mul_mat(v_inv_half)?;
            let mut tilde_h_sym = Mat::zeros(ni, ni);
            for a in 0..ni {
                for b in 0..ni {
                    let sym =
                        0.5 * (vh_dbdt_vh.get(a, b) * w_diag[b] + w_diag[a] * vh_dbdt_vh.get(a, b));
                    tilde_h_sym.set(a, b, sym);
                }
            }
            let mut i_minus_th = Mat::identity(ni);
            for a in 0..ni {
                for b in 0..ni {
                    i_minus_th.add_assign(a, b, -tilde_h_sym.get(a, b));
                }
            }
            let inv_half = symmetric_power(&i_minus_th, -0.5, 1e-6)?;
            let r_std = v_inv_half.mul_vec(raw_e_vec)?;
            let r_kc = inv_half.mul_vec(&r_std)?;
            let e_kc = v_half.mul_vec(&r_kc)?;
            let u_kc = dt_vinv_w.mul_vec(&e_kc)?;
            for r in 0..p {
                for c in 0..p {
                    meat_kc.add_assign(r, c, u_kc[r] * u_kc[c]);
                }
            }
        } else {
            // 2. Exact O(p^3) Woodbury Mancl-DeRouen identity:
            // D_i^T V_i^-1 W_i (I - H_ii)^-1 e_i = B * (B - B_i)^-1 * score_i
            let mut b_minus_bi = bread.clone();
            for k in 0..(p * p) {
                b_minus_bi.data[k] -= t.bread_i.data[k];
            }
            let tmp_md = match lu_solve_vec(&b_minus_bi, &t.score_i) {
                Ok(v) => v,
                Err(_) => {
                    let mut reg = b_minus_bi;
                    for a in 0..p {
                        reg.add_assign(a, a, 1e-6 * bread.get(a, a).abs().max(1.0));
                    }
                    lu_solve_vec(&reg, &t.score_i)?
                }
            };
            let u_md = bread.mul_vec(&tmp_md)?;
            for r in 0..p {
                for c in 0..p {
                    meat_md.add_assign(r, c, u_md[r] * u_md[c]);
                }
            }

            // 3. Exact O(p^3) spectral Kauermann-Carroll identity:
            // u_kc = B^(1/2) * (I_p - B^(-1/2) B_i B^(-1/2))^(-1/2) * B^(-1/2) * score_i
            let q_i_sym = bread_inv_half
                .mul_mat(&t.bread_i)?
                .mul_mat(&bread_inv_half)?;
            let mut i_minus_q = Mat::identity(p);
            for k in 0..(p * p) {
                i_minus_q.data[k] -= q_i_sym.data[k];
            }
            let inv_half = symmetric_power(&i_minus_q, -0.5, 1e-6)?;
            let z = bread_inv_half.mul_vec(&t.score_i)?;
            let z_adj = inv_half.mul_vec(&z)?;
            let u_kc = bread_half.mul_vec(&z_adj)?;
            for r in 0..p {
                for c in 0..p {
                    meat_kc.add_assign(r, c, u_kc[r] * u_kc[c]);
                }
            }
        }

        // 4. Fay-Graubard: F_i = diag((1 - min(b, [Q_i]_jj))^(-1/2)), Q_i = bread_i * bread_inv
        let q_i = t.bread_i.mul_mat(&bread_inv)?;
        let mut u_fg = vec![0.0; p];
        for (j, u_j) in u_fg.iter_mut().enumerate() {
            let h_jj = q_i.get(j, j).max(0.0).min(fg_bound);
            let f_jj = 1.0 / (1.0 - h_jj).sqrt();
            *u_j = f_jj * t.score_i[j];
        }
        for r in 0..p {
            for c in 0..p {
                meat_fg.add_assign(r, c, u_fg[r] * u_fg[c]);
            }
        }
    }

    let bread_inv_t = bread_inv.transpose();
    let cov_sandwich = bread_inv.mul_mat(&meat_lz)?.mul_mat(&bread_inv_t)?;
    let cov_mancl_derouen = bread_inv.mul_mat(&meat_md)?.mul_mat(&bread_inv_t)?;
    let cov_kauermann_carroll = bread_inv.mul_mat(&meat_kc)?.mul_mat(&bread_inv_t)?;
    let cov_fay_graubard = bread_inv.mul_mat(&meat_fg)?.mul_mat(&bread_inv_t)?;

    let diag_se = |m: &Mat| -> Vec<f64> { (0..p).map(|j| m.get(j, j).max(0.0).sqrt()).collect() };
    let se_model = diag_se(&cov_model);
    let se_sandwich = diag_se(&cov_sandwich);
    let se_mancl_derouen = diag_se(&cov_mancl_derouen);
    let se_kauermann_carroll = diag_se(&cov_kauermann_carroll);
    let se_fay_graubard = diag_se(&cov_fay_graubard);

    let z_stats: Vec<f64> = beta
        .iter()
        .zip(se_sandwich.iter())
        .map(|(b, se)| if *se > 0.0 { b / se } else { 0.0 })
        .collect();
    let p_values: Vec<f64> = z_stats.iter().map(|&z| two_sided_norm_p(z)).collect();

    // Pan (2001) QIC & QICu
    let mut q_indep = 0.0;
    let mut omega_i = Mat::zeros(p, p);
    for i in 0..n {
        let wi = prior_w[i] * ipw_weights.map_or(1.0, |w| w[i]);
        q_indep += wi * quasi_likelihood_obs(&config.family, y[i], mu[i], nb_alpha) / phi;
        let dmu = link_dmu_deta(link, eta[i], mu[i]);
        let v = variance_fn(&config.family, mu[i], nb_alpha);
        let w_i_ind = wi * (dmu * dmu) / (phi * v);
        let row = x.row(i);
        for a in 0..p {
            for b in a..p {
                omega_i.add_assign(a, b, w_i_ind * row[a] * row[b]);
            }
        }
    }
    for a in 0..p {
        for b in (a + 1)..p {
            omega_i.set(b, a, omega_i.get(a, b));
        }
    }
    let omega_v = omega_i.mul_mat(&cov_sandwich)?;
    let trace_ov: f64 = (0..p).map(|j| omega_v.get(j, j)).sum();
    let qic = -2.0 * q_indep + 2.0 * trace_ov;
    let qicu = -2.0 * q_indep + 2.0 * (p as f64);

    Ok(GeeResult {
        beta,
        se_model,
        se_sandwich,
        se_mancl_derouen,
        se_kauermann_carroll,
        se_fay_graubard,
        z_stats,
        p_values,
        cov_model,
        cov_sandwich,
        cov_mancl_derouen,
        cov_kauermann_carroll,
        cov_fay_graubard,
        dep_params,
        working_corr: global_r,
        dispersion: phi,
        qic,
        qicu,
        quasi_likelihood: q_indep,
        eta,
        mu,
        n_clusters: clusters.len(),
        n_obs: n,
        iterations: iters,
        converged,
    })
}

/// Fits a longitudinal Generalized Estimating Equations (GEE) model (`PROC GENMOD REPEATED`).
pub fn fit_gee(x: &Mat, y: &[f64], cluster_ids: &[i64], config: &GeeConfig) -> Result<GeeResult> {
    solve_gee_core(x, y, cluster_ids, config, None)
}

/// Dropout weight specification for [`fit_wgee`].
#[derive(Debug, Clone)]
pub enum WgeeWeights {
    /// Precomputed inverse-probability weights `w_it > 0` for the observed rows.
    Direct(Vec<f64>),
    /// Fit a pooled logistic dropout model internally on longitudinal rows (including dropout visits).
    ///
    /// - `observed`: `true` if `y[i]` is observed, `false` if missing/dropped out.
    /// - `dropout_x`: design matrix (`N x q`) predicting `P(dropout at t | observed at t-1, history)`.
    /// - `time`: ordered visit/wave index per row.
    /// - `stabilized`: whether to compute stabilized IPW `P_marg(R_it = 1 | t) / P(R_it = 1 | history)`.
    Propensity {
        /// Observation indicator `R_it` (`true` = observed).
        observed: Vec<bool>,
        /// Design matrix (`N x q`) for dropout probability `P(R_it = 0 | R_{i,t-1}=1, H_it)`.
        dropout_x: Mat,
        /// Visit / wave index `t` for each row.
        time: Vec<i64>,
        /// Whether to use stabilized IPW weights.
        stabilized: bool,
    },
}

/// Output of [`fit_wgee`].
#[derive(Debug, Clone)]
pub struct WgeeResult {
    /// Underlying weighted GEE fit on the observed rows.
    pub gee: GeeResult,
    /// Inverse-probability weights used for the observed rows.
    pub ipw_weights: Vec<f64>,
    /// Fitted logistic dropout propensity coefficients (if `Propensity` mode was used).
    pub dropout_gamma: Option<Vec<f64>>,
    /// Number of observed rows included in the weighted GEE fit.
    pub n_observed: usize,
    /// Total rows including missing visits (equals `n_observed` in `Direct` mode).
    pub n_total: usize,
}

/// Fits an Inverse-Probability-Weighted GEE (`WGEE`) model for MAR missingness
/// (Robins, Rotnitzky & Zhao 1995; Preisser, Lohman & Qaqish 2002).
pub fn fit_wgee(
    x: &Mat,
    y: &[f64],
    cluster_ids: &[i64],
    weights_spec: &WgeeWeights,
    config: &GeeConfig,
) -> Result<WgeeResult> {
    let n = x.rows;
    if y.len() != n || cluster_ids.len() != n {
        return Err(GenmodError::DimensionMismatch(
            "WGEE input row count mismatch".to_string(),
        ));
    }

    match weights_spec {
        WgeeWeights::Direct(w) => {
            if w.len() != n {
                return Err(GenmodError::DimensionMismatch(
                    "WGEE direct weights length mismatch".to_string(),
                ));
            }
            let gee = solve_gee_core(x, y, cluster_ids, config, Some(w))?;
            Ok(WgeeResult {
                gee,
                ipw_weights: w.clone(),
                dropout_gamma: None,
                n_observed: n,
                n_total: n,
            })
        }
        WgeeWeights::Propensity {
            observed,
            dropout_x,
            time,
            stabilized,
        } => {
            if observed.len() != n || dropout_x.rows != n || time.len() != n {
                return Err(GenmodError::DimensionMismatch(
                    "WGEE propensity input length mismatch".to_string(),
                ));
            }
            // Group rows by cluster sorted by time
            let mut groups: BTreeMap<i64, Vec<usize>> = BTreeMap::new();
            for (i, &cid) in cluster_ids.iter().enumerate() {
                groups.entry(cid).or_default().push(i);
            }
            for idxs in groups.values_mut() {
                idxs.sort_by_key(|&i| time[i]);
            }

            // Collect at-risk transition rows (excluding baseline first visit where R_0 == 1)
            let q = dropout_x.cols;
            let mut trans_rows = Vec::new();
            let mut drop_y = Vec::new();
            let mut time_obs_cnt: BTreeMap<i64, (usize, usize)> = BTreeMap::new();

            for idxs in groups.values() {
                for (pos, &row_idx) in idxs.iter().enumerate() {
                    let entry = time_obs_cnt.entry(time[row_idx]).or_insert((0, 0));
                    entry.1 += 1;
                    if observed[row_idx] {
                        entry.0 += 1;
                    }
                    if pos == 0 {
                        continue;
                    }
                    let prev_obs = observed[idxs[pos - 1]];
                    if prev_obs {
                        trans_rows.push(row_idx);
                        drop_y.push(if observed[row_idx] { 0.0 } else { 1.0 });
                    }
                }
            }

            if trans_rows.is_empty() {
                return Err(GenmodError::InvalidInput(
                    "no transition rows available for WGEE dropout propensity model".to_string(),
                ));
            }

            let mut x_drop = Mat::zeros(trans_rows.len(), q);
            for (r, &orig_idx) in trans_rows.iter().enumerate() {
                for c in 0..q {
                    x_drop.set(r, c, dropout_x.get(orig_idx, c));
                }
            }
            let drop_fit = fit_glm(
                &x_drop,
                &drop_y,
                &GlmConfig {
                    family: Family::Binomial { trials: None },
                    link: Link::Logit,
                    ..Default::default()
                },
            )?;
            let gamma = drop_fit.beta;

            // Compute cumulative observation probability and IPW for each observed row
            let mut obs_indices = Vec::new();
            let mut obs_ipw = Vec::new();
            for idxs in groups.values() {
                let mut surv_prob = 1.0;
                for (pos, &row_idx) in idxs.iter().enumerate() {
                    if pos > 0 {
                        let p_drop = expit(dot(dropout_x.row(row_idx), &gamma)).clamp(1e-6, 0.999);
                        surv_prob = (surv_prob * (1.0 - p_drop)).max(1e-4);
                    }
                    if observed[row_idx] {
                        let num = if *stabilized {
                            let (o_cnt, tot_cnt) = time_obs_cnt[&time[row_idx]];
                            (o_cnt as f64) / (tot_cnt.max(1) as f64)
                        } else {
                            1.0
                        };
                        obs_indices.push(row_idx);
                        obs_ipw.push(num / surv_prob);
                    } else {
                        break; // Monotone dropout
                    }
                }
            }

            if obs_indices.is_empty() {
                return Err(GenmodError::InvalidInput(
                    "no observed rows in WGEE".to_string(),
                ));
            }

            // Preserve original relative row ordering for observed subset
            let mut order_pairs: Vec<(usize, f64)> = obs_indices.into_iter().zip(obs_ipw).collect();
            order_pairs.sort_by_key(|&(idx, _)| idx);

            let m_obs = order_pairs.len();
            let mut x_obs = Mat::zeros(m_obs, x.cols);
            let mut y_obs = Vec::with_capacity(m_obs);
            let mut cid_obs = Vec::with_capacity(m_obs);
            let mut ipw_vec = Vec::with_capacity(m_obs);
            let mut w_obs = Vec::with_capacity(m_obs);
            let mut off_obs = Vec::with_capacity(m_obs);
            let mut time_obs = Vec::with_capacity(m_obs);

            for (r, &(orig_idx, ipw_val)) in order_pairs.iter().enumerate() {
                for c in 0..x.cols {
                    x_obs.set(r, c, x.get(orig_idx, c));
                }
                y_obs.push(y[orig_idx]);
                cid_obs.push(cluster_ids[orig_idx]);
                ipw_vec.push(ipw_val);
                if let Some(w) = &config.weights {
                    w_obs.push(w[orig_idx]);
                }
                if let Some(o) = &config.offset {
                    off_obs.push(o[orig_idx]);
                }
                time_obs.push(time[orig_idx]);
            }

            let mut obs_cfg = config.clone();
            if config.weights.is_some() {
                obs_cfg.weights = Some(w_obs);
            }
            if config.offset.is_some() {
                obs_cfg.offset = Some(off_obs);
            }
            obs_cfg.time = Some(time_obs);

            let gee = solve_gee_core(&x_obs, &y_obs, &cid_obs, &obs_cfg, Some(&ipw_vec))?;
            Ok(WgeeResult {
                gee,
                ipw_weights: ipw_vec,
                dropout_gamma: Some(gamma),
                n_observed: m_obs,
                n_total: n,
            })
        }
    }
}

/// Configuration for [`fit_alr`] (Carey-Zeger-Diggle 1993 Alternating Logistic Regressions).
#[derive(Debug, Clone)]
pub struct AlrConfig {
    /// Optional offset for marginal mean logit model.
    pub offset: Option<Vec<f64>>,
    /// Convergence tolerance.
    pub tol: f64,
    /// Maximum alternating iterations.
    pub max_iter: usize,
}

impl Default for AlrConfig {
    fn default() -> Self {
        Self {
            offset: None,
            tol: 1e-9,
            max_iter: 100,
        }
    }
}

/// Fitted Carey-Zeger-Diggle (1993) Alternating Logistic Regressions (`ALR`) result.
#[derive(Debug, Clone)]
pub struct AlrResult {
    /// Marginal mean logit parameters `beta`.
    pub beta: Vec<f64>,
    /// Empirical sandwich standard errors for `beta`.
    pub se_beta: Vec<f64>,
    /// Pairwise log-odds ratio parameters `alpha` (`log OR(Y_ij, Y_ik) = z_ijk^T * alpha`).
    pub alpha: Vec<f64>,
    /// Empirical sandwich standard errors for `alpha`.
    pub se_alpha: Vec<f64>,
    /// Common pairwise odds ratio `exp(alpha[0])` when exchangeable.
    pub odds_ratio_0: f64,
    /// Joint sandwich covariance over `[beta, alpha]`.
    pub cov_joint: Mat,
    /// Fitted marginal probabilities `mu_i`.
    pub mu: Vec<f64>,
    /// Number of clusters.
    pub n_clusters: usize,
    /// Number of observations.
    pub n_obs: usize,
    /// Number of alternating iterations.
    pub iterations: usize,
    /// Whether convergence was achieved.
    pub converged: bool,
}

/// Solves joint probability `pi = P(Y_j = 1, Y_k = 1)` given marginal `mu_j, mu_k` and odds ratio `or_val = exp(psi)`.
#[inline]
fn alr_joint_prob(mu_j: f64, mu_k: f64, psi: f64) -> f64 {
    if psi.abs() < 1e-12 {
        return mu_j * mu_k;
    }
    let or_val = psi.clamp(-20.0, 20.0).exp();
    let a = or_val - 1.0;
    // Exact Carey-Zeger-Diggle (1993) quadratic for pairwise joint probability:
    // (OR - 1)*pi^2 - [1 + (OR - 1)*(mu_j + mu_k)]*pi + OR*mu_j*mu_k = 0
    let s = 1.0 + a * (mu_j + mu_k);
    let disc = (s * s - 4.0 * a * or_val * mu_j * mu_k).max(0.0).sqrt();
    let pi = (s - disc) / (2.0 * a);
    let lo = (mu_j + mu_k - 1.0).max(0.0) + 1e-15;
    let hi = mu_j.min(mu_k) - 1e-15;
    if lo < hi {
        pi.clamp(lo, hi)
    } else {
        (mu_j * mu_k).clamp(1e-15, 1.0 - 1e-15)
    }
}

/// Fits Carey-Zeger-Diggle (1993) Alternating Logistic Regressions (`ALR`) for clustered binary data.
///
/// If `pair_design` is `None`, fits a common exchangeable pairwise log-odds ratio (`Z_ijk = [1.0]`).
/// If `pair_design` is `Some(z_fn)`, `z_fn(cluster_id, obs_j, obs_k)` returns the `q`-vector `z_ijk`
/// for each within-cluster pair `(j < k)`.
pub fn fit_alr<F>(
    x: &Mat,
    y: &[f64],
    cluster_ids: &[i64],
    config: &AlrConfig,
    pair_design: Option<F>,
) -> Result<AlrResult>
where
    F: Fn(i64, usize, usize) -> Vec<f64>,
{
    let n = x.rows;
    let p = x.cols;
    if n == 0 || p == 0 {
        return Err(GenmodError::InvalidInput("empty design matrix".to_string()));
    }
    if y.len() != n || cluster_ids.len() != n {
        return Err(GenmodError::DimensionMismatch(
            "ALR input row count mismatch".to_string(),
        ));
    }
    for (i, &yi) in y.iter().enumerate() {
        if !yi.is_finite() || ((yi - 0.0).abs() > 1e-12 && (yi - 1.0).abs() > 1e-12) {
            return Err(GenmodError::InvalidInput(format!(
                "ALR requires binary y in {{0, 1}}, got y[{i}]={yi}"
            )));
        }
    }
    let offset = match &config.offset {
        Some(o) => {
            if o.len() != n {
                return Err(GenmodError::DimensionMismatch("offset len".to_string()));
            }
            o.clone()
        }
        None => vec![0.0; n],
    };

    let (clusters, _) = build_clusters(cluster_ids, None)?;

    // Precompute pair design vectors within each cluster
    struct ClusterPairs {
        pairs: Vec<(usize, usize, Vec<f64>)>, // (local_j, local_k, z_jk)
    }
    let mut cl_pairs = Vec::with_capacity(clusters.len());
    let mut q_opt: Option<usize> = None;
    for cl in &clusters {
        let ni = cl.obs_indices.len();
        let cid = cluster_ids[cl.obs_indices[0]];
        let mut pairs = Vec::new();
        for a in 0..ni {
            for b in (a + 1)..ni {
                let z = match &pair_design {
                    Some(f) => f(cid, cl.obs_indices[a], cl.obs_indices[b]),
                    None => vec![1.0],
                };
                if let Some(q) = q_opt {
                    if z.len() != q {
                        return Err(GenmodError::DimensionMismatch(
                            "inconsistent pair design vector length".to_string(),
                        ));
                    }
                } else {
                    q_opt = Some(z.len());
                }
                pairs.push((a, b, z));
            }
        }
        cl_pairs.push(ClusterPairs { pairs });
    }
    let q = q_opt.ok_or_else(|| {
        GenmodError::InvalidInput("ALR requires at least one cluster of size >= 2".to_string())
    })?;

    // Initialize beta with logistic GLM
    let init = fit_glm(
        x,
        y,
        &GlmConfig {
            family: Family::Binomial { trials: None },
            link: Link::Logit,
            offset: Some(offset.clone()),
            ..Default::default()
        },
    )?;
    let mut beta = init.beta;
    let mut alpha = vec![0.0; q];
    let mut mu = init.mu;
    let mut iters = 0;
    let mut converged = false;

    for iter in 0..config.max_iter {
        iters = iter + 1;
        for i in 0..n {
            mu[i] = expit(dot(x.row(i), &beta) + offset[i]).clamp(1e-12, 1.0 - 1e-12);
        }

        // Step A: Update beta via GEE1 with ALR pairwise covariance V_i
        let mut bread_b = Mat::zeros(p, p);
        let mut score_b = vec![0.0; p];
        for (cl_idx, cl) in clusters.iter().enumerate() {
            let ni = cl.obs_indices.len();
            let mut v_i = Mat::zeros(ni, ni);
            for (a, &ia) in cl.obs_indices.iter().enumerate() {
                v_i.set(a, a, (mu[ia] * (1.0 - mu[ia])).max(1e-12));
            }
            for &(a, b, ref z_ab) in &cl_pairs[cl_idx].pairs {
                let ia = cl.obs_indices[a];
                let ib = cl.obs_indices[b];
                let psi = dot(z_ab, &alpha);
                let pi_ab = alr_joint_prob(mu[ia], mu[ib], psi);
                let cov_ab = pi_ab - mu[ia] * mu[ib];
                v_i.set(a, b, cov_ab);
                v_i.set(b, a, cov_ab);
            }
            // Regularize V_i slightly if near-singular
            let v_inv = match spd_inv_and_logdet(&v_i) {
                Ok((inv, _)) => inv,
                Err(_) => {
                    let mut v_reg = v_i.clone();
                    for a in 0..ni {
                        v_reg.add_assign(a, a, 1e-6);
                    }
                    lu_inv(&v_reg)?
                }
            };
            let mut d_i = Mat::zeros(ni, p);
            let mut e_i = vec![0.0; ni];
            for (a, &ia) in cl.obs_indices.iter().enumerate() {
                let w = mu[ia] * (1.0 - mu[ia]);
                e_i[a] = y[ia] - mu[ia];
                let row = x.row(ia);
                for (j, &xj) in row.iter().enumerate() {
                    d_i.set(a, j, w * xj);
                }
            }
            let dt_vinv = d_i.transpose().mul_mat(&v_inv)?;
            let b_i = dt_vinv.mul_mat(&d_i)?;
            let s_i = dt_vinv.mul_vec(&e_i)?;
            for r in 0..p {
                score_b[r] += s_i[r];
                for c in 0..p {
                    bread_b.add_assign(r, c, b_i.get(r, c));
                }
            }
        }
        let delta_b = spd_solve_vec(&bread_b, &score_b)?;
        for j in 0..p {
            beta[j] += delta_b[j];
        }
        for i in 0..n {
            mu[i] = expit(dot(x.row(i), &beta) + offset[i]).clamp(1e-12, 1.0 - 1e-12);
        }

        // Step B: Update alpha via Carey-Zeger-Diggle (1993, Biometrika 80:517-526)
        // exact conditional logistic score with implicit derivative d(pi_ijk)/d(psi).
        let mut h_a = Mat::zeros(q, q);
        let mut s_a = vec![0.0; q];
        for (cl_idx, cl) in clusters.iter().enumerate() {
            for &(a, b, ref z_ab) in &cl_pairs[cl_idx].pairs {
                let ia = cl.obs_indices[a];
                let ib = cl.obs_indices[b];
                let psi = dot(z_ab, &alpha);
                let pi_ab = alr_joint_prob(mu[ia], mu[ib], psi);
                let t1 = pi_ab.max(1e-15);
                let t2 = (1.0 - mu[ia] - mu[ib] + pi_ab).max(1e-15);
                let t3 = (mu[ia] - pi_ab).max(1e-15);
                let t4 = (mu[ib] - pi_ab).max(1e-15);
                let dpi_dpsi = 1.0 / (1.0 / t1 + 1.0 / t2 + 1.0 / t3 + 1.0 / t4);

                let xi_ab = if y[ib] > 0.5 {
                    (pi_ab / mu[ib]).clamp(1e-12, 1.0 - 1e-12)
                } else {
                    ((mu[ia] - pi_ab) / (1.0 - mu[ib])).clamp(1e-12, 1.0 - 1e-12)
                };
                let dxi_ab_dpsi = if y[ib] > 0.5 {
                    dpi_dpsi / mu[ib]
                } else {
                    -dpi_dpsi / (1.0 - mu[ib])
                };
                let w_ab = 1.0 / (xi_ab * (1.0 - xi_ab)).max(1e-12);
                let contrib = dxi_ab_dpsi * w_ab * (y[ia] - xi_ab);
                let info_ab = dxi_ab_dpsi * dxi_ab_dpsi * w_ab;

                for u in 0..q {
                    s_a[u] += z_ab[u] * contrib;
                    for v in 0..q {
                        h_a.add_assign(u, v, z_ab[u] * z_ab[v] * info_ab);
                    }
                }
            }
        }

        let delta_a = spd_solve_vec(&h_a, &s_a)?;
        for u in 0..q {
            alpha[u] = (alpha[u] + delta_a[u]).clamp(-10.0, 10.0);
        }

        let max_db = delta_b.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        let max_da = delta_a.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        if max_db <= config.tol && max_da <= config.tol {
            converged = true;
            break;
        }
    }

    // Joint sandwich covariance for (beta, alpha) (Carey-Zeger-Diggle 1993 eq 6)
    let dim = p + q;
    let mut bread_joint = Mat::zeros(dim, dim);
    let mut meat_joint = Mat::zeros(dim, dim);
    for i in 0..n {
        mu[i] = expit(dot(x.row(i), &beta) + offset[i]).clamp(1e-12, 1.0 - 1e-12);
    }

    for (cl_idx, cl) in clusters.iter().enumerate() {
        let ni = cl.obs_indices.len();
        let mut v_i = Mat::zeros(ni, ni);
        for (a, &ia) in cl.obs_indices.iter().enumerate() {
            v_i.set(a, a, (mu[ia] * (1.0 - mu[ia])).max(1e-12));
        }
        for &(a, b, ref z_ab) in &cl_pairs[cl_idx].pairs {
            let ia = cl.obs_indices[a];
            let ib = cl.obs_indices[b];
            let pi_ab = alr_joint_prob(mu[ia], mu[ib], dot(z_ab, &alpha));
            let cov_ab = pi_ab - mu[ia] * mu[ib];
            v_i.set(a, b, cov_ab);
            v_i.set(b, a, cov_ab);
        }
        let v_inv = match spd_inv_and_logdet(&v_i) {
            Ok((inv, _)) => inv,
            Err(_) => {
                let mut v_reg = v_i.clone();
                for a in 0..ni {
                    v_reg.add_assign(a, a, 1e-6);
                }
                lu_inv(&v_reg)?
            }
        };
        let mut d_i = Mat::zeros(ni, p);
        let mut e_i = vec![0.0; ni];
        for (a, &ia) in cl.obs_indices.iter().enumerate() {
            e_i[a] = y[ia] - mu[ia];
            let w = mu[ia] * (1.0 - mu[ia]);
            let row = x.row(ia);
            for (j, &xj) in row.iter().enumerate() {
                d_i.set(a, j, w * xj);
            }
        }
        let dt_vinv = d_i.transpose().mul_mat(&v_inv)?;
        let bb_i = dt_vinv.mul_mat(&d_i)?;
        let u_b = dt_vinv.mul_vec(&e_i)?;

        let mut u_a = vec![0.0; q];
        let mut aa_i = Mat::zeros(q, q);
        let mut ab_i = Mat::zeros(q, p);

        for &(a, b, ref z_ab) in &cl_pairs[cl_idx].pairs {
            let ia = cl.obs_indices[a];
            let ib = cl.obs_indices[b];
            let psi = dot(z_ab, &alpha);
            let pi_ab = alr_joint_prob(mu[ia], mu[ib], psi);
            let t1 = pi_ab.max(1e-15);
            let t2 = (1.0 - mu[ia] - mu[ib] + pi_ab).max(1e-15);
            let t3 = (mu[ia] - pi_ab).max(1e-15);
            let t4 = (mu[ib] - pi_ab).max(1e-15);
            let inv_sum = 1.0 / t1 + 1.0 / t2 + 1.0 / t3 + 1.0 / t4;
            let dpi_dpsi = 1.0 / inv_sum;

            let xi_ab = if y[ib] > 0.5 {
                (pi_ab / mu[ib]).clamp(1e-12, 1.0 - 1e-12)
            } else {
                ((mu[ia] - pi_ab) / (1.0 - mu[ib])).clamp(1e-12, 1.0 - 1e-12)
            };
            let dxi_dpsi = if y[ib] > 0.5 {
                dpi_dpsi / mu[ib]
            } else {
                -dpi_dpsi / (1.0 - mu[ib])
            };
            let w_ab = 1.0 / (xi_ab * (1.0 - xi_ab)).max(1e-12);
            let u_pair = dxi_dpsi * w_ab * (y[ia] - xi_ab);
            let info_pair = dxi_dpsi * dxi_dpsi * w_ab;

            // Partial derivative of xi_ab wrt beta: d(xi_ab)/d(eta_a) and d(xi_ab)/d(eta_b)
            // From log OR = psi:
            // d(pi)/d(mu_a) = (1/t2 + 1/t3) * dpi_dpsi
            // d(pi)/d(mu_b) = (1/t2 + 1/t4) * dpi_dpsi
            let dpi_dmu_a = (1.0 / t2 + 1.0 / t3) * dpi_dpsi;
            let dpi_dmu_b = (1.0 / t2 + 1.0 / t4) * dpi_dpsi;
            let (dxi_dmu_a, dxi_dmu_b) = if y[ib] > 0.5 {
                (
                    dpi_dmu_a / mu[ib],
                    (dpi_dmu_b * mu[ib] - pi_ab) / (mu[ib] * mu[ib]),
                )
            } else {
                (
                    (1.0 - dpi_dmu_a) / (1.0 - mu[ib]),
                    (-dpi_dmu_b * (1.0 - mu[ib]) + (mu[ia] - pi_ab))
                        / ((1.0 - mu[ib]) * (1.0 - mu[ib])),
                )
            };
            let wa = mu[ia] * (1.0 - mu[ia]);
            let wb = mu[ib] * (1.0 - mu[ib]);
            let row_a = x.row(ia);
            let row_b = x.row(ib);

            for u in 0..q {
                u_a[u] += z_ab[u] * u_pair;
                for v in 0..q {
                    aa_i.add_assign(u, v, z_ab[u] * z_ab[v] * info_pair);
                }
                for j in 0..p {
                    let dxi_dbj = dxi_dmu_a * wa * row_a[j] + dxi_dmu_b * wb * row_b[j];
                    ab_i.add_assign(u, j, z_ab[u] * dxi_dpsi * w_ab * dxi_dbj);
                }
            }
        }

        for r in 0..p {
            for c in 0..p {
                bread_joint.add_assign(r, c, bb_i.get(r, c));
            }
        }
        for r in 0..q {
            for c in 0..p {
                bread_joint.add_assign(p + r, c, ab_i.get(r, c));
            }
            for c in 0..q {
                bread_joint.add_assign(p + r, p + c, aa_i.get(r, c));
            }
        }

        let mut u_joint = Vec::with_capacity(dim);
        u_joint.extend_from_slice(&u_b);
        u_joint.extend_from_slice(&u_a);
        for r in 0..dim {
            for c in 0..dim {
                meat_joint.add_assign(r, c, u_joint[r] * u_joint[c]);
            }
        }
    }

    let inv_bread = lu_inv(&bread_joint)?;
    let cov_joint = inv_bread
        .mul_mat(&meat_joint)?
        .mul_mat(&inv_bread.transpose())?;

    let se_beta: Vec<f64> = (0..p)
        .map(|j| cov_joint.get(j, j).max(0.0).sqrt())
        .collect();
    let se_alpha: Vec<f64> = (0..q)
        .map(|j| cov_joint.get(p + j, p + j).max(0.0).sqrt())
        .collect();
    let _ = norm_cdf(0.0);

    let odds_ratio_0 = alpha.first().copied().unwrap_or(0.0).exp();
    Ok(AlrResult {
        beta,
        se_beta,
        alpha,
        se_alpha,
        odds_ratio_0,
        cov_joint,
        mu,
        n_clusters: clusters.len(),
        n_obs: n,
        iterations: iters,
        converged,
    })
}
