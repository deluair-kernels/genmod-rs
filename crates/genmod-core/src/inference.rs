//! Enterprise covariance estimators (`HC0`–`HC3`, `CRV1`–`CRV3`, Newey-West `HAC`)
//! and `PROC LOGISTIC` / `PROC GENMOD` goodness-of-fit & hypothesis-test diagnostics
//! (Hosmer-Lemeshow test, linear Wald contrasts, Cook's distance, pseudo-R² and Brier score).

use crate::error::{GenmodError, Result};
use crate::glm::{link_dmu_deta, resolve_link, variance_fn, Family, GlmConfig, GlmResult};
use crate::linalg::{dot, lu_inv, lu_solve_vec, symmetric_power, Mat};
use crate::math::{chi2_sf, two_sided_norm_p};
use std::collections::BTreeMap;

/// Covariance estimator specification for [`compute_glm_vcov`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VcovSpec {
    /// Model-based Fisher information covariance `phi * (X^T W X)^-1`.
    Model,
    /// White (1980) heteroskedasticity-consistent sandwich (`HC0`).
    Hc0,
    /// Finite-sample scaled sandwich `n / (n - rank) * HC0` (`HC1`, matches Stata `vce(robust)` for OLS).
    Hc1,
    /// Leverage-adjusted sandwich `u_i / sqrt(1 - h_i)` (`HC2`).
    Hc2,
    /// MacKinnon-White jackknife approximation `u_i / (1 - h_i)` (`HC3`).
    Hc3,
    /// Cluster-robust sandwich with Stata/sandwich finite-sample scaling
    /// `(G / (G - 1)) * ((n - 1) / (n - rank))` (`CRV1`).
    Crv1(Vec<i64>),
    /// Bell-McCaffrey / Kauermann-Carroll leverage-adjusted cluster-robust covariance (`CRV2`).
    Crv2(Vec<i64>),
    /// Cluster jackknife / Mancl-DeRouen leverage-adjusted cluster-robust covariance (`CRV3`).
    Crv3(Vec<i64>),
    /// Newey-West (1987) Bartlett-kernel HAC covariance for ordered time series.
    /// When `max_lag` is `None`, uses the Newey-West plug-in rule `floor(4 * (n / 100)^(2/9))`.
    Hac {
        /// Maximum autocorrelation lag `L >= 0` (`None` = automatic plug-in bandwidth).
        max_lag: Option<usize>,
    },
}

/// Output of [`compute_glm_vcov`].
#[derive(Debug, Clone)]
pub struct VcovResult {
    /// Estimated `p x p` parameter covariance matrix.
    pub cov: Mat,
    /// Standard errors `sqrt(diag(cov))`.
    pub std_errors: Vec<f64>,
    /// Wald z-statistics `beta_j / se_j`.
    pub z_stats: Vec<f64>,
    /// Two-sided Wald p-values.
    pub p_values: Vec<f64>,
    /// Effective number of clusters (`Some(G)` for `CRV1`–`CRV3`, `None` otherwise).
    pub n_clusters: Option<usize>,
    /// Bandwidth lag used (`Some(L)` for `HAC`, `None` otherwise).
    pub hac_lag: Option<usize>,
}

/// Computes observation-level score contributions `u_i = eff_w_i * (y_i - mu_i) * (dmu/deta)_i / V(mu_i)`
/// and active column subset indices.
fn glm_observation_scores(
    x: &Mat,
    y: &[f64],
    config: &GlmConfig,
    fit: &GlmResult,
) -> Result<(Vec<f64>, Vec<usize>)> {
    let n = x.rows;
    let p = x.cols;
    if y.len() != n || fit.mu.len() != n || fit.eta.len() != n {
        return Err(GenmodError::DimensionMismatch(
            "GLM vcov input dimensions do not match fitted model".to_string(),
        ));
    }
    let link = resolve_link(&config.family, config.link)?;
    let nb_alpha = fit.nb_alpha.unwrap_or(0.0);
    let mut scores = Vec::with_capacity(n);

    for i in 0..n {
        let prior_w = config.weights.as_ref().map_or(1.0, |w| w[i]);
        let (y_prop, eff_w) = match &config.family {
            Family::Binomial { trials: Some(tr) } => (y[i] / tr[i], prior_w * tr[i]),
            _ => (y[i], prior_w),
        };
        let dmu = link_dmu_deta(link, fit.eta[i], fit.mu[i]);
        let v = variance_fn(&config.family, fit.mu[i], nb_alpha);
        scores.push(eff_w * (y_prop - fit.mu[i]) * dmu / v);
    }

    let active_cols: Vec<usize> = (0..p)
        .filter(|&j| !fit.aliased.get(j).copied().unwrap_or(false))
        .collect();
    Ok((scores, active_cols))
}

fn expand_active_cov(p: usize, active: &[usize], cov_act: &Mat) -> Mat {
    let mut full = Mat::zeros(p, p);
    for (ai, &gi) in active.iter().enumerate() {
        for (aj, &gj) in active.iter().enumerate() {
            full.set(gi, gj, cov_act.get(ai, aj));
        }
    }
    full
}

/// Computes `HC0`–`HC3`, `CRV1`–`CRV3`, or Newey-West `HAC` covariance matrices for any fitted GLM.
pub fn compute_glm_vcov(
    x: &Mat,
    y: &[f64],
    config: &GlmConfig,
    fit: &GlmResult,
    spec: &VcovSpec,
) -> Result<VcovResult> {
    let n = x.rows;
    let p = x.cols;

    if matches!(spec, VcovSpec::Model) {
        return Ok(VcovResult {
            cov: fit.cov_model.clone(),
            std_errors: fit.std_errors.clone(),
            z_stats: fit.z_stats.clone(),
            p_values: fit.p_values.clone(),
            n_clusters: None,
            hac_lag: None,
        });
    }

    let (score_scalars, active) = glm_observation_scores(x, y, config, fit)?;
    let r_dim = active.len();
    if r_dim == 0 {
        return Err(GenmodError::SingularMatrix(
            "no active (non-aliased) columns in fitted GLM".to_string(),
        ));
    }

    // Active bread B = X_act^T W X_act and bread inverse B^-1
    let mut bread = Mat::zeros(r_dim, r_dim);
    let mut x_act_row = vec![0.0; r_dim];
    for (i, &wi) in fit.working_weights.iter().enumerate().take(n) {
        let row = x.row(i);
        for (a, &col) in active.iter().enumerate() {
            x_act_row[a] = row[col];
        }
        for a in 0..r_dim {
            let wxa = wi * x_act_row[a];
            for (b, &xb) in x_act_row.iter().enumerate().take(r_dim).skip(a) {
                bread.add_assign(a, b, wxa * xb);
            }
        }
    }
    for a in 0..r_dim {
        for b in (a + 1)..r_dim {
            bread.set(b, a, bread.get(a, b));
        }
    }
    let bread_inv = lu_inv(&bread)?;

    let mut n_clusters_out = None;
    let mut hac_lag_out = None;
    let mut meat = Mat::zeros(r_dim, r_dim);

    match spec {
        VcovSpec::Model => {}
        VcovSpec::Hc0 | VcovSpec::Hc1 | VcovSpec::Hc2 | VcovSpec::Hc3 => {
            let scale = if matches!(spec, VcovSpec::Hc1) {
                (n as f64) / (n.saturating_sub(r_dim).max(1) as f64)
            } else {
                1.0
            };
            for i in 0..n {
                let row = x.row(i);
                let h = fit.hat_diag[i].clamp(0.0, 1.0 - 1e-10);
                let factor = match spec {
                    VcovSpec::Hc0 | VcovSpec::Hc1 => 1.0,
                    VcovSpec::Hc2 => 1.0 / (1.0 - h),
                    VcovSpec::Hc3 => 1.0 / ((1.0 - h) * (1.0 - h)),
                    _ => 1.0,
                };
                let s2 = scale * factor * score_scalars[i] * score_scalars[i];
                for a in 0..r_dim {
                    let xa = row[active[a]];
                    let sxa = s2 * xa;
                    for b in a..r_dim {
                        meat.add_assign(a, b, sxa * row[active[b]]);
                    }
                }
            }
            for a in 0..r_dim {
                for b in (a + 1)..r_dim {
                    meat.set(b, a, meat.get(a, b));
                }
            }
        }
        VcovSpec::Crv1(cluster_ids) | VcovSpec::Crv2(cluster_ids) | VcovSpec::Crv3(cluster_ids) => {
            if cluster_ids.len() != n {
                return Err(GenmodError::DimensionMismatch(format!(
                    "cluster_ids len {} != n={n}",
                    cluster_ids.len()
                )));
            }
            let mut groups: BTreeMap<i64, Vec<usize>> = BTreeMap::new();
            for (i, &cid) in cluster_ids.iter().enumerate() {
                groups.entry(cid).or_default().push(i);
            }
            let g_cnt = groups.len();
            if g_cnt < 2 {
                return Err(GenmodError::InvalidInput(
                    "cluster-robust variance requires at least 2 clusters".to_string(),
                ));
            }
            n_clusters_out = Some(g_cnt);

            let is_crv1 = matches!(spec, VcovSpec::Crv1(_));
            let is_crv2 = matches!(spec, VcovSpec::Crv2(_));

            let (b_half, b_inv_half) = if is_crv2 {
                (
                    Some(symmetric_power(&bread, 0.5, 1e-12)?),
                    Some(symmetric_power(&bread, -0.5, 1e-12)?),
                )
            } else {
                (None, None)
            };

            let crv1_scale = if is_crv1 {
                (g_cnt as f64 / (g_cnt - 1) as f64)
                    * ((n.saturating_sub(1).max(1) as f64)
                        / (n.saturating_sub(r_dim).max(1) as f64))
            } else {
                1.0
            };

            for idxs in groups.values() {
                let mut u_g = vec![0.0; r_dim];
                let mut b_g = if !is_crv1 {
                    Some(Mat::zeros(r_dim, r_dim))
                } else {
                    None
                };

                for &i in idxs {
                    let row = x.row(i);
                    let sc = score_scalars[i];
                    let wi = fit.working_weights[i];
                    for (a, &col) in active.iter().enumerate() {
                        u_g[a] += sc * row[col];
                    }
                    if let Some(bg) = &mut b_g {
                        for a in 0..r_dim {
                            let wxa = wi * row[active[a]];
                            for b in a..r_dim {
                                bg.add_assign(a, b, wxa * row[active[b]]);
                            }
                        }
                    }
                }
                if let Some(bg) = &mut b_g {
                    for a in 0..r_dim {
                        for b in (a + 1)..r_dim {
                            bg.set(b, a, bg.get(a, b));
                        }
                    }
                }

                let adj_u = if is_crv1 {
                    u_g
                } else if is_crv2 {
                    // Exact O(p^3) Bell-McCaffrey / Kauermann-Carroll cluster leverage adjustment:
                    // u_adj = B^(1/2) (I_p - B^(-1/2) B_g B^(-1/2))^(-1/2) B^(-1/2) u_g
                    let (Some(bh), Some(bih), Some(bg)) = (&b_half, &b_inv_half, &b_g) else {
                        return Err(GenmodError::NumericalFailure(
                            "missing CRV2 spectral factors".to_string(),
                        ));
                    };
                    let q_g = bih.mul_mat(bg)?.mul_mat(bih)?;
                    let mut i_minus_q = Mat::identity(r_dim);
                    for k in 0..(r_dim * r_dim) {
                        i_minus_q.data[k] -= q_g.data[k];
                    }
                    let inv_half = symmetric_power(&i_minus_q, -0.5, 1e-6)?;
                    let z = bih.mul_vec(&u_g)?;
                    let z_adj = inv_half.mul_vec(&z)?;
                    bh.mul_vec(&z_adj)?
                } else {
                    // Exact O(p^3) Woodbury Mancl-DeRouen / CRV3 cluster jackknife adjustment:
                    // u_adj = B * (B - B_g)^-1 * u_g
                    let Some(bg) = &b_g else {
                        return Err(GenmodError::NumericalFailure(
                            "missing CRV3 cluster bread".to_string(),
                        ));
                    };
                    let mut b_minus_bg = bread.clone();
                    for k in 0..(r_dim * r_dim) {
                        b_minus_bg.data[k] -= bg.data[k];
                    }
                    let tmp = match lu_solve_vec(&b_minus_bg, &u_g) {
                        Ok(v) => v,
                        Err(_) => {
                            let mut reg = b_minus_bg;
                            for a in 0..r_dim {
                                reg.add_assign(a, a, 1e-6 * bread.get(a, a).max(1.0));
                            }
                            lu_solve_vec(&reg, &u_g)?
                        }
                    };
                    bread.mul_vec(&tmp)?
                };

                for a in 0..r_dim {
                    for b in a..r_dim {
                        meat.add_assign(a, b, crv1_scale * adj_u[a] * adj_u[b]);
                    }
                }
            }
            for a in 0..r_dim {
                for b in (a + 1)..r_dim {
                    meat.set(b, a, meat.get(a, b));
                }
            }
        }
        VcovSpec::Hac { max_lag } => {
            let lag = max_lag
                .unwrap_or_else(|| (4.0 * ((n as f64) / 100.0).powf(2.0 / 9.0)).floor() as usize)
                .min(n.saturating_sub(1));
            hac_lag_out = Some(lag);

            // Score vectors g_i = score_scalars[i] * x_act[i]
            let mut g_vecs = vec![0.0; n * r_dim];
            for (i, &sc) in score_scalars.iter().enumerate().take(n) {
                let row = x.row(i);
                let off = i * r_dim;
                for (a, &col) in active.iter().enumerate() {
                    g_vecs[off + a] = sc * row[col];
                }
            }

            // Lag 0
            for i in 0..n {
                let gi = &g_vecs[i * r_dim..(i + 1) * r_dim];
                for a in 0..r_dim {
                    for b in a..r_dim {
                        meat.add_assign(a, b, gi[a] * gi[b]);
                    }
                }
            }
            for a in 0..r_dim {
                for b in (a + 1)..r_dim {
                    meat.set(b, a, meat.get(a, b));
                }
            }

            // Lags 1..=lag with Bartlett kernel w_l = 1 - l / (lag + 1)
            for l in 1..=lag {
                let wl = 1.0 - (l as f64) / ((lag + 1) as f64);
                for t in l..n {
                    let gt = &g_vecs[t * r_dim..(t + 1) * r_dim];
                    let gtl = &g_vecs[(t - l) * r_dim..(t - l + 1) * r_dim];
                    for a in 0..r_dim {
                        for b in 0..r_dim {
                            meat.add_assign(a, b, wl * (gt[a] * gtl[b] + gtl[a] * gt[b]));
                        }
                    }
                }
            }
        }
    }

    let cov_act = bread_inv.mul_mat(&meat)?.mul_mat(&bread_inv)?;
    let cov = expand_active_cov(p, &active, &cov_act);
    let std_errors: Vec<f64> = (0..p).map(|j| cov.get(j, j).max(0.0).sqrt()).collect();
    let z_stats: Vec<f64> = fit
        .beta
        .iter()
        .zip(std_errors.iter())
        .map(|(b, se)| if *se > 0.0 { b / se } else { 0.0 })
        .collect();
    let p_values: Vec<f64> = z_stats.iter().map(|&z| two_sided_norm_p(z)).collect();

    Ok(VcovResult {
        cov,
        std_errors,
        z_stats,
        p_values,
        n_clusters: n_clusters_out,
        hac_lag: hac_lag_out,
    })
}

/// Hosmer-Lemeshow goodness-of-fit test result (`PROC LOGISTIC LACKFIT`).
#[derive(Debug, Clone)]
pub struct HosmerLemeshowResult {
    /// Hosmer-Lemeshow chi-square statistic.
    pub chi2: f64,
    /// Degrees of freedom (`n_groups - 2`).
    pub df: usize,
    /// Upper-tail chi-square p-value.
    pub p_value: f64,
    /// Number of risk groups actually formed.
    pub n_groups: usize,
    /// Observed positive counts per group.
    pub observed_events: Vec<f64>,
    /// Expected positive counts per group.
    pub expected_events: Vec<f64>,
    /// Total observations per group.
    pub group_sizes: Vec<usize>,
}

/// Computes the Hosmer-Lemeshow goodness-of-fit test for binary outcomes `y` in `{0, 1}`
/// and predicted probabilities `p_hat` in `(0, 1)` across `n_groups` quantile bins (typically `10`).
pub fn hosmer_lemeshow_test(
    y: &[f64],
    p_hat: &[f64],
    n_groups: usize,
) -> Result<HosmerLemeshowResult> {
    let n = y.len();
    if p_hat.len() != n {
        return Err(GenmodError::DimensionMismatch(
            "y and p_hat must have identical length".to_string(),
        ));
    }
    if n_groups < 3 {
        return Err(GenmodError::InvalidInput(
            "Hosmer-Lemeshow test requires n_groups >= 3".to_string(),
        ));
    }
    if n < n_groups {
        return Err(GenmodError::InvalidInput(format!(
            "Hosmer-Lemeshow requires n >= n_groups (got n={n}, g={n_groups})"
        )));
    }
    let mut pairs: Vec<(f64, f64)> = Vec::with_capacity(n);
    for i in 0..n {
        if !y[i].is_finite() || !p_hat[i].is_finite() {
            return Err(GenmodError::InvalidInput(
                "non-finite value in Hosmer-Lemeshow input".to_string(),
            ));
        }
        pairs.push((p_hat[i].clamp(1e-12, 1.0 - 1e-12), y[i]));
    }
    pairs.sort_unstable_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));

    let mut obs = Vec::with_capacity(n_groups);
    let mut exp = Vec::with_capacity(n_groups);
    let mut sizes = Vec::with_capacity(n_groups);
    let mut chi2 = 0.0;

    for g in 0..n_groups {
        let start = (g * n) / n_groups;
        let end = ((g + 1) * n) / n_groups;
        let ng = end - start;
        let mut o1 = 0.0;
        let mut e1 = 0.0;
        for &(p, yi) in &pairs[start..end] {
            o1 += yi;
            e1 += p;
        }
        let ng_f = ng as f64;
        let o0 = ng_f - o1;
        let e0 = ng_f - e1;
        if e1 > 1e-12 {
            chi2 += (o1 - e1) * (o1 - e1) / e1;
        }
        if e0 > 1e-12 {
            chi2 += (o0 - e0) * (o0 - e0) / e0;
        }
        obs.push(o1);
        exp.push(e1);
        sizes.push(ng);
    }

    let df = n_groups - 2;
    Ok(HosmerLemeshowResult {
        chi2,
        df,
        p_value: chi2_sf(chi2, df as f64),
        n_groups,
        observed_events: obs,
        expected_events: exp,
        group_sizes: sizes,
    })
}

/// Linear Wald hypothesis test result for `H_0: L * beta = r`.
#[derive(Debug, Clone)]
pub struct WaldContrastResult {
    /// Wald chi-square statistic `(L*beta - r)^T (L * Cov * L^T)^-1 (L*beta - r)`.
    pub chi2: f64,
    /// Degrees of freedom (number of contrast rows).
    pub df: usize,
    /// Upper-tail chi-square p-value.
    pub p_value: f64,
}

/// Computes a multivariate linear Wald test for `H_0: L * beta = r`
/// (equivalent to SAS `CONTRAST` / `TEST` statements).
pub fn wald_contrast_test(
    beta: &[f64],
    cov: &Mat,
    l_mat: &Mat,
    rhs: &[f64],
) -> Result<WaldContrastResult> {
    let p = beta.len();
    if cov.rows != p || cov.cols != p {
        return Err(GenmodError::DimensionMismatch(
            "cov dimensions must match beta length".to_string(),
        ));
    }
    if l_mat.cols != p || l_mat.rows != rhs.len() || l_mat.rows == 0 {
        return Err(GenmodError::DimensionMismatch(
            "contrast matrix L and rhs dimensions mismatch".to_string(),
        ));
    }
    let lb = l_mat.mul_vec(beta)?;
    let diff: Vec<f64> = lb.iter().zip(rhs.iter()).map(|(a, b)| a - b).collect();
    let v = l_mat.mul_mat(cov)?.mul_mat(&l_mat.transpose())?;
    let sol = lu_solve_vec(&v, &diff)?;
    let chi2 = dot(&diff, &sol).max(0.0);
    let df = l_mat.rows;
    Ok(WaldContrastResult {
        chi2,
        df,
        p_value: chi2_sf(chi2, df as f64),
    })
}

/// Binary classification fit & calibration metrics (`PROC LOGISTIC` Association Table).
#[derive(Debug, Clone)]
pub struct BinaryFitMetrics {
    /// Brier score `mean((y_i - p_i)^2)`.
    pub brier_score: f64,
    /// McFadden pseudo-R² `1 - ll / ll_null`.
    pub mcfadden_r2: f64,
    /// Cox-Snell pseudo-R² `1 - exp(2 * (ll_null - ll) / n)`.
    pub cox_snell_r2: f64,
    /// Nagelkerke / Cragg-Uhler rescaled R².
    pub nagelkerke_r2: f64,
    /// Concordance index (`c`-statistic = empirical ROC AUC).
    pub c_statistic: f64,
}

/// Computes Brier score, McFadden / Cox-Snell / Nagelkerke pseudo-R², and concordance `c`-statistic
/// for a binary response model.
pub fn binary_fit_metrics(
    y: &[f64],
    p_hat: &[f64],
    log_likelihood: f64,
) -> Result<BinaryFitMetrics> {
    let n = y.len();
    if n == 0 || p_hat.len() != n {
        return Err(GenmodError::DimensionMismatch(
            "binary_fit_metrics input length mismatch".to_string(),
        ));
    }
    let mut y_sum = 0.0;
    let mut brier = 0.0;
    for i in 0..n {
        y_sum += y[i];
        let d = y[i] - p_hat[i];
        brier += d * d;
    }
    brier /= n as f64;
    let p_bar = (y_sum / n as f64).clamp(1e-15, 1.0 - 1e-15);
    let ll_null = y_sum * p_bar.ln() + ((n as f64) - y_sum) * (1.0 - p_bar).ln();
    let mcfadden_r2 = if ll_null.abs() > 1e-15 {
        1.0 - log_likelihood / ll_null
    } else {
        0.0
    };
    let cox_snell_r2 = 1.0 - (2.0 * (ll_null - log_likelihood) / (n as f64)).exp();
    let max_cs = (1.0 - (2.0 * ll_null / (n as f64)).exp()).max(1e-15);
    let nagelkerke_r2 = (cox_snell_r2 / max_cs).clamp(0.0, 1.0);

    // O(N log N) concordance c-statistic
    let dl = crate::roc::delong_roc_test(y, &[p_hat.to_vec()], 0.95, None, false)?;
    Ok(BinaryFitMetrics {
        brier_score: brier,
        mcfadden_r2,
        cox_snell_r2,
        nagelkerke_r2,
        c_statistic: dl.aucs[0],
    })
}
