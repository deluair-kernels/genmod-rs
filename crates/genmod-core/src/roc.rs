//! DeLong et al. (1988) correlated ROC-AUC variance, confidence intervals, and comparison tests.
//!
//! Uses the exact `O(N log N)` Sun & Xu (2014) mid-rank formulation for structural components
//! `V_10` and `V_01` with exact tie handling.

use crate::error::{GenmodError, Result};
use crate::linalg::{dot, lu_inv, Mat};
use crate::math::{chi2_sf, norm_ppf, two_sided_norm_p};

/// A single point on an empirical ROC curve.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RocPoint {
    /// Classification threshold.
    pub threshold: f64,
    /// False positive rate (`1 - specificity`).
    pub fpr: f64,
    /// True positive rate (`sensitivity`).
    pub tpr: f64,
}

/// Pairwise DeLong comparison test between two correlated ROC curves.
#[derive(Debug, Clone)]
pub struct DelongPairwiseTest {
    /// Index of first model.
    pub model_a: usize,
    /// Index of second model.
    pub model_b: usize,
    /// AUC difference `AUC_a - AUC_b`.
    pub auc_diff: f64,
    /// Standard error of `AUC_a - AUC_b`.
    pub std_error: f64,
    /// Two-sided DeLong z-statistic.
    pub z_stat: f64,
    /// Two-sided p-value.
    pub p_value: f64,
    /// Confidence interval for `AUC_a - AUC_b`.
    pub ci: (f64, f64),
}

/// Contrast (`ROCCONTRAST`) chi-square test result for `L * auc = 0`.
#[derive(Debug, Clone)]
pub struct RocContrastTest {
    /// Wald chi-square statistic `(L * auc)^T (L * S * L^T)^-1 (L * auc)`.
    pub chi2: f64,
    /// Degrees of freedom (number of contrast rows).
    pub df: usize,
    /// Upper-tail chi-square p-value.
    pub p_value: f64,
}

/// Output of [`delong_roc_test`].
#[derive(Debug, Clone)]
pub struct DelongResult {
    /// Empirical trapezoidal AUCs for each predictor.
    pub aucs: Vec<f64>,
    /// DeLong standard errors `sqrt(diag(S))`.
    pub std_errors: Vec<f64>,
    /// Confidence intervals for each AUC (`(lower, upper)`).
    pub cis: Vec<(f64, f64)>,
    /// Full `m x m` correlated DeLong covariance matrix `S = S_10 / n_1 + S_01 / n_0`.
    pub cov: Mat,
    /// All pairwise comparisons (`a < b`).
    pub pairwise: Vec<DelongPairwiseTest>,
    /// Omnibus contrast test comparing all `m >= 2` models (`AUC_0 = AUC_1 = ... = AUC_{m-1}`),
    /// or custom contrast matrix when provided.
    pub contrast: Option<RocContrastTest>,
    /// Empirical ROC curves for each predictor (when `include_curves` is true).
    pub curves: Vec<Vec<RocPoint>>,
    /// Number of positive cases (`y == 1`).
    pub n_pos: usize,
    /// Number of negative controls (`y == 0`).
    pub n_neg: usize,
}

/// Computes 1-based mid-ranks for `values` using `order` (indices sorted ascending by `values`).
fn mid_ranks(values: &[f64]) -> Vec<f64> {
    let n = values.len();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| {
        values[a]
            .partial_cmp(&values[b])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut ranks = vec![0.0; n];
    let mut i = 0;
    while i < n {
        let mut j = i + 1;
        while j < n && values[order[j]] == values[order[i]] {
            j += 1;
        }
        // 1-based ranks from (i + 1) to j inclusive: mean is 0.5 * ((i + 1) + j)
        let avg_rank = 0.5 * ((i + 1 + j) as f64);
        for k in i..j {
            ranks[order[k]] = avg_rank;
        }
        i = j;
    }
    ranks
}

fn empirical_roc_curve(y_bin: &[u8], scores: &[f64], n_pos: usize, n_neg: usize) -> Vec<RocPoint> {
    let n = scores.len();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| {
        scores[b]
            .partial_cmp(&scores[a])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut pts = Vec::with_capacity(n + 2);
    pts.push(RocPoint {
        threshold: f64::INFINITY,
        fpr: 0.0,
        tpr: 0.0,
    });
    let mut tp = 0usize;
    let mut fp = 0usize;
    let mut i = 0;
    while i < n {
        let s = scores[order[i]];
        let mut j = i;
        while j < n && scores[order[j]] == s {
            if y_bin[order[j]] == 1 {
                tp += 1;
            } else {
                fp += 1;
            }
            j += 1;
        }
        pts.push(RocPoint {
            threshold: s,
            fpr: fp as f64 / n_neg as f64,
            tpr: tp as f64 / n_pos as f64,
        });
        i = j;
    }
    pts
}

/// Computes exact DeLong (1988) ROC-AUC estimates, covariance matrix, confidence intervals,
/// pairwise comparisons, and optional `ROCCONTRAST` chi-square test.
///
/// `predictors` is a slice of `m >= 1` score vectors of length `n` evaluated on the same
/// binary outcomes `y` (values `0.0` or `1.0`).
pub fn delong_roc_test(
    y: &[f64],
    predictors: &[Vec<f64>],
    level: f64,
    contrast_matrix: Option<&Mat>,
    include_curves: bool,
) -> Result<DelongResult> {
    let n = y.len();
    if n < 2 {
        return Err(GenmodError::InvalidInput(
            "DeLong ROC test requires at least 2 observations".to_string(),
        ));
    }
    if predictors.is_empty() {
        return Err(GenmodError::InvalidInput(
            "at least one predictor vector is required".to_string(),
        ));
    }
    if level <= 0.0 || level >= 1.0 {
        return Err(GenmodError::InvalidInput(
            "confidence level must be in (0, 1)".to_string(),
        ));
    }

    let mut pos_idx = Vec::new();
    let mut neg_idx = Vec::new();
    let mut y_bin = Vec::with_capacity(n);
    for (i, &yi) in y.iter().enumerate() {
        if !yi.is_finite() {
            return Err(GenmodError::InvalidInput(format!("non-finite y[{i}]")));
        }
        if (yi - 1.0).abs() < 1e-12 {
            y_bin.push(1_u8);
            pos_idx.push(i);
        } else if yi.abs() < 1e-12 {
            y_bin.push(0_u8);
            neg_idx.push(i);
        } else {
            return Err(GenmodError::InvalidInput(format!(
                "DeLong requires binary y in {{0, 1}}, got y[{i}]={yi}"
            )));
        }
    }
    let n1 = pos_idx.len();
    let n0 = neg_idx.len();
    if n1 < 2 || n0 < 2 {
        return Err(GenmodError::InvalidInput(format!(
            "DeLong requires >= 2 positives and >= 2 negatives (got n1={n1}, n0={n0})"
        )));
    }

    let m = predictors.len();
    for (r, p) in predictors.iter().enumerate() {
        if p.len() != n {
            return Err(GenmodError::DimensionMismatch(format!(
                "predictor[{r}] length {} != y length {n}",
                p.len()
            )));
        }
        for (i, &val) in p.iter().enumerate() {
            if !val.is_finite() {
                return Err(GenmodError::InvalidInput(format!(
                    "non-finite predictor[{r}][{i}]"
                )));
            }
        }
    }

    let mut aucs = Vec::with_capacity(m);
    let mut v10_all = Vec::with_capacity(m);
    let mut v01_all = Vec::with_capacity(m);
    let mut curves = Vec::new();

    for scores in predictors {
        let r_all = mid_ranks(scores);
        let pos_scores: Vec<f64> = pos_idx.iter().map(|&i| scores[i]).collect();
        let neg_scores: Vec<f64> = neg_idx.iter().map(|&i| scores[i]).collect();
        let r_pos = mid_ranks(&pos_scores);
        let r_neg = mid_ranks(&neg_scores);

        let mut v10 = Vec::with_capacity(n1);
        for (k, &orig_i) in pos_idx.iter().enumerate() {
            v10.push((r_all[orig_i] - r_pos[k]) / (n0 as f64));
        }
        let mut v01 = Vec::with_capacity(n0);
        for (k, &orig_j) in neg_idx.iter().enumerate() {
            v01.push(((n1 as f64) - (r_all[orig_j] - r_neg[k])) / (n1 as f64));
        }

        let auc = v10.iter().sum::<f64>() / (n1 as f64);
        aucs.push(auc);
        v10_all.push(v10);
        v01_all.push(v01);

        if include_curves {
            curves.push(empirical_roc_curve(&y_bin, scores, n1, n0));
        }
    }

    let mut cov = Mat::zeros(m, m);
    let denom1 = (n1 * (n1 - 1)) as f64;
    let denom0 = (n0 * (n0 - 1)) as f64;
    for r in 0..m {
        for s in r..m {
            let sum10: f64 = v10_all[r]
                .iter()
                .zip(v10_all[s].iter())
                .map(|(&a, &b)| (a - aucs[r]) * (b - aucs[s]))
                .sum();
            let sum01: f64 = v01_all[r]
                .iter()
                .zip(v01_all[s].iter())
                .map(|(&a, &b)| (a - aucs[r]) * (b - aucs[s]))
                .sum();
            let val = sum10 / denom1 + sum01 / denom0;
            cov.set(r, s, val);
            cov.set(s, r, val);
        }
    }

    let z_crit = norm_ppf(0.5 + 0.5 * level)?;
    let std_errors: Vec<f64> = (0..m).map(|r| cov.get(r, r).max(0.0).sqrt()).collect();
    let cis: Vec<(f64, f64)> = aucs
        .iter()
        .zip(std_errors.iter())
        .map(|(&a, &se)| ((a - z_crit * se).max(0.0), (a + z_crit * se).min(1.0)))
        .collect();

    let mut pairwise = Vec::new();
    for a in 0..m {
        for b in (a + 1)..m {
            let diff = aucs[a] - aucs[b];
            let var_diff = (cov.get(a, a) + cov.get(b, b) - 2.0 * cov.get(a, b)).max(0.0);
            let se = var_diff.sqrt();
            let z_stat = if se > 1e-15 { diff / se } else { 0.0 };
            let p_value = two_sided_norm_p(z_stat);
            pairwise.push(DelongPairwiseTest {
                model_a: a,
                model_b: b,
                auc_diff: diff,
                std_error: se,
                z_stat,
                p_value,
                ci: (diff - z_crit * se, diff + z_crit * se),
            });
        }
    }

    let contrast = if let Some(l_mat) = contrast_matrix {
        if l_mat.cols != m {
            return Err(GenmodError::DimensionMismatch(format!(
                "contrast cols {} != number of predictors {m}",
                l_mat.cols
            )));
        }
        if l_mat.rows == 0 {
            return Err(GenmodError::InvalidInput(
                "contrast matrix must have >= 1 row".to_string(),
            ));
        }
        let l_theta = l_mat.mul_vec(&aucs)?;
        let l_s_lt = l_mat.mul_mat(&cov)?.mul_mat(&l_mat.transpose())?;
        let inv_lslt = lu_inv(&l_s_lt)?;
        let tmp = inv_lslt.mul_vec(&l_theta)?;
        let chi2 = dot(&l_theta, &tmp).max(0.0);
        let df = l_mat.rows;
        Some(RocContrastTest {
            chi2,
            df,
            p_value: chi2_sf(chi2, df as f64),
        })
    } else if m >= 2 {
        // Default omnibus contrast: AUC_0 - AUC_k = 0 for k = 1..m-1
        let mut l_mat = Mat::zeros(m - 1, m);
        for r in 0..(m - 1) {
            l_mat.set(r, 0, 1.0);
            l_mat.set(r, r + 1, -1.0);
        }
        let l_theta = l_mat.mul_vec(&aucs)?;
        let l_s_lt = l_mat.mul_mat(&cov)?.mul_mat(&l_mat.transpose())?;
        if let Ok(inv_lslt) = lu_inv(&l_s_lt) {
            let tmp = inv_lslt.mul_vec(&l_theta)?;
            let chi2 = dot(&l_theta, &tmp).max(0.0);
            let df = m - 1;
            Some(RocContrastTest {
                chi2,
                df,
                p_value: chi2_sf(chi2, df as f64),
            })
        } else {
            None
        }
    } else {
        None
    };

    Ok(DelongResult {
        aucs,
        std_errors,
        cis,
        cov,
        pairwise,
        contrast,
        curves,
        n_pos: n1,
        n_neg: n0,
    })
}
