//! Real empirical dataset integration tests and SOTA v2 numerical/statistical verification:
//! - Rank-deficient collinearity via pivoted QR
//! - RFC-4180 CSV ingestion with real missingness (Fed quarterly charge-offs)
//! - HC0-HC3, CRV1-CRV3, and Newey-West HAC covariance estimators
//! - Hosmer-Lemeshow goodness-of-fit, Wald contrasts, Brier/pseudo-R2/c-stat
//! - Real FDIC Q3 2026 banks, CMS FY2024 hospitals, SIPP 1991 401(k), and Thall-Vail epilepsy trial

use genmod_core::{
    binary_fit_metrics, compute_glm_vcov, delong_roc_test, fit_firth_logistic, fit_gee, fit_glm,
    fit_multinomial_logit, fit_ordinal_logit, hosmer_lemeshow_test, wald_contrast_test,
    CorrStructure, CsvExtractSpec, CsvTable, DispersionMethod, Family, FirthConfig, GeeConfig,
    GlmConfig, Link, Mat, MultinomialConfig, OrdinalConfig, VcovSpec,
};
use std::path::PathBuf;

fn data_path(filename: &str) -> PathBuf {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    manifest_dir
        .parent()
        .and_then(|p| p.parent())
        .map(|root| root.join("data").join(filename))
        .unwrap_or_else(|| PathBuf::from("data").join(filename))
}

#[test]
fn test_rank_deficient_collinear_glm_matches_full_rank() {
    let tbl = CsvTable::from_path(data_path("sipp1991_401k.csv")).expect("load sipp");
    let x_cols = vec!["age".to_string(), "educ".to_string(), "fsize".to_string()];
    let ext = tbl
        .extract(&CsvExtractSpec {
            y_col: "p401",
            x_cols: &x_cols,
            add_intercept: true,
            cluster_col: None,
            time_col: None,
            weights_col: None,
            offset_col: None,
        })
        .expect("extract sipp");

    // Append an exact collinear column: x_collinear = 1.5 * age - 0.75 * educ + 2.0
    let n = ext.x.rows;
    let p_orig = ext.x.cols;
    let mut x_col_data = Vec::with_capacity(n * (p_orig + 1));
    for r in 0..n {
        let row = ext.x.row(r);
        x_col_data.extend_from_slice(row);
        x_col_data.push(2.0 + 1.5 * row[1] - 0.75 * row[2]);
    }
    let x_collinear = Mat::from_vec(n, p_orig + 1, x_col_data).expect("collinear mat");

    let cfg = GlmConfig {
        family: Family::Binomial { trials: None },
        link: Link::Logit,
        ..Default::default()
    };
    let full = fit_glm(&ext.x, &ext.y, &cfg).expect("full rank fit");
    let col_fit = fit_glm(&x_collinear, &ext.y, &cfg).expect("rank deficient fit");

    assert!(col_fit.converged);
    assert_eq!(col_fit.rank, p_orig);
    assert_eq!(col_fit.aliased.iter().filter(|&&b| b).count(), 1);
    assert!((col_fit.deviance - full.deviance).abs() < 1e-10);
    assert!((col_fit.log_likelihood - full.log_likelihood).abs() < 1e-10);
    for i in 0..n {
        assert!((col_fit.mu[i] - full.mu[i]).abs() < 1e-11);
    }
}

#[test]
fn test_fed_chgdel_csv_missing_values_and_hac() {
    let tbl = CsvTable::from_path(data_path("fed_chgdel_quarterly.csv")).expect("load fed");
    let x_cols = vec![
        "del_total".to_string(),
        "del_cre".to_string(),
        "del_ci".to_string(),
    ];
    let ext = tbl
        .extract(&CsvExtractSpec {
            y_col: "chg_total",
            x_cols: &x_cols,
            add_intercept: true,
            cluster_col: None,
            time_col: None,
            weights_col: None,
            offset_col: None,
        })
        .expect("extract fed");

    // First 24 quarters (1985Q1-1990Q4) lack del_cre -> exactly 24 dropped, 143 kept
    assert_eq!(ext.n_dropped_missing, 24);
    assert_eq!(ext.n_kept, 143);

    let cfg = GlmConfig {
        family: Family::Gaussian,
        link: Link::Identity,
        ..Default::default()
    };
    let fit = fit_glm(&ext.x, &ext.y, &cfg).expect("fit fed ols");
    assert!(fit.converged);
    assert!(
        fit.beta[1] > 0.0,
        "del_total should positively predict chg_total"
    );

    let hc0 = compute_glm_vcov(&ext.x, &ext.y, &cfg, &fit, &VcovSpec::Hc0).expect("hc0");
    let hc1 = compute_glm_vcov(&ext.x, &ext.y, &cfg, &fit, &VcovSpec::Hc1).expect("hc1");
    let hc2 = compute_glm_vcov(&ext.x, &ext.y, &cfg, &fit, &VcovSpec::Hc2).expect("hc2");
    let hc3 = compute_glm_vcov(&ext.x, &ext.y, &cfg, &fit, &VcovSpec::Hc3).expect("hc3");
    let hac_auto = compute_glm_vcov(&ext.x, &ext.y, &cfg, &fit, &VcovSpec::Hac { max_lag: None })
        .expect("hac auto");
    let hac_4 = compute_glm_vcov(
        &ext.x,
        &ext.y,
        &cfg,
        &fit,
        &VcovSpec::Hac { max_lag: Some(4) },
    )
    .expect("hac 4");

    assert_eq!(hac_4.hac_lag, Some(4));
    assert!(hac_auto.hac_lag.unwrap_or(0) >= 4);
    for j in 0..ext.x.cols {
        assert!(hc1.std_errors[j] > hc0.std_errors[j]);
        assert!(hc3.std_errors[j] > hc2.std_errors[j]);
        assert!(hac_4.std_errors[j].is_finite() && hac_4.std_errors[j] > 0.0);
    }
    // Quarterly macro credit loss series has strong positive autocorrelation -> HAC SE > HC0 SE
    assert!(hac_4.std_errors[1] > hc0.std_errors[1]);

    // Linear Wald contrast H0: beta_del_cre = 0 and beta_del_ci = 0
    let mut l_mat = Mat::zeros(2, 4);
    l_mat.set(0, 2, 1.0);
    l_mat.set(1, 3, 1.0);
    let wt = wald_contrast_test(&fit.beta, &hac_4.cov, &l_mat, &[0.0, 0.0]).expect("wald");
    assert!(wt.chi2.is_finite() && wt.chi2 >= 0.0);
    assert!(wt.p_value >= 0.0 && wt.p_value <= 1.0);
}

#[test]
fn test_sipp1991_multithread_parity_and_diagnostics() {
    let tbl = CsvTable::from_path(data_path("sipp1991_401k.csv")).expect("load sipp");
    let x_cols = vec![
        "age".to_string(),
        "inc".to_string(),
        "educ".to_string(),
        "fsize".to_string(),
        "marr".to_string(),
        "twoearn".to_string(),
        "db".to_string(),
        "hown".to_string(),
    ];
    let ext = tbl
        .extract(&CsvExtractSpec {
            y_col: "p401",
            x_cols: &x_cols,
            add_intercept: true,
            cluster_col: None,
            time_col: None,
            weights_col: None,
            offset_col: None,
        })
        .expect("extract sipp");
    assert_eq!(ext.n_kept, 9915);

    // Scale inc to $10k units for numerical conditioning
    let mut x = ext.x.clone();
    for r in 0..x.rows {
        let v = x.get(r, 2) / 10_000.0;
        x.set(r, 2, v);
    }

    let cfg_1t = GlmConfig {
        family: Family::Binomial { trials: None },
        link: Link::Logit,
        threads: 1,
        ..Default::default()
    };
    let cfg_4t = GlmConfig {
        threads: 4,
        ..cfg_1t.clone()
    };
    let f1 = fit_glm(&x, &ext.y, &cfg_1t).expect("sipp 1t");
    let f4 = fit_glm(&x, &ext.y, &cfg_4t).expect("sipp 4t");

    assert!(f1.converged && f4.converged);
    for j in 0..x.cols {
        assert!((f1.beta[j] - f4.beta[j]).abs() < 1e-12);
        assert!((f1.std_errors[j] - f4.std_errors[j]).abs() < 1e-12);
        assert!((f1.robust_std_errors[j] - f4.robust_std_errors[j]).abs() < 1e-12);
    }
    assert!((f1.deviance - f4.deviance).abs() < 1e-10);

    // Diagnostics: Hosmer-Lemeshow, Brier, pseudo-R2, c-statistic
    let hl = hosmer_lemeshow_test(&ext.y, &f1.mu, 10).expect("hl");
    assert_eq!(hl.df, 8);
    assert!(hl.chi2.is_finite() && hl.chi2 > 0.0);

    let bm = binary_fit_metrics(&ext.y, &f1.mu, f1.log_likelihood).expect("bm");
    assert!(bm.brier_score > 0.1 && bm.brier_score < 0.25);
    assert!(bm.c_statistic > 0.65 && bm.c_statistic < 0.85);
    assert!(bm.nagelkerke_r2 > bm.cox_snell_r2 && bm.mcfadden_r2 > 0.05);
}

#[test]
fn test_fdic_2026q3_banking_suite_tweedie_firth_delong_gee_ordinal_multinomial() {
    let tbl = CsvTable::from_path(data_path("fdic_insured_banks.csv")).expect("load fdic");
    let ci_state = tbl.column_index("state").expect("state");
    let ci_bk = tbl.column_index("bkclass").expect("bkclass");
    let ci_asset = tbl.column_index("asset_m").expect("asset_m");
    let ci_eq = tbl.column_index("eqtot_m").expect("eqtot_m");
    let ci_lnls = tbl.column_index("lnlsgr_m").expect("lnlsgr_m");
    let ci_ncl = tbl.column_index("nclnls_m").expect("nclnls_m");
    let ci_cre = tbl.column_index("ead_cre_m").expect("ead_cre_m");
    let ci_ci = tbl.column_index("ead_ci_m").expect("ead_ci_m");
    let ci_res = tbl.column_index("ead_res_m").expect("ead_res_m");

    let mut x_rows = Vec::new();
    let mut x_base_rows = Vec::new();
    let mut y_stress = Vec::new();
    let mut y_severe = Vec::new();
    let mut y_npl = Vec::new();
    let mut y_ord = Vec::new();
    let mut y_charter = Vec::new();
    let mut state_ids = Vec::new();
    let mut state_map = std::collections::BTreeMap::new();

    for row in &tbl.rows {
        let asset: f64 = row[ci_asset].parse().unwrap_or(0.0);
        let eq: f64 = row[ci_eq].parse().unwrap_or(0.0);
        let lnls: f64 = row[ci_lnls].parse().unwrap_or(0.0);
        let ncl: f64 = row[ci_ncl].parse().unwrap_or(0.0);
        let cre: f64 = row[ci_cre].parse().unwrap_or(0.0);
        let ci: f64 = row[ci_ci].parse().unwrap_or(0.0);
        let res: f64 = row[ci_res].parse().unwrap_or(0.0);
        if asset <= 0.0 || lnls <= 0.0 || eq <= 0.0 {
            continue;
        }
        let log_asset = asset.ln();
        let eq_ratio = (100.0 * eq / asset).clamp(0.0, 100.0);
        let cre_share = (cre / lnls).clamp(0.0, 1.0);
        let ci_share = (ci / lnls).clamp(0.0, 1.0);
        let res_share = (res / lnls).clamp(0.0, 1.0);
        let npl_ratio = (ncl / lnls).max(0.0);

        x_rows.push(vec![
            1.0, log_asset, eq_ratio, cre_share, ci_share, res_share,
        ]);
        x_base_rows.push(vec![1.0, log_asset, eq_ratio]);
        y_stress.push(if npl_ratio > 0.02 { 1.0 } else { 0.0 });
        y_severe.push(if npl_ratio > 0.05 { 1.0 } else { 0.0 });
        y_npl.push(npl_ratio * 100.0);
        y_ord.push(if ncl <= 0.0 {
            0
        } else if npl_ratio <= 0.01 {
            1
        } else if npl_ratio <= 0.02 {
            2
        } else {
            3
        });
        y_charter.push(match row[ci_bk].as_str() {
            "NM" => 0,
            "SM" => 1,
            "N" => 2,
            _ => 3,
        });
        let next_id = state_map.len() as i64;
        let sid = *state_map.entry(row[ci_state].clone()).or_insert(next_id);
        state_ids.push(sid);
    }

    let x_full = Mat::from_rows(&x_rows).expect("x_full");
    let x_base = Mat::from_rows(&x_base_rows).expect("x_base");
    assert!(x_full.rows > 4000);

    // 1. Binomial Logit vs Baseline + DeLong ROC comparison
    let glm_full = fit_glm(
        &x_full,
        &y_stress,
        &GlmConfig {
            family: Family::Binomial { trials: None },
            link: Link::Logit,
            ..Default::default()
        },
    )
    .expect("fdic logit full");
    let glm_base = fit_glm(
        &x_base,
        &y_stress,
        &GlmConfig {
            family: Family::Binomial { trials: None },
            link: Link::Logit,
            ..Default::default()
        },
    )
    .expect("fdic logit base");
    let dl = delong_roc_test(
        &y_stress,
        &[glm_base.mu.clone(), glm_full.mu.clone()],
        0.95,
        None,
        false,
    )
    .expect("fdic delong");
    assert!(
        dl.aucs[1] > dl.aucs[0],
        "full portfolio model beats baseline AUC"
    );
    assert!(dl.pairwise[0].std_error > 0.0);

    // 2. Firth Penalized Logistic on rare severe stress (NPL > 5%, ~99 events)
    let firth = fit_firth_logistic(&x_full, &y_severe, &FirthConfig::default()).expect("firth");
    assert!(firth.converged);
    assert!(firth.beta.iter().all(|v| v.is_finite()));

    // 3. Tweedie (p=1.5) on zero-inflated continuous NPL % (512 exact zeros + positive tail)
    let tw = fit_glm(
        &x_full,
        &y_npl,
        &GlmConfig {
            family: Family::Tweedie { power: 1.5 },
            link: Link::Log,
            dispersion: Some(DispersionMethod::Pearson),
            ..Default::default()
        },
    )
    .expect("fdic tweedie");
    assert!(tw.converged);
    assert!(tw.dispersion > 0.0 && tw.dispersion.is_finite());

    // 4. State-clustered GEE (EXCH, 55 states, Texas cluster > 350 banks -> O(p^3) Woodbury/KC!)
    let gee = fit_gee(
        &x_full,
        &y_stress,
        &state_ids,
        &GeeConfig {
            family: Family::Binomial { trials: None },
            link: Link::Logit,
            corr: CorrStructure::Exchangeable,
            ..Default::default()
        },
    )
    .expect("fdic gee");
    assert!(gee.converged);
    assert!(gee.n_clusters >= 50);
    assert!(gee
        .se_mancl_derouen
        .iter()
        .all(|v| v.is_finite() && *v > 0.0));
    assert!(gee
        .se_kauermann_carroll
        .iter()
        .all(|v| v.is_finite() && *v > 0.0));
    assert!(gee
        .se_fay_graubard
        .iter()
        .all(|v| v.is_finite() && *v > 0.0));

    // 5. Ordinal Logit (4 NPL risk tiers) & Multinomial Logit (4 charter classes)
    let x_no_int = x_full.select_columns(&[1, 2, 3, 4, 5]);
    let ord = fit_ordinal_logit(&x_no_int, &y_ord, &OrdinalConfig::default()).expect("fdic ord");
    assert!(ord.converged);
    assert_eq!(ord.thresholds.len(), 3);
    assert!(ord.thresholds[0] < ord.thresholds[1] && ord.thresholds[1] < ord.thresholds[2]);

    let mn =
        fit_multinomial_logit(&x_full, &y_charter, &MultinomialConfig::default()).expect("fdic mn");
    assert!(mn.converged);
    assert_eq!(mn.beta.rows, 3);
}

#[test]
fn test_cms_fy2024_hospitals_gamma_nb2_and_crv() {
    let tbl = CsvTable::from_path(data_path("cms_hcris_fy2024_sth.csv")).expect("load cms");
    let x_cols = vec![
        "beds".to_string(),
        "teaching".to_string(),
        "rural".to_string(),
        "ownership".to_string(),
        "wage_fte".to_string(),
    ];
    let ext = tbl
        .extract(&CsvExtractSpec {
            y_col: "total_costs",
            x_cols: &x_cols,
            add_intercept: true,
            cluster_col: Some("state"),
            time_col: None,
            weights_col: None,
            offset_col: None,
        })
        .expect("extract cms");
    assert_eq!(ext.n_kept, 2977);

    // Transform beds -> log(beds), wage_fte -> log(wage_fte), total_costs -> $M
    let mut x = ext.x.clone();
    let mut y_m = Vec::with_capacity(ext.n_kept);
    let mut log_beds = Vec::with_capacity(ext.n_kept);
    for (r, &yr) in ext.y.iter().enumerate().take(x.rows) {
        let lb = x.get(r, 1).max(1.0).ln();
        let lw = x.get(r, 5).max(1.0).ln();
        x.set(r, 1, lb);
        x.set(r, 5, lw);
        log_beds.push(lb);
        y_m.push(yr / 1_000_000.0);
    }

    let cfg_gamma = GlmConfig {
        family: Family::Gamma,
        link: Link::Log,
        dispersion: Some(DispersionMethod::Pearson),
        ..Default::default()
    };
    let g_fit = fit_glm(&x, &y_m, &cfg_gamma).expect("cms gamma");
    assert!(g_fit.converged);
    assert!(
        g_fit.beta[1] > 0.70 && g_fit.beta[1] < 0.90,
        "empirical CMS FY2024 hospital cost elasticity wrt log(beds) ~ 0.797, got {}",
        g_fit.beta[1]
    );
    assert!(
        g_fit.beta[5] > 0.90 && g_fit.beta[5] < 1.10,
        "empirical CMS FY2024 cost elasticity wrt log(wage_fte) ~ 1.003, got {}",
        g_fit.beta[5]
    );

    let cids = ext.cluster_ids.expect("state clusters");
    let crv1 = compute_glm_vcov(&x, &y_m, &cfg_gamma, &g_fit, &VcovSpec::Crv1(cids.clone()))
        .expect("crv1");
    let crv2 = compute_glm_vcov(&x, &y_m, &cfg_gamma, &g_fit, &VcovSpec::Crv2(cids.clone()))
        .expect("crv2");
    let crv3 = compute_glm_vcov(&x, &y_m, &cfg_gamma, &g_fit, &VcovSpec::Crv3(cids)).expect("crv3");
    assert_eq!(crv1.n_clusters, Some(55));
    for j in 0..x.cols {
        assert!(crv3.std_errors[j] >= crv2.std_errors[j] * 0.99);
    }

    // Negative Binomial (NB2 MLE) on hospital discharges with offset(log(beds))
    let disc_ext = tbl
        .extract(&CsvExtractSpec {
            y_col: "discharges",
            x_cols: &[
                "teaching".to_string(),
                "rural".to_string(),
                "ownership".to_string(),
            ],
            add_intercept: true,
            cluster_col: None,
            time_col: None,
            weights_col: None,
            offset_col: None,
        })
        .expect("extract discharges");
    let nb_fit = fit_glm(
        &disc_ext.x,
        &disc_ext.y,
        &GlmConfig {
            family: Family::NegativeBinomial { alpha: None },
            link: Link::Log,
            offset: Some(log_beds),
            ..Default::default()
        },
    )
    .expect("cms nb2");
    assert!(nb_fit.converged);
    assert!(nb_fit.nb_alpha.unwrap_or(0.0) > 0.05);
}

#[test]
fn test_thall_vail_epilepsy_longitudinal_gee_all_structures() {
    let tbl = CsvTable::from_path(data_path("epil_thall_vail.csv")).expect("load epil");
    let ci_y = tbl.column_index("y").expect("y");
    let ci_trt = tbl.column_index("trt").expect("trt");
    let ci_lbase = tbl.column_index("lbase").expect("lbase");
    let ci_lage = tbl.column_index("lage").expect("lage");
    let ci_v4 = tbl.column_index("V4").expect("V4");
    let ci_subj = tbl.column_index("subject").expect("subject");
    let ci_per = tbl.column_index("period").expect("period");

    let mut x_rows = Vec::new();
    let mut y_vec = Vec::new();
    let mut subj = Vec::new();
    let mut per = Vec::new();
    for row in &tbl.rows {
        let trt_ind = if row[ci_trt] == "progabide" { 1.0 } else { 0.0 };
        let lbase: f64 = row[ci_lbase].parse().expect("lbase");
        let lage: f64 = row[ci_lage].parse().expect("lage");
        let v4: f64 = row[ci_v4].parse().expect("v4");
        let yv: f64 = row[ci_y].parse().expect("y");
        let sid: i64 = row[ci_subj].parse().expect("subj");
        let pid: i64 = row[ci_per].parse().expect("period");
        x_rows.push(vec![1.0, trt_ind, lbase, lage, v4]);
        y_vec.push(yv);
        subj.push(sid);
        per.push(pid);
    }
    let x = Mat::from_rows(&x_rows).expect("epil x");
    assert_eq!(x.rows, 236);

    for corr in [
        CorrStructure::Independence,
        CorrStructure::Exchangeable,
        CorrStructure::Ar1,
        CorrStructure::MDependent(2),
        CorrStructure::Unstructured,
    ] {
        let res = fit_gee(
            &x,
            &y_vec,
            &subj,
            &GeeConfig {
                family: Family::Poisson,
                link: Link::Log,
                corr,
                time: Some(per.clone()),
                ..Default::default()
            },
        )
        .expect("epil gee");
        assert!(res.converged, "epil GEE {:?} failed to converge", corr);
        assert_eq!(res.n_clusters, 59);
        assert!(res.qic.is_finite() && res.qicu.is_finite());
        for j in 0..x.cols {
            assert!(res.se_mancl_derouen[j] > res.se_sandwich[j]);
            assert!(res.se_kauermann_carroll[j] > res.se_sandwich[j]);
            assert!(res.se_fay_graubard[j] > res.se_sandwich[j]);
        }
    }
}
