use genmod_core::{
    fit_alr, fit_gee, fit_glm, fit_wgee, fit_zero_inflated, glm_profile_likelihood_cis,
    math::chi2_ppf, AlrConfig, CorrStructure, DispersionMethod, Family, GeeConfig, GlmConfig, Link,
    Mat, WgeeWeights, ZeroInflatedConfig, ZeroInflatedKind, ZeroLink,
};

struct Lcg(u64);

impl Lcg {
    fn next_u64(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0
    }
    fn uniform(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) / ((1_u64 << 53) as f64)
    }
    fn normal(&mut self) -> f64 {
        let u1 = self.uniform().max(1e-12);
        let u2 = self.uniform();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }
    fn poisson(&mut self, lambda: f64) -> usize {
        let l = (-lambda).exp();
        let mut k = 0;
        let mut p = 1.0;
        loop {
            k += 1;
            p *= self.uniform();
            if p <= l {
                return k - 1;
            }
        }
    }
    fn gamma_var(&mut self, shape: f64, scale: f64) -> f64 {
        // Marsaglia & Tsang for shape >= 1
        let d = shape - 1.0 / 3.0;
        let c = 1.0 / (9.0 * d).sqrt();
        loop {
            let x = self.normal();
            let v = (1.0 + c * x).powi(3);
            if v > 0.0 {
                let u = self.uniform().max(1e-15);
                if u.ln() < 0.5 * x * x + d * (1.0 - v + v.ln()) {
                    return d * v * scale;
                }
            }
        }
    }
}

#[test]
fn test_glm_families_and_profile_ci() {
    let mut rng = Lcg(2026123101);
    let n = 400;
    let mut rows = Vec::with_capacity(n);
    let mut y_gauss = Vec::with_capacity(n);
    let mut y_pois = Vec::with_capacity(n);
    let mut off_pois = Vec::with_capacity(n);
    let mut y_gamma = Vec::with_capacity(n);
    let mut y_binom = Vec::with_capacity(n);
    let mut trials_binom = Vec::with_capacity(n);

    for _ in 0..n {
        let x1 = rng.normal();
        let x2 = rng.normal();
        rows.push(vec![1.0, x1, x2]);

        let eta_g = 1.5 - 0.8 * x1 + 0.4 * x2;
        y_gauss.push(eta_g + 0.5 * rng.normal());

        let off = 0.2 * rng.normal();
        off_pois.push(off);
        let mu_p = (0.6 + 0.5 * x1 - 0.3 * x2 + off).exp();
        y_pois.push(rng.poisson(mu_p) as f64);

        let mu_gm = (0.8 + 0.3 * x1 - 0.2 * x2).exp();
        let shape = 5.0;
        y_gamma.push(rng.gamma_var(shape, mu_gm / shape));

        let p_b = 1.0 / (1.0 + (-(-0.2 + 0.9 * x1 - 0.6 * x2)).exp());
        let tr = 10;
        let mut succ = 0;
        for _ in 0..tr {
            if rng.uniform() < p_b {
                succ += 1;
            }
        }
        y_binom.push(succ as f64);
        trials_binom.push(tr as f64);
    }

    let x = Mat::from_rows(&rows).expect("valid matrix");

    let g_fit = fit_glm(
        &x,
        &y_gauss,
        &GlmConfig {
            family: Family::Gaussian,
            link: Link::Identity,
            ..Default::default()
        },
    )
    .expect("gaussian glm");
    assert!(g_fit.converged);
    assert!((g_fit.beta[0] - 1.5).abs() < 0.1);
    assert!((g_fit.beta[1] + 0.8).abs() < 0.1);

    let p_fit = fit_glm(
        &x,
        &y_pois,
        &GlmConfig {
            family: Family::Poisson,
            link: Link::Log,
            offset: Some(off_pois.clone()),
            ..Default::default()
        },
    )
    .expect("poisson glm");
    assert!(p_fit.converged);
    assert!((p_fit.beta[0] - 0.6).abs() < 0.15);
    assert!((p_fit.beta[1] - 0.5).abs() < 0.1);

    let cis = glm_profile_likelihood_cis(
        &x,
        &y_pois,
        &GlmConfig {
            family: Family::Poisson,
            link: Link::Log,
            offset: Some(off_pois),
            ..Default::default()
        },
        &p_fit,
        0.95,
    )
    .expect("profile cis");
    for (j, &(lo, hi)) in cis.iter().enumerate() {
        assert!(lo < p_fit.beta[j] && p_fit.beta[j] < hi);
    }
    let _ = chi2_ppf(0.95, 1.0).expect("chi2");

    let gm_fit = fit_glm(
        &x,
        &y_gamma,
        &GlmConfig {
            family: Family::Gamma,
            link: Link::Log,
            dispersion: Some(DispersionMethod::Mle),
            ..Default::default()
        },
    )
    .expect("gamma mle glm");
    assert!(gm_fit.converged);
    assert!((gm_fit.beta[1] - 0.3).abs() < 0.1);
    assert!((gm_fit.dispersion - 0.2).abs() < 0.06);

    let b_fit = fit_glm(
        &x,
        &y_binom,
        &GlmConfig {
            family: Family::Binomial {
                trials: Some(trials_binom),
            },
            link: Link::Logit,
            ..Default::default()
        },
    )
    .expect("binomial trials glm");
    assert!(b_fit.converged);
    assert!((b_fit.beta[1] - 0.9).abs() < 0.12);
}

#[test]
fn test_negbin_tweedie_and_inverse_gaussian() {
    let mut rng = Lcg(987654321);
    let n = 500;
    let mut rows = Vec::with_capacity(n);
    let mut y_nb = Vec::with_capacity(n);
    let mut y_tw = Vec::with_capacity(n);
    let mut y_ig = Vec::with_capacity(n);

    let alpha_true = 0.5;
    let theta_true = 1.0 / alpha_true;

    for _ in 0..n {
        let x1 = rng.normal();
        rows.push(vec![1.0, x1]);
        let mu = (0.8 + 0.6 * x1).exp();
        let lam = rng.gamma_var(theta_true, mu / theta_true);
        y_nb.push(rng.poisson(lam) as f64);

        // Tweedie p=1.5 compound Poisson-Gamma:
        let phi_tw = 0.6;
        let p_tw = 1.5;
        let mu_tw = (0.5 + 0.4 * x1).exp();
        let lam_c = mu_tw.powf(2.0 - p_tw) / (phi_tw * (2.0 - p_tw));
        let k_pois = rng.poisson(lam_c);
        let gamma_alpha = (2.0 - p_tw) / (p_tw - 1.0);
        let gamma_scale = phi_tw * (p_tw - 1.0) * mu_tw.powf(p_tw - 1.0);
        let mut s_tw = 0.0;
        if k_pois > 0 {
            s_tw = rng.gamma_var(k_pois as f64 * gamma_alpha, gamma_scale);
        }
        y_tw.push(s_tw);

        // Inverse-Gaussian via Michael-Schucany-Haas:
        let mu_ig = (0.4 + 0.3 * x1).exp();
        let lam_ig = 4.0; // dispersion = 1/4 = 0.25
        let z = rng.normal();
        let v = z * z;
        let x_ig = mu_ig + (mu_ig * mu_ig * v) / (2.0 * lam_ig)
            - (mu_ig / (2.0 * lam_ig)) * (4.0 * mu_ig * lam_ig * v + mu_ig * mu_ig * v * v).sqrt();
        let prob = mu_ig / (mu_ig + x_ig);
        let val_ig = if rng.uniform() <= prob {
            x_ig
        } else {
            (mu_ig * mu_ig) / x_ig
        };
        y_ig.push(val_ig.max(1e-6));
    }

    let x = Mat::from_rows(&rows).expect("x");

    let nb_fit = fit_glm(
        &x,
        &y_nb,
        &GlmConfig {
            family: Family::NegativeBinomial { alpha: None },
            link: Link::Log,
            ..Default::default()
        },
    )
    .expect("nb2 mle");
    assert!(nb_fit.converged);
    assert!((nb_fit.beta[1] - 0.6).abs() < 0.12);
    assert!((nb_fit.nb_alpha.expect("alpha") - alpha_true).abs() < 0.2);

    let tw_fit = fit_glm(
        &x,
        &y_tw,
        &GlmConfig {
            family: Family::Tweedie { power: 1.5 },
            link: Link::Log,
            dispersion: Some(DispersionMethod::Mle),
            ..Default::default()
        },
    )
    .expect("tweedie mle");
    assert!(tw_fit.converged);
    assert!((tw_fit.beta[1] - 0.4).abs() < 0.12);
    assert!((tw_fit.dispersion - 0.6).abs() < 0.15);

    let ig_fit = fit_glm(
        &x,
        &y_ig,
        &GlmConfig {
            family: Family::InverseGaussian,
            link: Link::Log,
            dispersion: Some(DispersionMethod::Mle),
            ..Default::default()
        },
    )
    .expect("inverse gaussian mle");
    assert!(ig_fit.converged);
    assert!((ig_fit.beta[1] - 0.3).abs() < 0.15);
    assert!((ig_fit.dispersion - 0.25).abs() < 0.08);
}

#[test]
fn test_zip_and_zinb_recovery_and_vuong() {
    let mut rng = Lcg(424242);
    let n = 800;
    let mut rows = Vec::with_capacity(n);
    let mut y_zip = Vec::with_capacity(n);
    let mut y_zinb = Vec::with_capacity(n);

    for _ in 0..n {
        let x1 = rng.normal();
        rows.push(vec![1.0, x1]);
        let pi = 1.0 / (1.0 + (-(-0.8 + 1.1 * x1)).exp());
        let mu = (1.1 + 0.5 * x1).exp();
        if rng.uniform() < pi {
            y_zip.push(0.0);
            y_zinb.push(0.0);
        } else {
            y_zip.push(rng.poisson(mu) as f64);
            let lam = rng.gamma_var(2.0, mu / 2.0);
            y_zinb.push(rng.poisson(lam) as f64);
        }
    }

    let x = Mat::from_rows(&rows).expect("x");

    let zip_fit = fit_zero_inflated(
        &x,
        &x,
        &y_zip,
        &ZeroInflatedConfig {
            kind: ZeroInflatedKind::Zip,
            zero_link: ZeroLink::Logit,
            ..Default::default()
        },
    )
    .expect("zip fit");
    assert!(zip_fit.converged);
    assert!((zip_fit.beta_count[0] - 1.1).abs() < 0.15);
    assert!((zip_fit.beta_count[1] - 0.5).abs() < 0.12);
    assert!((zip_fit.gamma_zero[0] + 0.8).abs() < 0.25);
    assert!((zip_fit.gamma_zero[1] - 1.1).abs() < 0.25);
    assert!(zip_fit.vuong_z > 5.0);

    let zinb_fit = fit_zero_inflated(
        &x,
        &x,
        &y_zinb,
        &ZeroInflatedConfig {
            kind: ZeroInflatedKind::Zinb,
            zero_link: ZeroLink::Logit,
            ..Default::default()
        },
    )
    .expect("zinb fit");
    assert!(zinb_fit.converged);
    assert!((zinb_fit.beta_count[1] - 0.5).abs() < 0.2);
    assert!(zinb_fit.alpha.expect("alpha") > 0.2);
    assert!(zinb_fit.vuong_z > 2.0);
}

#[test]
fn test_gee_all_structures_small_sample_ses_alr_and_wgee() {
    let mut rng = Lcg(777888);
    let k_clusters = 16;
    let t_len = 5;
    let mut rows = Vec::new();
    let mut y = Vec::new();
    let mut cids = Vec::new();
    let mut times = Vec::new();

    // Cluster-randomized trial with AR(1) Gaussian errors
    for c in 0..k_clusters {
        let trt = if c % 2 == 0 { 1.0 } else { 0.0 };
        let mut prev_e = rng.normal();
        for t in 0..t_len {
            let tf = t as f64;
            rows.push(vec![1.0, trt, tf * 0.2]);
            let e = if t == 0 {
                prev_e
            } else {
                0.65 * prev_e + (1.0 - 0.65_f64.powi(2)).sqrt() * rng.normal()
            };
            prev_e = e;
            y.push(1.0 + 0.8 * trt + 0.3 * tf * 0.2 + e);
            cids.push(c as i64);
            times.push(t as i64);
        }
    }
    let x = Mat::from_rows(&rows).expect("x");

    for corr in [
        CorrStructure::Independence,
        CorrStructure::Exchangeable,
        CorrStructure::Ar1,
        CorrStructure::MDependent(2),
        CorrStructure::Unstructured,
    ] {
        let res = fit_gee(
            &x,
            &y,
            &cids,
            &GeeConfig {
                family: Family::Gaussian,
                link: Link::Identity,
                corr,
                time: Some(times.clone()),
                ..Default::default()
            },
        )
        .expect("gee fit");
        assert!(res.converged);
        assert!(res.qic.is_finite() && res.qicu.is_finite());
        // Small-sample ordering on cluster-level covariate (col 1): MD >= KC >= LZ
        assert!(res.se_mancl_derouen[1] >= res.se_kauermann_carroll[1] - 1e-12);
        assert!(res.se_kauermann_carroll[1] >= res.se_sandwich[1] - 1e-12);
        assert!(res.se_fay_graubard[1] >= res.se_sandwich[1] - 1e-12);
    }

    // ALR on correlated binary clusters
    let mut bin_rows = Vec::new();
    let mut bin_y = Vec::new();
    let mut bin_cids = Vec::new();
    for c in 0..80 {
        let z_c = 1.1 * rng.normal(); // shared random intercept inducing positive pairwise OR
        for t in 0..4 {
            let x1 = rng.normal();
            bin_rows.push(vec![1.0, x1]);
            let p = 1.0 / (1.0 + (-(-0.3 + 0.7 * x1 + z_c)).exp());
            bin_y.push(if rng.uniform() < p { 1.0 } else { 0.0 });
            bin_cids.push(c as i64);
            let _ = t;
        }
    }
    let xb = Mat::from_rows(&bin_rows).expect("xb");
    type PairDesignFn = fn(i64, usize, usize) -> Vec<f64>;
    let no_fn: Option<PairDesignFn> = None;
    let alr = fit_alr(&xb, &bin_y, &bin_cids, &AlrConfig::default(), no_fn).expect("alr");
    assert!(alr.converged);
    assert!(alr.alpha[0] > 0.3);
    assert!(alr.odds_ratio_0 > 1.35);

    // WGEE under informative MAR dropout
    let mut w_rows = Vec::new();
    let mut w_y = Vec::new();
    let mut w_cids = Vec::new();
    let mut w_time = Vec::new();
    let mut w_obs = Vec::new();
    let mut drop_rows = Vec::new();
    for c in 0..250 {
        let trt = if c % 2 == 0 { 1.0 } else { 0.0 };
        let b_i = rng.normal();
        let mut prev_y = 0.0_f64;
        let mut still_in = true;
        for t in 0..3 {
            let y_true = 0.5 + 1.0 * trt + 0.4 * (t as f64) + b_i + 0.4 * rng.normal();
            let p_drop = if t == 0 {
                0.0
            } else {
                1.0 / (1.0 + (-(-1.2 + 0.8 * prev_y)).exp())
            };
            if t > 0 && still_in && rng.uniform() < p_drop {
                still_in = false;
            }
            w_rows.push(vec![1.0, trt, t as f64]);
            w_y.push(if still_in { y_true } else { 0.0 });
            w_cids.push(c as i64);
            w_time.push(t as i64);
            w_obs.push(still_in);
            drop_rows.push(vec![1.0, prev_y]);
            prev_y = y_true;
        }
    }
    let xw = Mat::from_rows(&w_rows).expect("xw");
    let dx = Mat::from_rows(&drop_rows).expect("dx");
    let wgee = fit_wgee(
        &xw,
        &w_y,
        &w_cids,
        &WgeeWeights::Propensity {
            observed: w_obs,
            dropout_x: dx,
            time: w_time,
            stabilized: true,
        },
        &GeeConfig {
            family: Family::Gaussian,
            link: Link::Identity,
            corr: CorrStructure::Independence,
            ..Default::default()
        },
    )
    .expect("wgee");
    assert!(wgee.gee.converged);
    assert!(wgee.dropout_gamma.as_ref().expect("gamma")[1] > 0.4);
    assert!((wgee.gee.beta[1] - 1.0).abs() < 0.3);
}

#[test]
fn test_error_handling_guards() {
    let x = Mat::from_rows(&[vec![1.0, 2.0], vec![1.0, 3.0]]).expect("x");
    assert!(fit_glm(&x, &[1.0], &GlmConfig::default()).is_err());
    assert!(fit_glm(
        &x,
        &[-1.0, 2.0],
        &GlmConfig {
            family: Family::Poisson,
            ..Default::default()
        }
    )
    .is_err());
    assert!(fit_glm(
        &x,
        &[0.0, 1.0],
        &GlmConfig {
            family: Family::Gamma,
            ..Default::default()
        }
    )
    .is_err());
}

#[test]
fn test_gaussian_weighted_fixed_dispersion_profile_cis_and_wgee_small_sample_ses() {
    // 1. Weighted + Fixed dispersion Gaussian profile CIs for p > 1 must match exact normal CI:
    //    beta_hat[j] +/- z_{0.975} * sqrt(phi * (X^T W X)^{-1}_{jj})
    let rows = vec![
        vec![1.0, -1.2, 0.4],
        vec![1.0, -0.5, -0.8],
        vec![1.0, 0.1, 1.1],
        vec![1.0, 0.6, -0.3],
        vec![1.0, 1.3, 0.7],
        vec![1.0, 1.9, -1.0],
        vec![1.0, -0.9, 0.2],
        vec![1.0, 0.4, 0.9],
    ];
    let y = vec![0.4, 0.8, 2.2, 1.7, 3.0, 2.6, 0.7, 2.3];
    let weights = vec![1.0, 2.0, 1.5, 3.0, 0.8, 2.2, 1.2, 2.5];
    let fixed_phi = 0.35;
    let x = Mat::from_rows(&rows).expect("x");

    let cfg = GlmConfig {
        family: Family::Gaussian,
        link: Link::Identity,
        dispersion: Some(DispersionMethod::Fixed(fixed_phi)),
        weights: Some(weights.clone()),
        ..Default::default()
    };
    let fit = fit_glm(&x, &y, &cfg).expect("weighted fixed gaussian");
    assert!((fit.dispersion - fixed_phi).abs() < 1e-15);

    let cis =
        glm_profile_likelihood_cis(&x, &y, &cfg, &fit, 0.95).expect("weighted fixed profile cis");
    let z975 = genmod_core::math::norm_ppf(0.975).expect("z975");
    for (j, &(lo, hi)) in cis.iter().enumerate() {
        let exact_lo = fit.beta[j] - z975 * fit.std_errors[j];
        let exact_hi = fit.beta[j] + z975 * fit.std_errors[j];
        assert!(
            (lo - exact_lo).abs() < 1e-9 && (hi - exact_hi).abs() < 1e-9,
            "Gaussian fixed-disp weighted profile CI mismatch at {j}: ({lo}, {hi}) vs ({exact_lo}, {exact_hi})"
        );
    }

    // 2. WGEE non-unit weights small-sample SE consistency & positive-scaling invariance
    let mut w_rows = Vec::new();
    let mut w_y = Vec::new();
    let mut w_cids = Vec::new();
    let mut w_time = Vec::new();
    let mut w_direct = Vec::new();
    let mut rng = Lcg(314159);
    for c in 0..14 {
        let trt = if c % 2 == 0 { 1.0 } else { 0.0 };
        let b_c = 0.5 * rng.normal();
        for t in 0..4 {
            let x1 = rng.normal();
            w_rows.push(vec![1.0, trt, x1]);
            w_y.push(0.7 + 0.9 * trt + 0.4 * x1 + b_c + 0.5 * rng.normal());
            w_cids.push(c as i64);
            w_time.push(t as i64);
            w_direct.push(1.0 + 0.4 * (t as f64) + 0.2 * trt);
        }
    }
    let xw = Mat::from_rows(&w_rows).expect("xw");
    let gee_cfg = GeeConfig {
        family: Family::Gaussian,
        link: Link::Identity,
        corr: CorrStructure::Exchangeable,
        time: Some(w_time),
        ..Default::default()
    };
    let w1 = fit_wgee(
        &xw,
        &w_y,
        &w_cids,
        &WgeeWeights::Direct(w_direct.clone()),
        &gee_cfg,
    )
    .expect("wgee base");
    let scaled_direct: Vec<f64> = w_direct.iter().map(|&w| 3.5 * w).collect();
    let w2 = fit_wgee(
        &xw,
        &w_y,
        &w_cids,
        &WgeeWeights::Direct(scaled_direct),
        &gee_cfg,
    )
    .expect("wgee scaled");

    for j in 0..3 {
        assert!(w1.gee.se_mancl_derouen[j] >= w1.gee.se_kauermann_carroll[j] - 1e-12);
        assert!(w1.gee.se_kauermann_carroll[j] >= w1.gee.se_sandwich[j] - 1e-12);
        assert!((w1.gee.beta[j] - w2.gee.beta[j]).abs() < 1e-12);
        assert!((w1.gee.se_sandwich[j] - w2.gee.se_sandwich[j]).abs() < 1e-12);
        assert!((w1.gee.se_mancl_derouen[j] - w2.gee.se_mancl_derouen[j]).abs() < 1e-12);
        assert!((w1.gee.se_kauermann_carroll[j] - w2.gee.se_kauermann_carroll[j]).abs() < 1e-12);
        assert!((w1.gee.se_fay_graubard[j] - w2.gee.se_fay_graubard[j]).abs() < 1e-12);
    }
}
