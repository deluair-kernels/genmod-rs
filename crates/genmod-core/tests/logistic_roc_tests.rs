use genmod_core::{
    delong_roc_test, firth_profile_likelihood_cis, fit_exact_logistic, fit_firth_logistic,
    fit_multinomial_logit, fit_ordinal_logit, ExactLogisticConfig, FirthConfig, Mat,
    MultinomialConfig, OrdinalConfig,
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
}

#[test]
fn test_firth_separation_and_profile_ci() {
    // Complete / quasi-complete separation dataset (standard MLE blows up to +inf)
    let rows = vec![
        vec![1.0, 0.0, 0.1],
        vec![1.0, 0.0, 0.4],
        vec![1.0, 0.0, 0.9],
        vec![1.0, 0.0, 1.2],
        vec![1.0, 0.0, 1.5],
        vec![1.0, 0.0, 1.8],
        vec![1.0, 1.0, 0.2],
        vec![1.0, 1.0, 0.6],
        vec![1.0, 1.0, 1.1],
        vec![1.0, 1.0, 1.6],
    ];
    let y = vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0];
    let x = Mat::from_rows(&rows).expect("x");

    let cfg = FirthConfig::default();
    let res = fit_firth_logistic(&x, &y, &cfg).expect("firth");
    assert!(res.converged);
    for &b in &res.beta {
        assert!(b.is_finite() && b.abs() < 10.0);
    }
    // Check exact Firth score equation U*(beta) = 0
    let mut score = vec![0.0; 3];
    for (i, &yi) in y.iter().enumerate() {
        let adj = (yi - res.mu[i]) + res.hat_diag[i] * (0.5 - res.mu[i]);
        for (j, s_j) in score.iter_mut().enumerate() {
            *s_j += adj * x.get(i, j);
        }
    }
    for s_j in score {
        assert!(s_j.abs() < 1e-8);
    }

    let cis = firth_profile_likelihood_cis(&x, &y, &cfg, &res, 0.95).expect("firth profile ci");
    for (j, &(lo, hi)) in cis.iter().enumerate() {
        assert!(lo < res.beta[j] && res.beta[j] < hi);
    }

    // Verify Firth LR reduced-model warm-start matches independent cold-start fit on X[:, -j]
    let p = x.cols;
    let n = x.rows;
    for j in 0..p {
        let mut x_red = Mat::zeros(n, p - 1);
        for i in 0..n {
            let mut c_out = 0;
            for c in 0..p {
                if c != j {
                    x_red.set(i, c_out, x.get(i, c));
                    c_out += 1;
                }
            }
        }
        let red_cold = fit_firth_logistic(&x_red, &y, &cfg).expect("cold reduced firth");
        let expected_lr = 2.0 * (res.penalized_log_likelihood - red_cold.penalized_log_likelihood);
        assert!(
            (res.lr_chi2[j] - expected_lr).abs() < 1e-8,
            "Firth LR mismatch at col {j}: {} vs {expected_lr}",
            res.lr_chi2[j]
        );
    }
}

#[test]
fn test_exact_logistic_matches_bruteforce_enumeration() {
    // 12 observations: exact brute-force 2^12 = 4096 enumeration to verify Hirji-Mehta-Patel DP
    let rows = vec![
        vec![1.0, 0.0, 0.0],
        vec![1.0, 0.0, 0.0],
        vec![1.0, 0.0, 1.0],
        vec![1.0, 0.0, 1.0],
        vec![1.0, 1.0, 0.0],
        vec![1.0, 1.0, 0.0],
        vec![1.0, 1.0, 1.0],
        vec![1.0, 1.0, 1.0],
        vec![1.0, 2.0, 0.0],
        vec![1.0, 2.0, 1.0],
        vec![1.0, 2.0, 1.0],
        vec![1.0, 2.0, 1.0],
    ];
    let y = vec![0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0];
    let x = Mat::from_rows(&rows).expect("x");

    let res = fit_exact_logistic(
        &x,
        &y,
        &ExactLogisticConfig {
            test_cols: vec![1],
            ..Default::default()
        },
    )
    .expect("exact logistic");
    let term = &res.terms[0];

    // Brute-force enumerate all 4096 binary vectors matching nuisance stats (col 0, col 2)
    let n = y.len();
    let t0_obs: i64 = y.iter().map(|&v| v as i64).sum();
    let t2_obs: i64 = (0..n).map(|i| (y[i] as i64) * (rows[i][2] as i64)).sum();
    let t1_obs: i64 = (0..n).map(|i| (y[i] as i64) * (rows[i][1] as i64)).sum();

    let mut counts = std::collections::BTreeMap::<i64, usize>::new();
    for mask in 0..(1_usize << n) {
        let mut t0 = 0_i64;
        let mut t1 = 0_i64;
        let mut t2 = 0_i64;
        for (i, row) in rows.iter().enumerate() {
            if (mask >> i) & 1 == 1 {
                t0 += row[0] as i64;
                t1 += row[1] as i64;
                t2 += row[2] as i64;
            }
        }
        if t0 == t0_obs && t2 == t2_obs {
            *counts.entry(t1).or_insert(0) += 1;
        }
    }
    let tot_cnt: usize = counts.values().sum();
    let p_obs = (counts[&t1_obs] as f64) / (tot_cnt as f64);
    let mut bf_exact_p = 0.0;
    let mut bf_mid_p = 0.0;
    for &c in counts.values() {
        let p = (c as f64) / (tot_cnt as f64);
        if p < p_obs - 1e-13 {
            bf_exact_p += p;
            bf_mid_p += p;
        } else if (p - p_obs).abs() <= 1e-13 {
            bf_exact_p += p;
            bf_mid_p += 0.5 * p;
        }
    }

    assert!((term.prob_test_p - p_obs).abs() < 1e-12);
    assert!((term.exact_p_value - bf_exact_p).abs() < 1e-12);
    assert!((term.mid_p_value - bf_mid_p).abs() < 1e-12);
    assert_eq!(term.support_size, counts.len());
    assert!(!term.is_mue);
    assert!(term.beta > 0.0);
    assert!(term.exact_ci.0.expect("lo") < term.beta && term.beta < term.exact_ci.1.expect("hi"));
}

#[test]
fn test_ordinal_po_ppo_and_multinomial() {
    let mut rng = Lcg(555666);
    let n = 600;
    let mut rows = Vec::with_capacity(n);
    let mut rows_ppo = Vec::with_capacity(n);
    let mut y_po = Vec::with_capacity(n);
    let mut y_ppo = Vec::with_capacity(n);
    let mut y_mn = Vec::with_capacity(n);

    // True PO thresholds: [-1.0, 0.5, 1.8], beta: [0.9, -0.5]
    for _ in 0..n {
        let x1 = rng.normal();
        let x2 = rng.normal();
        rows.push(vec![x1, x2]);
        let eta = 0.9 * x1 - 0.5 * x2;
        let u = rng.uniform();
        let logit_u = (u / (1.0 - u)).ln();
        let lat = eta + logit_u;
        let cat_po = if lat <= -1.0 {
            0
        } else if lat <= 0.5 {
            1
        } else if lat <= 1.8 {
            2
        } else {
            3
        };
        y_po.push(cat_po);

        // PPO: x1_b in [-1.4, 1.4] has unequal slopes [0.1, 0.7, 1.3] with well-separated thresholds [-1.8, 0.4, 2.6]
        let x1_b = x1.clamp(-1.4, 1.4);
        rows_ppo.push(vec![x1_b, x2]);
        let f0 = 1.0 / (1.0 + (-(-1.8 - (0.1 * x1_b - 0.5 * x2))).exp());
        let f1 = 1.0 / (1.0 + (-(0.4 - (0.7 * x1_b - 0.5 * x2))).exp());
        let f2 = 1.0 / (1.0 + (-(2.6 - (1.3 * x1_b - 0.5 * x2))).exp());
        let u2 = rng.uniform();
        let cat_ppo = if u2 < f0 {
            0
        } else if u2 < f1 {
            1
        } else if u2 < f2 {
            2
        } else {
            3
        };
        y_ppo.push(cat_ppo);

        // Multinomial 3-class (with intercept in separate design below)
        let e1 = (0.3 + 0.8 * x1 - 0.4 * x2).exp();
        let e2 = (-0.2 - 0.6 * x1 + 0.9 * x2).exp();
        let denom = 1.0 + e1 + e2;
        let u3 = rng.uniform();
        y_mn.push(if u3 < 1.0 / denom {
            0
        } else if u3 < (1.0 + e1) / denom {
            1
        } else {
            2
        });
    }

    let x_ord = Mat::from_rows(&rows).expect("x_ord");
    let x_ppo = Mat::from_rows(&rows_ppo).expect("x_ppo");
    let po_res = fit_ordinal_logit(&x_ord, &y_po, &OrdinalConfig::default()).expect("po");
    assert!(po_res.converged);
    assert!((po_res.common_beta[0] - 0.9).abs() < 0.2);
    assert!((po_res.common_beta[1] + 0.5).abs() < 0.2);
    assert!(po_res.po_score_p.expect("score p") > 0.01);

    let ppo_viol = fit_ordinal_logit(&x_ppo, &y_ppo, &OrdinalConfig::default()).expect("po on ppo");
    assert!(ppo_viol.po_score_p.expect("score p") < 0.01);

    let ppo_res = fit_ordinal_logit(
        &x_ppo,
        &y_ppo,
        &OrdinalConfig {
            unequal_slopes: vec![0],
            ..Default::default()
        },
    )
    .expect("ppo");
    assert!(ppo_res.converged);
    assert!(ppo_res.unequal_beta.get(2, 0) > ppo_res.unequal_beta.get(0, 0) + 0.6);

    let mut mn_rows = Vec::with_capacity(n);
    for r in &rows {
        mn_rows.push(vec![1.0, r[0], r[1]]);
    }
    let x_mn = Mat::from_rows(&mn_rows).expect("x_mn");
    let mn0 = fit_multinomial_logit(&x_mn, &y_mn, &MultinomialConfig::default()).expect("mn0");
    assert!(mn0.converged);
    assert!((mn0.beta.get(0, 1) - 0.8).abs() < 0.25);
    assert!((mn0.beta.get(1, 2) - 0.9).abs() < 0.25);

    // Changing ref_category leaves log-likelihood invariant
    let mn2 = fit_multinomial_logit(
        &x_mn,
        &y_mn,
        &MultinomialConfig {
            ref_category: 2,
            ..Default::default()
        },
    )
    .expect("mn2");
    assert!((mn0.log_likelihood - mn2.log_likelihood).abs() < 1e-10);
}

#[test]
fn test_delong_roc_matches_bruteforce_with_ties() {
    let y = vec![
        1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0,
    ];
    // Include deliberate ties across multiple predictors
    let predictors = vec![
        vec![
            0.9, 0.2, 0.8, 0.7, 0.2, 0.4, 0.7, 0.1, 0.6, 0.5, 0.85, 0.3, 0.95, 0.4, 0.2, 0.75,
        ],
        vec![
            0.7, 0.3, 0.6, 0.8, 0.3, 0.5, 0.6, 0.2, 0.4, 0.6, 0.7, 0.25, 0.8, 0.35, 0.3, 0.65,
        ],
        vec![
            0.5, 0.5, 0.6, 0.4, 0.5, 0.5, 0.5, 0.4, 0.6, 0.5, 0.55, 0.45, 0.65, 0.5, 0.4, 0.5,
        ],
    ];

    let res = delong_roc_test(&y, &predictors, 0.95, None, true).expect("delong");

    // Brute-force O(N1 * N0) DeLong structural components
    let pos: Vec<usize> = y
        .iter()
        .enumerate()
        .filter_map(|(i, &v)| if v > 0.5 { Some(i) } else { None })
        .collect();
    let neg: Vec<usize> = y
        .iter()
        .enumerate()
        .filter_map(|(i, &v)| if v < 0.5 { Some(i) } else { None })
        .collect();
    let n1 = pos.len();
    let n0 = neg.len();

    let mut bf_aucs = Vec::new();
    let mut bf_v10 = Vec::new();
    let mut bf_v01 = Vec::new();
    for pred in &predictors {
        let mut v10 = vec![0.0; n1];
        let mut v01 = vec![0.0; n0];
        for (a, &ip) in pos.iter().enumerate() {
            for (b, &jn) in neg.iter().enumerate() {
                let psi = if pred[ip] > pred[jn] {
                    1.0
                } else if pred[ip] == pred[jn] {
                    0.5
                } else {
                    0.0
                };
                v10[a] += psi / (n0 as f64);
                v01[b] += psi / (n1 as f64);
            }
        }
        let auc = v10.iter().sum::<f64>() / (n1 as f64);
        bf_aucs.push(auc);
        bf_v10.push(v10);
        bf_v01.push(v01);
    }

    for r in 0..3 {
        assert!((res.aucs[r] - bf_aucs[r]).abs() < 1e-14);
        for s in 0..3 {
            let s10: f64 = (0..n1)
                .map(|i| (bf_v10[r][i] - bf_aucs[r]) * (bf_v10[s][i] - bf_aucs[s]))
                .sum::<f64>()
                / ((n1 * (n1 - 1)) as f64);
            let s01: f64 = (0..n0)
                .map(|j| (bf_v01[r][j] - bf_aucs[r]) * (bf_v01[s][j] - bf_aucs[s]))
                .sum::<f64>()
                / ((n0 * (n0 - 1)) as f64);
            assert!((res.cov.get(r, s) - (s10 + s01)).abs() < 1e-14);
        }
    }
    assert_eq!(res.pairwise.len(), 3);
    assert!(res.contrast.is_some());
}
