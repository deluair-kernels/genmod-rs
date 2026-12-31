//! Command-line interface for `genmod-core`.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

use genmod_core::{
    binary_fit_metrics, compute_glm_vcov, delong_roc_test, firth_profile_likelihood_cis, fit_alr,
    fit_exact_logistic, fit_firth_logistic, fit_gee, fit_glm, fit_multinomial_logit,
    fit_ordinal_logit, fit_wgee, fit_zero_inflated, glm_profile_likelihood_cis,
    hosmer_lemeshow_test, AlrConfig, CorrStructure, CsvExtractSpec, CsvTable, DispersionMethod,
    ExactLogisticConfig, Family, FirthConfig, GeeConfig, GenmodError, GlmConfig, JsonValue, Link,
    Mat, MultinomialConfig, OrdinalConfig, Result, VcovSpec, WgeeWeights, ZeroInflatedConfig,
    ZeroInflatedKind, ZeroLink,
};
use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::io::{self, Read};
use std::process;

fn to_json_num_vec(v: &[f64]) -> JsonValue {
    JsonValue::Array(v.iter().map(|&x| JsonValue::Number(x)).collect())
}

fn to_json_opt_num(v: Option<f64>) -> JsonValue {
    match v {
        Some(x) => JsonValue::Number(x),
        None => JsonValue::Null,
    }
}

fn to_json_ci_vec(cis: &[(f64, f64)]) -> JsonValue {
    JsonValue::Array(
        cis.iter()
            .map(|&(lo, hi)| JsonValue::Array(vec![JsonValue::Number(lo), JsonValue::Number(hi)]))
            .collect(),
    )
}

fn to_json_mat(m: &Mat) -> JsonValue {
    JsonValue::Array((0..m.rows).map(|r| to_json_num_vec(m.row(r))).collect())
}

fn req_field<'a>(obj: &'a JsonValue, key: &str) -> Result<&'a JsonValue> {
    obj.get(key)
        .ok_or_else(|| GenmodError::InvalidInput(format!("missing required JSON field '{key}'")))
}

fn parse_mat(obj: &JsonValue, key: &str) -> Result<Mat> {
    let rows = req_field(obj, key)?.as_f64_matrix()?;
    Mat::from_rows(&rows)
}

fn parse_opt_vec(obj: &JsonValue, key: &str) -> Result<Option<Vec<f64>>> {
    match obj.get(key) {
        None | Some(JsonValue::Null) => Ok(None),
        Some(v) => Ok(Some(v.as_f64_vec()?)),
    }
}

fn parse_i64_vec(obj: &JsonValue, key: &str) -> Result<Vec<i64>> {
    let arr = req_field(obj, key)?
        .as_array()
        .ok_or_else(|| GenmodError::JsonParseError(format!("'{key}' must be an array")))?;
    let mut out = Vec::with_capacity(arr.len());
    for (i, v) in arr.iter().enumerate() {
        out.push(
            v.as_i64().ok_or_else(|| {
                GenmodError::JsonParseError(format!("'{key}[{i}]' must be integer"))
            })?,
        );
    }
    Ok(out)
}

fn parse_usize_vec(obj: &JsonValue, key: &str) -> Result<Vec<usize>> {
    let arr = req_field(obj, key)?
        .as_array()
        .ok_or_else(|| GenmodError::JsonParseError(format!("'{key}' must be an array")))?;
    let mut out = Vec::with_capacity(arr.len());
    for (i, v) in arr.iter().enumerate() {
        out.push(v.as_usize().ok_or_else(|| {
            GenmodError::JsonParseError(format!("'{key}[{i}]' must be non-negative integer"))
        })?);
    }
    Ok(out)
}

fn parse_family(obj: &JsonValue) -> Result<Family> {
    let fam_str = obj
        .get("family")
        .and_then(|v| v.as_str())
        .unwrap_or("gaussian")
        .to_ascii_lowercase();
    match fam_str.as_str() {
        "gaussian" | "normal" => Ok(Family::Gaussian),
        "binomial" | "bernoulli" => {
            let trials = parse_opt_vec(obj, "trials")?;
            Ok(Family::Binomial { trials })
        }
        "poisson" => Ok(Family::Poisson),
        "gamma" => Ok(Family::Gamma),
        "inverse_gaussian" | "inversegaussian" | "igaussian" => Ok(Family::InverseGaussian),
        "negative_binomial" | "negbin" | "nb" | "nb2" => {
            let alpha = obj.get("alpha").and_then(|v| v.as_f64());
            Ok(Family::NegativeBinomial { alpha })
        }
        "tweedie" => {
            let power = obj
                .get("tweedie_power")
                .or_else(|| obj.get("power"))
                .and_then(|v| v.as_f64())
                .unwrap_or(1.5);
            Ok(Family::Tweedie { power })
        }
        other => Err(GenmodError::InvalidInput(format!(
            "unknown family '{other}'"
        ))),
    }
}

fn parse_link(obj: &JsonValue) -> Result<Link> {
    let Some(link_val) = obj.get("link") else {
        return Ok(Link::Canonical);
    };
    if let Some(q) = link_val.as_f64() {
        return Ok(Link::Power(q));
    }
    let s = link_val
        .as_str()
        .ok_or_else(|| GenmodError::InvalidInput("link must be string or power".to_string()))?
        .to_ascii_lowercase();
    match s.as_str() {
        "canonical" => Ok(Link::Canonical),
        "identity" => Ok(Link::Identity),
        "log" => Ok(Link::Log),
        "logit" => Ok(Link::Logit),
        "probit" => Ok(Link::Probit),
        "cloglog" => Ok(Link::CLogLog),
        "inverse" => Ok(Link::Inverse),
        "inverse_squared" | "inv2" | "1/mu^2" => Ok(Link::InverseSquared),
        "sqrt" => Ok(Link::Sqrt),
        other => Err(GenmodError::InvalidInput(format!("unknown link '{other}'"))),
    }
}

fn parse_dispersion(obj: &JsonValue) -> Result<Option<DispersionMethod>> {
    let Some(v) = obj.get("dispersion") else {
        return Ok(None);
    };
    if matches!(v, JsonValue::Null) {
        return Ok(None);
    }
    if let Some(c) = v.as_f64() {
        return Ok(Some(DispersionMethod::Fixed(c)));
    }
    let s = v
        .as_str()
        .ok_or_else(|| GenmodError::InvalidInput("invalid dispersion".to_string()))?
        .to_ascii_lowercase();
    match s.as_str() {
        "pearson" => Ok(Some(DispersionMethod::Pearson)),
        "deviance" => Ok(Some(DispersionMethod::Deviance)),
        "mle" => Ok(Some(DispersionMethod::Mle)),
        other => Err(GenmodError::InvalidInput(format!(
            "unknown dispersion method '{other}'"
        ))),
    }
}

fn parse_corr(obj: &JsonValue) -> Result<CorrStructure> {
    let s = obj
        .get("corr")
        .and_then(|v| v.as_str())
        .unwrap_or("exchangeable")
        .to_ascii_lowercase();
    match s.as_str() {
        "ind" | "independence" => Ok(CorrStructure::Independence),
        "exch" | "exchangeable" | "cs" => Ok(CorrStructure::Exchangeable),
        "ar1" | "ar(1)" => Ok(CorrStructure::Ar1),
        "mdep" | "m_dependent" | "m-dependent" => {
            let m = obj
                .get("mdep_order")
                .and_then(|v| v.as_usize())
                .unwrap_or(2);
            Ok(CorrStructure::MDependent(m))
        }
        "un" | "unstructured" => Ok(CorrStructure::Unstructured),
        other => Err(GenmodError::InvalidInput(format!(
            "unknown correlation structure '{other}'"
        ))),
    }
}

fn handle_glm(root: &JsonValue) -> Result<JsonValue> {
    let x = parse_mat(root, "x")?;
    let y = req_field(root, "y")?.as_f64_vec()?;
    let cfg = GlmConfig {
        family: parse_family(root)?,
        link: parse_link(root)?,
        dispersion: parse_dispersion(root)?,
        weights: parse_opt_vec(root, "weights")?,
        offset: parse_opt_vec(root, "offset")?,
        tol: root.get("tol").and_then(|v| v.as_f64()).unwrap_or(1e-11),
        max_iter: root
            .get("max_iter")
            .and_then(|v| v.as_usize())
            .unwrap_or(200),
        threads: root.get("threads").and_then(|v| v.as_usize()).unwrap_or(1),
        allow_rank_deficient: root
            .get("allow_rank_deficient")
            .and_then(|v| v.as_bool())
            .unwrap_or(true),
    };
    let res = fit_glm(&x, &y, &cfg)?;
    let mut out = BTreeMap::new();
    out.insert("beta".to_string(), to_json_num_vec(&res.beta));
    out.insert("std_errors".to_string(), to_json_num_vec(&res.std_errors));
    out.insert(
        "robust_std_errors".to_string(),
        to_json_num_vec(&res.robust_std_errors),
    );
    out.insert("cov_model".to_string(), to_json_mat(&res.cov_model));
    out.insert("cov_robust".to_string(), to_json_mat(&res.cov_robust));
    out.insert("z_stats".to_string(), to_json_num_vec(&res.z_stats));
    out.insert("p_values".to_string(), to_json_num_vec(&res.p_values));
    out.insert("mu".to_string(), to_json_num_vec(&res.mu));
    out.insert("deviance".to_string(), JsonValue::Number(res.deviance));
    out.insert(
        "null_deviance".to_string(),
        JsonValue::Number(res.null_deviance),
    );
    out.insert(
        "pearson_chi2".to_string(),
        JsonValue::Number(res.pearson_chi2),
    );
    out.insert("dispersion".to_string(), JsonValue::Number(res.dispersion));
    out.insert(
        "log_likelihood".to_string(),
        JsonValue::Number(res.log_likelihood),
    );
    out.insert("aic".to_string(), JsonValue::Number(res.aic));
    out.insert("bic".to_string(), JsonValue::Number(res.bic));
    out.insert("nb_alpha".to_string(), to_json_opt_num(res.nb_alpha));
    out.insert("nb_alpha_se".to_string(), to_json_opt_num(res.nb_alpha_se));
    out.insert("rank".to_string(), JsonValue::Number(res.rank as f64));
    out.insert(
        "aliased".to_string(),
        JsonValue::Array(res.aliased.iter().map(|&b| JsonValue::Bool(b)).collect()),
    );
    out.insert(
        "iterations".to_string(),
        JsonValue::Number(res.iterations as f64),
    );
    out.insert("converged".to_string(), JsonValue::Bool(res.converged));

    if let Some(vcov_str) = root.get("vcov").and_then(|v| v.as_str()) {
        let spec = match vcov_str.to_ascii_lowercase().as_str() {
            "model" => VcovSpec::Model,
            "hc0" => VcovSpec::Hc0,
            "hc1" => VcovSpec::Hc1,
            "hc2" => VcovSpec::Hc2,
            "hc3" => VcovSpec::Hc3,
            "crv1" => VcovSpec::Crv1(parse_i64_vec(root, "cluster_ids")?),
            "crv2" => VcovSpec::Crv2(parse_i64_vec(root, "cluster_ids")?),
            "crv3" => VcovSpec::Crv3(parse_i64_vec(root, "cluster_ids")?),
            "hac" => VcovSpec::Hac {
                max_lag: root.get("hac_lag").and_then(|v| v.as_usize()),
            },
            other => {
                return Err(GenmodError::InvalidInput(format!(
                    "unknown vcov estimator '{other}'"
                )));
            }
        };
        let vr = compute_glm_vcov(&x, &y, &cfg, &res, &spec)?;
        out.insert(
            "vcov_std_errors".to_string(),
            to_json_num_vec(&vr.std_errors),
        );
        out.insert("vcov_z_stats".to_string(), to_json_num_vec(&vr.z_stats));
        out.insert("vcov_p_values".to_string(), to_json_num_vec(&vr.p_values));
        out.insert("vcov_matrix".to_string(), to_json_mat(&vr.cov));
    }

    if matches!(cfg.family, Family::Binomial { trials: None })
        && root
            .get("diagnostics")
            .and_then(|v| v.as_bool())
            .unwrap_or(false)
    {
        if let Ok(hl) = hosmer_lemeshow_test(&y, &res.mu, 10) {
            let mut hlm = BTreeMap::new();
            hlm.insert("chi2".to_string(), JsonValue::Number(hl.chi2));
            hlm.insert("df".to_string(), JsonValue::Number(hl.df as f64));
            hlm.insert("p_value".to_string(), JsonValue::Number(hl.p_value));
            out.insert("hosmer_lemeshow".to_string(), JsonValue::Object(hlm));
        }
        if let Ok(bm) = binary_fit_metrics(&y, &res.mu, res.log_likelihood) {
            let mut bmm = BTreeMap::new();
            bmm.insert("brier_score".to_string(), JsonValue::Number(bm.brier_score));
            bmm.insert("mcfadden_r2".to_string(), JsonValue::Number(bm.mcfadden_r2));
            bmm.insert(
                "cox_snell_r2".to_string(),
                JsonValue::Number(bm.cox_snell_r2),
            );
            bmm.insert(
                "nagelkerke_r2".to_string(),
                JsonValue::Number(bm.nagelkerke_r2),
            );
            bmm.insert("c_statistic".to_string(), JsonValue::Number(bm.c_statistic));
            out.insert("binary_metrics".to_string(), JsonValue::Object(bmm));
        }
    }

    if root
        .get("profile_ci")
        .and_then(|v| v.as_bool())
        .unwrap_or(false)
    {
        let level = root.get("level").and_then(|v| v.as_f64()).unwrap_or(0.95);
        let cis = glm_profile_likelihood_cis(&x, &y, &cfg, &res, level)?;
        out.insert("profile_cis".to_string(), to_json_ci_vec(&cis));
    }
    Ok(JsonValue::Object(out))
}

fn handle_zero_inflated(root: &JsonValue) -> Result<JsonValue> {
    let x = parse_mat(root, "x_count")?;
    let z = match root.get("z_zero") {
        Some(JsonValue::Null) | None => x.clone(),
        Some(_) => parse_mat(root, "z_zero")?,
    };
    let y = req_field(root, "y")?.as_f64_vec()?;
    let kind_str = root
        .get("kind")
        .and_then(|v| v.as_str())
        .unwrap_or("zip")
        .to_ascii_lowercase();
    let kind = match kind_str.as_str() {
        "zip" => ZeroInflatedKind::Zip,
        "zinb" => ZeroInflatedKind::Zinb,
        other => {
            return Err(GenmodError::InvalidInput(format!(
                "unknown zero-inflated kind '{other}'"
            )))
        }
    };
    let zl_str = root
        .get("zero_link")
        .and_then(|v| v.as_str())
        .unwrap_or("logit")
        .to_ascii_lowercase();
    let zero_link = match zl_str.as_str() {
        "logit" => ZeroLink::Logit,
        "probit" => ZeroLink::Probit,
        "cloglog" => ZeroLink::CLogLog,
        other => {
            return Err(GenmodError::InvalidInput(format!(
                "unknown zero_link '{other}'"
            )))
        }
    };
    let cfg = ZeroInflatedConfig {
        kind,
        zero_link,
        weights: parse_opt_vec(root, "weights")?,
        count_offset: parse_opt_vec(root, "count_offset")?,
        zero_offset: parse_opt_vec(root, "zero_offset")?,
        tol: root.get("tol").and_then(|v| v.as_f64()).unwrap_or(1e-10),
        max_iter: root
            .get("max_iter")
            .and_then(|v| v.as_usize())
            .unwrap_or(400),
    };
    let res = fit_zero_inflated(&x, &z, &y, &cfg)?;
    let mut out = BTreeMap::new();
    out.insert("beta_count".to_string(), to_json_num_vec(&res.beta_count));
    out.insert("se_count".to_string(), to_json_num_vec(&res.se_count));
    out.insert("gamma_zero".to_string(), to_json_num_vec(&res.gamma_zero));
    out.insert("se_zero".to_string(), to_json_num_vec(&res.se_zero));
    out.insert("log_alpha".to_string(), to_json_opt_num(res.log_alpha));
    out.insert(
        "se_log_alpha".to_string(),
        to_json_opt_num(res.se_log_alpha),
    );
    out.insert("alpha".to_string(), to_json_opt_num(res.alpha));
    out.insert("cov_joint".to_string(), to_json_mat(&res.cov_joint));
    out.insert(
        "log_likelihood".to_string(),
        JsonValue::Number(res.log_likelihood),
    );
    out.insert("aic".to_string(), JsonValue::Number(res.aic));
    out.insert("bic".to_string(), JsonValue::Number(res.bic));
    out.insert("vuong_z".to_string(), JsonValue::Number(res.vuong_z));
    out.insert("vuong_p".to_string(), JsonValue::Number(res.vuong_p));
    out.insert("converged".to_string(), JsonValue::Bool(res.converged));
    Ok(JsonValue::Object(out))
}

fn gee_result_to_json(res: &genmod_core::GeeResult) -> JsonValue {
    let mut out = BTreeMap::new();
    out.insert("beta".to_string(), to_json_num_vec(&res.beta));
    out.insert("se_model".to_string(), to_json_num_vec(&res.se_model));
    out.insert("se_sandwich".to_string(), to_json_num_vec(&res.se_sandwich));
    out.insert(
        "se_mancl_derouen".to_string(),
        to_json_num_vec(&res.se_mancl_derouen),
    );
    out.insert(
        "se_kauermann_carroll".to_string(),
        to_json_num_vec(&res.se_kauermann_carroll),
    );
    out.insert(
        "se_fay_graubard".to_string(),
        to_json_num_vec(&res.se_fay_graubard),
    );
    out.insert("z_stats".to_string(), to_json_num_vec(&res.z_stats));
    out.insert("p_values".to_string(), to_json_num_vec(&res.p_values));
    out.insert("cov_model".to_string(), to_json_mat(&res.cov_model));
    out.insert("cov_sandwich".to_string(), to_json_mat(&res.cov_sandwich));
    out.insert(
        "cov_mancl_derouen".to_string(),
        to_json_mat(&res.cov_mancl_derouen),
    );
    out.insert(
        "cov_kauermann_carroll".to_string(),
        to_json_mat(&res.cov_kauermann_carroll),
    );
    out.insert(
        "cov_fay_graubard".to_string(),
        to_json_mat(&res.cov_fay_graubard),
    );
    out.insert("dep_params".to_string(), to_json_num_vec(&res.dep_params));
    out.insert("working_corr".to_string(), to_json_mat(&res.working_corr));
    out.insert("dispersion".to_string(), JsonValue::Number(res.dispersion));
    out.insert("qic".to_string(), JsonValue::Number(res.qic));
    out.insert("qicu".to_string(), JsonValue::Number(res.qicu));
    out.insert(
        "quasi_likelihood".to_string(),
        JsonValue::Number(res.quasi_likelihood),
    );
    out.insert(
        "n_clusters".to_string(),
        JsonValue::Number(res.n_clusters as f64),
    );
    out.insert("n_obs".to_string(), JsonValue::Number(res.n_obs as f64));
    out.insert(
        "iterations".to_string(),
        JsonValue::Number(res.iterations as f64),
    );
    out.insert("converged".to_string(), JsonValue::Bool(res.converged));
    JsonValue::Object(out)
}

fn parse_gee_config(root: &JsonValue) -> Result<GeeConfig> {
    let time = if root.get("time").is_some() && !matches!(root.get("time"), Some(JsonValue::Null)) {
        Some(parse_i64_vec(root, "time")?)
    } else {
        None
    };
    Ok(GeeConfig {
        family: parse_family(root)?,
        link: parse_link(root)?,
        corr: parse_corr(root)?,
        dispersion: parse_dispersion(root)?,
        weights: parse_opt_vec(root, "weights")?,
        offset: parse_opt_vec(root, "offset")?,
        time,
        fay_graubard_bound: root
            .get("fay_graubard_bound")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.75),
        tol: root.get("tol").and_then(|v| v.as_f64()).unwrap_or(1e-9),
        max_iter: root
            .get("max_iter")
            .and_then(|v| v.as_usize())
            .unwrap_or(100),
    })
}

fn handle_gee(root: &JsonValue) -> Result<JsonValue> {
    let x = parse_mat(root, "x")?;
    let y = req_field(root, "y")?.as_f64_vec()?;
    let cluster_ids = parse_i64_vec(root, "cluster_ids")?;
    let cfg = parse_gee_config(root)?;
    let res = fit_gee(&x, &y, &cluster_ids, &cfg)?;
    Ok(gee_result_to_json(&res))
}

fn handle_alr(root: &JsonValue) -> Result<JsonValue> {
    let x = parse_mat(root, "x")?;
    let y = req_field(root, "y")?.as_f64_vec()?;
    let cluster_ids = parse_i64_vec(root, "cluster_ids")?;
    let cfg = AlrConfig {
        offset: parse_opt_vec(root, "offset")?,
        tol: root.get("tol").and_then(|v| v.as_f64()).unwrap_or(1e-9),
        max_iter: root
            .get("max_iter")
            .and_then(|v| v.as_usize())
            .unwrap_or(100),
    };
    type PairDesignFn = fn(i64, usize, usize) -> Vec<f64>;
    let no_fn: Option<PairDesignFn> = None;
    let res = fit_alr(&x, &y, &cluster_ids, &cfg, no_fn)?;
    let mut out = BTreeMap::new();
    out.insert("beta".to_string(), to_json_num_vec(&res.beta));
    out.insert("se_beta".to_string(), to_json_num_vec(&res.se_beta));
    out.insert("alpha".to_string(), to_json_num_vec(&res.alpha));
    out.insert("se_alpha".to_string(), to_json_num_vec(&res.se_alpha));
    out.insert(
        "odds_ratio_0".to_string(),
        JsonValue::Number(res.odds_ratio_0),
    );
    out.insert("cov_joint".to_string(), to_json_mat(&res.cov_joint));
    out.insert(
        "n_clusters".to_string(),
        JsonValue::Number(res.n_clusters as f64),
    );
    out.insert("n_obs".to_string(), JsonValue::Number(res.n_obs as f64));
    out.insert(
        "iterations".to_string(),
        JsonValue::Number(res.iterations as f64),
    );
    out.insert("converged".to_string(), JsonValue::Bool(res.converged));
    Ok(JsonValue::Object(out))
}

fn handle_wgee(root: &JsonValue) -> Result<JsonValue> {
    let x = parse_mat(root, "x")?;
    let y = req_field(root, "y")?.as_f64_vec()?;
    let cluster_ids = parse_i64_vec(root, "cluster_ids")?;
    let cfg = parse_gee_config(root)?;

    let spec = if let Some(ipw_val) = root.get("ipw_weights") {
        WgeeWeights::Direct(ipw_val.as_f64_vec()?)
    } else {
        let obs_arr = req_field(root, "observed")?
            .as_array()
            .ok_or_else(|| GenmodError::JsonParseError("'observed' must be bool array".into()))?;
        let mut observed = Vec::with_capacity(obs_arr.len());
        for v in obs_arr {
            observed.push(
                v.as_bool()
                    .ok_or_else(|| GenmodError::JsonParseError("expected boolean".into()))?,
            );
        }
        let dropout_x = parse_mat(root, "dropout_x")?;
        let time = parse_i64_vec(root, "time")?;
        let stabilized = root
            .get("stabilized")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        WgeeWeights::Propensity {
            observed,
            dropout_x,
            time,
            stabilized,
        }
    };

    let res = fit_wgee(&x, &y, &cluster_ids, &spec, &cfg)?;
    let mut out = BTreeMap::new();
    out.insert("gee".to_string(), gee_result_to_json(&res.gee));
    out.insert("ipw_weights".to_string(), to_json_num_vec(&res.ipw_weights));
    out.insert(
        "dropout_gamma".to_string(),
        match &res.dropout_gamma {
            Some(g) => to_json_num_vec(g),
            None => JsonValue::Null,
        },
    );
    out.insert(
        "n_observed".to_string(),
        JsonValue::Number(res.n_observed as f64),
    );
    out.insert("n_total".to_string(), JsonValue::Number(res.n_total as f64));
    Ok(JsonValue::Object(out))
}

fn handle_firth(root: &JsonValue) -> Result<JsonValue> {
    let x = parse_mat(root, "x")?;
    let y = req_field(root, "y")?.as_f64_vec()?;
    let cfg = FirthConfig {
        weights: parse_opt_vec(root, "weights")?,
        trials: parse_opt_vec(root, "trials")?,
        offset: parse_opt_vec(root, "offset")?,
        max_step: root.get("max_step").and_then(|v| v.as_f64()).unwrap_or(5.0),
        tol: root.get("tol").and_then(|v| v.as_f64()).unwrap_or(1e-10),
        max_iter: root
            .get("max_iter")
            .and_then(|v| v.as_usize())
            .unwrap_or(200),
    };
    let res = fit_firth_logistic(&x, &y, &cfg)?;
    let mut out = BTreeMap::new();
    out.insert("beta".to_string(), to_json_num_vec(&res.beta));
    out.insert("std_errors".to_string(), to_json_num_vec(&res.std_errors));
    out.insert("cov".to_string(), to_json_mat(&res.cov));
    out.insert("z_stats".to_string(), to_json_num_vec(&res.z_stats));
    out.insert("p_values".to_string(), to_json_num_vec(&res.p_values));
    out.insert("lr_chi2".to_string(), to_json_num_vec(&res.lr_chi2));
    out.insert("lr_p_values".to_string(), to_json_num_vec(&res.lr_p_values));
    out.insert(
        "log_likelihood".to_string(),
        JsonValue::Number(res.log_likelihood),
    );
    out.insert(
        "penalized_log_likelihood".to_string(),
        JsonValue::Number(res.penalized_log_likelihood),
    );
    out.insert("converged".to_string(), JsonValue::Bool(res.converged));
    if root
        .get("profile_ci")
        .and_then(|v| v.as_bool())
        .unwrap_or(false)
    {
        let level = root.get("level").and_then(|v| v.as_f64()).unwrap_or(0.95);
        let cis = firth_profile_likelihood_cis(&x, &y, &cfg, &res, level)?;
        out.insert("profile_cis".to_string(), to_json_ci_vec(&cis));
    }
    Ok(JsonValue::Object(out))
}

fn handle_exact_logistic(root: &JsonValue) -> Result<JsonValue> {
    let x = parse_mat(root, "x")?;
    let y = req_field(root, "y")?.as_f64_vec()?;
    let trials =
        if root.get("trials").is_some() && !matches!(root.get("trials"), Some(JsonValue::Null)) {
            Some(parse_usize_vec(root, "trials")?)
        } else {
            None
        };
    let test_cols = if root.get("test_cols").is_some()
        && !matches!(root.get("test_cols"), Some(JsonValue::Null))
    {
        parse_usize_vec(root, "test_cols")?
    } else {
        Vec::new()
    };
    let cfg = ExactLogisticConfig {
        trials,
        test_cols,
        level: root.get("level").and_then(|v| v.as_f64()).unwrap_or(0.95),
        scale: root.get("scale").and_then(|v| v.as_f64()),
    };
    let res = fit_exact_logistic(&x, &y, &cfg)?;
    let terms_json: Vec<JsonValue> = res
        .terms
        .iter()
        .map(|t| {
            let mut m = BTreeMap::new();
            m.insert("col".to_string(), JsonValue::Number(t.col as f64));
            m.insert("beta".to_string(), JsonValue::Number(t.beta));
            m.insert("is_mue".to_string(), JsonValue::Bool(t.is_mue));
            m.insert("std_error".to_string(), to_json_opt_num(t.std_error));
            m.insert(
                "exact_ci".to_string(),
                JsonValue::Array(vec![
                    to_json_opt_num(t.exact_ci.0),
                    to_json_opt_num(t.exact_ci.1),
                ]),
            );
            m.insert(
                "mid_p_ci".to_string(),
                JsonValue::Array(vec![
                    to_json_opt_num(t.mid_p_ci.0),
                    to_json_opt_num(t.mid_p_ci.1),
                ]),
            );
            m.insert(
                "exact_p_value".to_string(),
                JsonValue::Number(t.exact_p_value),
            );
            m.insert("mid_p_value".to_string(), JsonValue::Number(t.mid_p_value));
            m.insert("prob_test_p".to_string(), JsonValue::Number(t.prob_test_p));
            m.insert("score_chi2".to_string(), JsonValue::Number(t.score_chi2));
            m.insert(
                "score_p_value".to_string(),
                JsonValue::Number(t.score_p_value),
            );
            m.insert("t_obs".to_string(), JsonValue::Number(t.t_obs));
            m.insert(
                "support_size".to_string(),
                JsonValue::Number(t.support_size as f64),
            );
            JsonValue::Object(m)
        })
        .collect();
    let mut out = BTreeMap::new();
    out.insert("terms".to_string(), JsonValue::Array(terms_json));
    out.insert(
        "n_groups".to_string(),
        JsonValue::Number(res.n_groups as f64),
    );
    out.insert(
        "n_trials".to_string(),
        JsonValue::Number(res.n_trials as f64),
    );
    Ok(JsonValue::Object(out))
}

fn handle_ordinal(root: &JsonValue) -> Result<JsonValue> {
    let x = parse_mat(root, "x")?;
    let y = parse_usize_vec(root, "y")?;
    let unequal_slopes = if root.get("unequal_slopes").is_some()
        && !matches!(root.get("unequal_slopes"), Some(JsonValue::Null))
    {
        parse_usize_vec(root, "unequal_slopes")?
    } else {
        Vec::new()
    };
    let cfg = OrdinalConfig {
        n_categories: root.get("n_categories").and_then(|v| v.as_usize()),
        unequal_slopes,
        subtract_eta: root
            .get("subtract_eta")
            .and_then(|v| v.as_bool())
            .unwrap_or(true),
        weights: parse_opt_vec(root, "weights")?,
        offset: parse_opt_vec(root, "offset")?,
        tol: root.get("tol").and_then(|v| v.as_f64()).unwrap_or(1e-10),
        max_iter: root
            .get("max_iter")
            .and_then(|v| v.as_usize())
            .unwrap_or(300),
    };
    let res = fit_ordinal_logit(&x, &y, &cfg)?;
    let mut out = BTreeMap::new();
    out.insert("thresholds".to_string(), to_json_num_vec(&res.thresholds));
    out.insert(
        "se_thresholds".to_string(),
        to_json_num_vec(&res.se_thresholds),
    );
    out.insert("common_beta".to_string(), to_json_num_vec(&res.common_beta));
    out.insert(
        "se_common_beta".to_string(),
        to_json_num_vec(&res.se_common_beta),
    );
    out.insert("unequal_beta".to_string(), to_json_mat(&res.unequal_beta));
    out.insert(
        "se_unequal_beta".to_string(),
        to_json_mat(&res.se_unequal_beta),
    );
    out.insert("cov".to_string(), to_json_mat(&res.cov));
    out.insert(
        "po_score_chi2".to_string(),
        to_json_opt_num(res.po_score_chi2),
    );
    out.insert(
        "po_score_df".to_string(),
        to_json_opt_num(res.po_score_df.map(|d| d as f64)),
    );
    out.insert("po_score_p".to_string(), to_json_opt_num(res.po_score_p));
    out.insert(
        "log_likelihood".to_string(),
        JsonValue::Number(res.log_likelihood),
    );
    out.insert("aic".to_string(), JsonValue::Number(res.aic));
    out.insert("bic".to_string(), JsonValue::Number(res.bic));
    out.insert("converged".to_string(), JsonValue::Bool(res.converged));
    Ok(JsonValue::Object(out))
}

fn handle_multinomial(root: &JsonValue) -> Result<JsonValue> {
    let x = parse_mat(root, "x")?;
    let y = parse_usize_vec(root, "y")?;
    let cfg = MultinomialConfig {
        n_categories: root.get("n_categories").and_then(|v| v.as_usize()),
        ref_category: root
            .get("ref_category")
            .and_then(|v| v.as_usize())
            .unwrap_or(0),
        weights: parse_opt_vec(root, "weights")?,
        tol: root.get("tol").and_then(|v| v.as_f64()).unwrap_or(1e-11),
        max_iter: root
            .get("max_iter")
            .and_then(|v| v.as_usize())
            .unwrap_or(100),
    };
    let res = fit_multinomial_logit(&x, &y, &cfg)?;
    let mut out = BTreeMap::new();
    out.insert(
        "non_ref_categories".to_string(),
        JsonValue::Array(
            res.non_ref_categories
                .iter()
                .map(|&c| JsonValue::Number(c as f64))
                .collect(),
        ),
    );
    out.insert(
        "ref_category".to_string(),
        JsonValue::Number(res.ref_category as f64),
    );
    out.insert("beta".to_string(), to_json_mat(&res.beta));
    out.insert("std_errors".to_string(), to_json_mat(&res.std_errors));
    out.insert("cov".to_string(), to_json_mat(&res.cov));
    out.insert(
        "log_likelihood".to_string(),
        JsonValue::Number(res.log_likelihood),
    );
    out.insert("lr_chi2".to_string(), JsonValue::Number(res.lr_chi2));
    out.insert("pseudo_r2".to_string(), JsonValue::Number(res.pseudo_r2));
    out.insert("aic".to_string(), JsonValue::Number(res.aic));
    out.insert("bic".to_string(), JsonValue::Number(res.bic));
    out.insert("converged".to_string(), JsonValue::Bool(res.converged));
    Ok(JsonValue::Object(out))
}

fn handle_delong(root: &JsonValue) -> Result<JsonValue> {
    let y = req_field(root, "y")?.as_f64_vec()?;
    let predictors = req_field(root, "predictors")?.as_f64_matrix()?;
    let level = root.get("level").and_then(|v| v.as_f64()).unwrap_or(0.95);
    let contrast = if root.get("contrast").is_some()
        && !matches!(root.get("contrast"), Some(JsonValue::Null))
    {
        Some(parse_mat(root, "contrast")?)
    } else {
        None
    };
    let include_curves = root
        .get("include_curves")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let res = delong_roc_test(&y, &predictors, level, contrast.as_ref(), include_curves)?;

    let pair_json: Vec<JsonValue> = res
        .pairwise
        .iter()
        .map(|pw| {
            let mut m = BTreeMap::new();
            m.insert("model_a".to_string(), JsonValue::Number(pw.model_a as f64));
            m.insert("model_b".to_string(), JsonValue::Number(pw.model_b as f64));
            m.insert("auc_diff".to_string(), JsonValue::Number(pw.auc_diff));
            m.insert("std_error".to_string(), JsonValue::Number(pw.std_error));
            m.insert("z_stat".to_string(), JsonValue::Number(pw.z_stat));
            m.insert("p_value".to_string(), JsonValue::Number(pw.p_value));
            JsonValue::Object(m)
        })
        .collect();

    let mut out = BTreeMap::new();
    out.insert("aucs".to_string(), to_json_num_vec(&res.aucs));
    out.insert("std_errors".to_string(), to_json_num_vec(&res.std_errors));
    out.insert("cis".to_string(), to_json_ci_vec(&res.cis));
    out.insert("cov".to_string(), to_json_mat(&res.cov));
    out.insert("pairwise".to_string(), JsonValue::Array(pair_json));
    if let Some(c) = &res.contrast {
        let mut cm = BTreeMap::new();
        cm.insert("chi2".to_string(), JsonValue::Number(c.chi2));
        cm.insert("df".to_string(), JsonValue::Number(c.df as f64));
        cm.insert("p_value".to_string(), JsonValue::Number(c.p_value));
        out.insert("contrast".to_string(), JsonValue::Object(cm));
    }
    out.insert("n_pos".to_string(), JsonValue::Number(res.n_pos as f64));
    out.insert("n_neg".to_string(), JsonValue::Number(res.n_neg as f64));
    Ok(JsonValue::Object(out))
}

fn build_json_from_csv(args: &[String]) -> Result<JsonValue> {
    let mut csv_path: Option<String> = None;
    let mut y_col: Option<String> = None;
    let mut x_cols: Vec<String> = Vec::new();
    let mut cluster_col: Option<String> = None;
    let mut time_col: Option<String> = None;
    let mut weights_col: Option<String> = None;
    let mut offset_col: Option<String> = None;
    let mut family: Option<String> = None;
    let mut link: Option<String> = None;
    let mut corr: Option<String> = None;
    let mut vcov: Option<String> = None;
    let mut threads: Option<usize> = None;
    let mut add_intercept = true;
    let mut diagnostics = false;

    let mut idx = 2;
    while idx < args.len() {
        let next_v = |i: &mut usize, flag: &str| -> Result<String> {
            *i += 1;
            args.get(*i)
                .cloned()
                .ok_or_else(|| GenmodError::InvalidInput(format!("{flag} requires a value")))
        };
        match args[idx].as_str() {
            "--csv" => csv_path = Some(next_v(&mut idx, "--csv")?),
            "--y" => y_col = Some(next_v(&mut idx, "--y")?),
            "--x" => {
                let raw = next_v(&mut idx, "--x")?;
                x_cols = raw
                    .split(',')
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .collect();
            }
            "--cluster" => cluster_col = Some(next_v(&mut idx, "--cluster")?),
            "--time" => time_col = Some(next_v(&mut idx, "--time")?),
            "--weights" => weights_col = Some(next_v(&mut idx, "--weights")?),
            "--offset" => offset_col = Some(next_v(&mut idx, "--offset")?),
            "--family" => family = Some(next_v(&mut idx, "--family")?),
            "--link" => link = Some(next_v(&mut idx, "--link")?),
            "--corr" => corr = Some(next_v(&mut idx, "--corr")?),
            "--vcov" => vcov = Some(next_v(&mut idx, "--vcov")?),
            "--threads" => {
                let t = next_v(&mut idx, "--threads")?
                    .parse::<usize>()
                    .map_err(|_| {
                        GenmodError::InvalidInput("--threads must be integer".to_string())
                    })?;
                threads = Some(t);
            }
            "--no-intercept" => add_intercept = false,
            "--diagnostics" => diagnostics = true,
            "--output" | "-o" => {
                idx += 1;
            }
            other => {
                return Err(GenmodError::InvalidInput(format!(
                    "unknown CSV argument '{other}'"
                )));
            }
        }
        idx += 1;
    }

    let path = csv_path
        .ok_or_else(|| GenmodError::InvalidInput("--csv <path> is required".to_string()))?;
    let y_name =
        y_col.ok_or_else(|| GenmodError::InvalidInput("--y <col> is required".to_string()))?;
    let ext = CsvTable::extract_from_path(
        &path,
        &CsvExtractSpec {
            y_col: &y_name,
            x_cols: &x_cols,
            add_intercept,
            cluster_col: cluster_col.as_deref(),
            time_col: time_col.as_deref(),
            weights_col: weights_col.as_deref(),
            offset_col: offset_col.as_deref(),
        },
    )?;

    let mut root = BTreeMap::new();
    root.insert("x".to_string(), to_json_mat(&ext.x));
    root.insert("y".to_string(), to_json_num_vec(&ext.y));
    if let Some(cids) = &ext.cluster_ids {
        root.insert(
            "cluster_ids".to_string(),
            JsonValue::Array(cids.iter().map(|&c| JsonValue::Number(c as f64)).collect()),
        );
    }
    if let Some(ts) = &ext.time {
        root.insert(
            "time".to_string(),
            JsonValue::Array(ts.iter().map(|&t| JsonValue::Number(t as f64)).collect()),
        );
    }
    if let Some(w) = &ext.weights {
        root.insert("weights".to_string(), to_json_num_vec(w));
    }
    if let Some(o) = &ext.offset {
        root.insert("offset".to_string(), to_json_num_vec(o));
    }
    if let Some(f) = family {
        root.insert("family".to_string(), JsonValue::String(f));
    }
    if let Some(l) = link {
        root.insert("link".to_string(), JsonValue::String(l));
    }
    if let Some(c) = corr {
        root.insert("corr".to_string(), JsonValue::String(c));
    }
    if let Some(v) = vcov {
        root.insert("vcov".to_string(), JsonValue::String(v));
    }
    if let Some(t) = threads {
        root.insert("threads".to_string(), JsonValue::Number(t as f64));
    }
    if diagnostics {
        root.insert("diagnostics".to_string(), JsonValue::Bool(true));
    }
    root.insert(
        "n_dropped_missing".to_string(),
        JsonValue::Number(ext.n_dropped_missing as f64),
    );
    Ok(JsonValue::Object(root))
}

fn run_cli() -> Result<()> {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        return Err(GenmodError::InvalidInput(
            "usage: genmod <glm|zero-inflated|gee|alr|wgee|firth|exact-logistic|ordinal|multinomial|delong> (--input <path|-> | --csv <path> --y <col> --x <c1,c2,...>) [--output <path>]".to_string(),
        ));
    }
    let subcmd = args[1].as_str();
    let has_csv = args.iter().skip(2).any(|a| a == "--csv");
    let mut output_path: Option<String> = None;

    let root = if has_csv {
        let mut idx = 2;
        while idx < args.len() {
            if args[idx] == "--output" || args[idx] == "-o" {
                idx += 1;
                if idx >= args.len() {
                    return Err(GenmodError::InvalidInput(
                        "--output requires a path".to_string(),
                    ));
                }
                output_path = Some(args[idx].clone());
            }
            idx += 1;
        }
        build_json_from_csv(&args)?
    } else {
        let mut input_path: Option<String> = None;
        let mut idx = 2;
        while idx < args.len() {
            match args[idx].as_str() {
                "--input" | "-i" => {
                    idx += 1;
                    if idx >= args.len() {
                        return Err(GenmodError::InvalidInput(
                            "--input requires a path".to_string(),
                        ));
                    }
                    input_path = Some(args[idx].clone());
                }
                "--output" | "-o" => {
                    idx += 1;
                    if idx >= args.len() {
                        return Err(GenmodError::InvalidInput(
                            "--output requires a path".to_string(),
                        ));
                    }
                    output_path = Some(args[idx].clone());
                }
                other => {
                    return Err(GenmodError::InvalidInput(format!(
                        "unknown argument '{other}'"
                    )));
                }
            }
            idx += 1;
        }

        let raw_in = match input_path.as_deref() {
            None | Some("-") => {
                let mut buf = String::new();
                io::stdin()
                    .read_to_string(&mut buf)
                    .map_err(|e| GenmodError::InvalidInput(format!("stdin read error: {e}")))?;
                buf
            }
            Some(path) => fs::read_to_string(path)
                .map_err(|e| GenmodError::InvalidInput(format!("failed to read {path}: {e}")))?,
        };
        JsonValue::parse(&raw_in)?
    };
    let result_json = match subcmd {
        "glm" => handle_glm(&root)?,
        "zero-inflated" | "zi" => handle_zero_inflated(&root)?,
        "gee" => handle_gee(&root)?,
        "alr" => handle_alr(&root)?,
        "wgee" => handle_wgee(&root)?,
        "firth" => handle_firth(&root)?,
        "exact-logistic" | "exact" => handle_exact_logistic(&root)?,
        "ordinal" | "polr" => handle_ordinal(&root)?,
        "multinomial" | "glogit" => handle_multinomial(&root)?,
        "delong" | "roc" => handle_delong(&root)?,
        other => {
            return Err(GenmodError::InvalidInput(format!(
                "unknown subcommand '{other}'"
            )))
        }
    };

    let serialized = result_json.to_json_string(true) + "\n";
    if let Some(out_p) = output_path {
        fs::write(&out_p, serialized)
            .map_err(|e| GenmodError::InvalidInput(format!("failed to write {out_p}: {e}")))?;
    } else {
        print!("{serialized}");
    }
    Ok(())
}

fn main() {
    if let Err(err) = run_cli() {
        eprintln!("error: {err}");
        process::exit(1);
    }
}
