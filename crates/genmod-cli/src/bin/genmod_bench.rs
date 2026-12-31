//! In-process pure-kernel benchmark harness for `genmod-core`.
//!
//! Loads empirical CSV data into memory ONCE, performs warmup, then times `runs`
//! pure in-process kernel invocations without CLI spawn or JSON serialization overhead.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

use genmod_core::{
    delong_roc_test, fit_firth_logistic, fit_gee, fit_glm, CorrStructure, CsvExtractSpec, CsvTable,
    Family, FirthConfig, GeeConfig, GenmodError, GlmConfig, JsonValue, Link, Mat, Result,
};
use std::collections::BTreeMap;
use std::env;
use std::process;
use std::time::Instant;

fn parse_family_str(s: &str) -> Result<Family> {
    match s.to_ascii_lowercase().as_str() {
        "gaussian" | "normal" => Ok(Family::Gaussian),
        "binomial" | "bernoulli" => Ok(Family::Binomial { trials: None }),
        "poisson" => Ok(Family::Poisson),
        "gamma" => Ok(Family::Gamma),
        "inverse_gaussian" | "igaussian" => Ok(Family::InverseGaussian),
        "negbin" | "nb2" => Ok(Family::NegativeBinomial { alpha: None }),
        "tweedie" => Ok(Family::Tweedie { power: 1.5 }),
        other => Err(GenmodError::InvalidInput(format!(
            "unknown family '{other}'"
        ))),
    }
}

fn parse_link_str(s: &str) -> Result<Link> {
    match s.to_ascii_lowercase().as_str() {
        "canonical" => Ok(Link::Canonical),
        "identity" => Ok(Link::Identity),
        "log" => Ok(Link::Log),
        "logit" => Ok(Link::Logit),
        "probit" => Ok(Link::Probit),
        "cloglog" => Ok(Link::CLogLog),
        "inverse" => Ok(Link::Inverse),
        "sqrt" => Ok(Link::Sqrt),
        other => Err(GenmodError::InvalidInput(format!("unknown link '{other}'"))),
    }
}

fn parse_corr_str(s: &str) -> Result<CorrStructure> {
    match s.to_ascii_lowercase().as_str() {
        "ind" | "independence" => Ok(CorrStructure::Independence),
        "exch" | "exchangeable" => Ok(CorrStructure::Exchangeable),
        "ar1" => Ok(CorrStructure::Ar1),
        "un" | "unstructured" => Ok(CorrStructure::Unstructured),
        other => Err(GenmodError::InvalidInput(format!("unknown corr '{other}'"))),
    }
}

fn median(vals: &[f64]) -> f64 {
    let mut s = vals.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    let n = s.len();
    if n == 0 {
        0.0
    } else if n % 2 == 1 {
        s[n / 2]
    } else {
        0.5 * (s[n / 2 - 1] + s[n / 2])
    }
}

fn stack_data(x: &Mat, y: &[f64], repeat: usize) -> Result<(Mat, Vec<f64>)> {
    if repeat <= 1 {
        return Ok((x.clone(), y.to_vec()));
    }
    let mut x_data = Vec::with_capacity(x.data.len() * repeat);
    let mut y_out = Vec::with_capacity(y.len() * repeat);
    for _ in 0..repeat {
        x_data.extend_from_slice(&x.data);
        y_out.extend_from_slice(y);
    }
    Ok((Mat::from_vec(x.rows * repeat, x.cols, x_data)?, y_out))
}

fn run_bench() -> Result<()> {
    let args: Vec<String> = env::args().collect();
    let mut mode = "glm".to_string();
    let mut csv_path: Option<String> = None;
    let mut y_col: Option<String> = None;
    let mut x_cols: Vec<String> = Vec::new();
    let mut cluster_col: Option<String> = None;
    let mut time_col: Option<String> = None;
    let mut offset_col: Option<String> = None;
    let mut family_s = "binomial".to_string();
    let mut link_s = "canonical".to_string();
    let mut corr_s = "exchangeable".to_string();
    let mut add_intercept = true;
    let mut repeat = 1usize;
    let mut threads = 1usize;
    let mut runs = 9usize;
    let mut tol = 1e-12_f64;

    let mut i = 1;
    while i < args.len() {
        let flag = args[i].as_str();
        let next_val = |idx: &mut usize, name: &str| -> Result<String> {
            *idx += 1;
            args.get(*idx)
                .cloned()
                .ok_or_else(|| GenmodError::InvalidInput(format!("{name} requires a value")))
        };
        match flag {
            "--mode" => mode = next_val(&mut i, "--mode")?,
            "--csv" => csv_path = Some(next_val(&mut i, "--csv")?),
            "--y" => y_col = Some(next_val(&mut i, "--y")?),
            "--x" => {
                let raw = next_val(&mut i, "--x")?;
                x_cols = raw
                    .split(',')
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .collect();
            }
            "--cluster" => cluster_col = Some(next_val(&mut i, "--cluster")?),
            "--time" => time_col = Some(next_val(&mut i, "--time")?),
            "--offset" => offset_col = Some(next_val(&mut i, "--offset")?),
            "--family" => family_s = next_val(&mut i, "--family")?,
            "--link" => link_s = next_val(&mut i, "--link")?,
            "--corr" => corr_s = next_val(&mut i, "--corr")?,
            "--no-intercept" => add_intercept = false,
            "--repeat" => {
                repeat = next_val(&mut i, "--repeat")?
                    .parse::<usize>()
                    .map_err(|_| {
                        GenmodError::InvalidInput("--repeat must be positive integer".to_string())
                    })?;
            }
            "--threads" => {
                threads = next_val(&mut i, "--threads")?
                    .parse::<usize>()
                    .map_err(|_| {
                        GenmodError::InvalidInput("--threads must be integer".to_string())
                    })?;
            }
            "--runs" => {
                runs = next_val(&mut i, "--runs")?.parse::<usize>().map_err(|_| {
                    GenmodError::InvalidInput("--runs must be positive integer".to_string())
                })?;
            }
            "--tol" => {
                tol = next_val(&mut i, "--tol")?
                    .parse::<f64>()
                    .map_err(|_| GenmodError::InvalidInput("--tol must be f64".to_string()))?;
            }
            other => {
                return Err(GenmodError::InvalidInput(format!(
                    "unknown argument '{other}'"
                )));
            }
        }
        i += 1;
    }

    let path = csv_path
        .ok_or_else(|| GenmodError::InvalidInput("--csv <path> is required".to_string()))?;
    let y_name =
        y_col.ok_or_else(|| GenmodError::InvalidInput("--y <col> is required".to_string()))?;
    let extracted = CsvTable::extract_from_path(
        &path,
        &CsvExtractSpec {
            y_col: &y_name,
            x_cols: &x_cols,
            add_intercept,
            cluster_col: cluster_col.as_deref(),
            time_col: time_col.as_deref(),
            weights_col: None,
            offset_col: offset_col.as_deref(),
        },
    )?;

    let mut out = BTreeMap::new();
    out.insert("mode".to_string(), JsonValue::String(mode.clone()));
    out.insert("threads".to_string(), JsonValue::Number(threads as f64));
    out.insert("runs".to_string(), JsonValue::Number(runs as f64));
    out.insert(
        "n_dropped_missing".to_string(),
        JsonValue::Number(extracted.n_dropped_missing as f64),
    );

    match mode.as_str() {
        "glm" => {
            let (x, y) = stack_data(&extracted.x, &extracted.y, repeat)?;
            let offset = extracted.offset.as_ref().map(|o| {
                let mut v = Vec::with_capacity(o.len() * repeat);
                for _ in 0..repeat {
                    v.extend_from_slice(o);
                }
                v
            });
            let cfg = GlmConfig {
                family: parse_family_str(&family_s)?,
                link: parse_link_str(&link_s)?,
                offset,
                tol,
                max_iter: 200,
                threads,
                ..Default::default()
            };
            // Warmup
            let warm = fit_glm(&x, &y, &cfg)?;
            let mut times_ms = Vec::with_capacity(runs);
            let mut last = warm;
            for _ in 0..runs {
                let t0 = Instant::now();
                last = fit_glm(&x, &y, &cfg)?;
                times_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
            }
            out.insert("n_obs".to_string(), JsonValue::Number(x.rows as f64));
            out.insert("p_cols".to_string(), JsonValue::Number(x.cols as f64));
            out.insert(
                "median_ms".to_string(),
                JsonValue::Number(median(&times_ms)),
            );
            out.insert(
                "min_ms".to_string(),
                JsonValue::Number(times_ms.iter().copied().fold(f64::INFINITY, f64::min)),
            );
            out.insert(
                "times_ms".to_string(),
                JsonValue::Array(times_ms.iter().map(|&v| JsonValue::Number(v)).collect()),
            );
            out.insert(
                "iterations".to_string(),
                JsonValue::Number(last.iterations as f64),
            );
            out.insert("converged".to_string(), JsonValue::Bool(last.converged));
            out.insert("deviance".to_string(), JsonValue::Number(last.deviance));
            out.insert(
                "log_likelihood".to_string(),
                JsonValue::Number(last.log_likelihood),
            );
            out.insert(
                "beta".to_string(),
                JsonValue::Array(last.beta.iter().map(|&v| JsonValue::Number(v)).collect()),
            );
            out.insert(
                "std_errors".to_string(),
                JsonValue::Array(
                    last.std_errors
                        .iter()
                        .map(|&v| JsonValue::Number(v))
                        .collect(),
                ),
            );
        }
        "delong" => {
            let (x, y) = stack_data(&extracted.x, &extracted.y, repeat)?;
            let start_c = usize::from(add_intercept);
            let m = x.cols.saturating_sub(start_c);
            let mut predictors = vec![Vec::with_capacity(x.rows); m];
            for r in 0..x.rows {
                let row = x.row(r);
                for c in 0..m {
                    predictors[c].push(row[start_c + c]);
                }
            }
            let warm = delong_roc_test(&y, &predictors, 0.95, None, false)?;
            let mut times_ms = Vec::with_capacity(runs);
            let mut last = warm;
            for _ in 0..runs {
                let t0 = Instant::now();
                last = delong_roc_test(&y, &predictors, 0.95, None, false)?;
                times_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
            }
            out.insert("n_obs".to_string(), JsonValue::Number(x.rows as f64));
            out.insert("n_models".to_string(), JsonValue::Number(m as f64));
            out.insert(
                "median_ms".to_string(),
                JsonValue::Number(median(&times_ms)),
            );
            out.insert(
                "times_ms".to_string(),
                JsonValue::Array(times_ms.iter().map(|&v| JsonValue::Number(v)).collect()),
            );
            out.insert(
                "aucs".to_string(),
                JsonValue::Array(last.aucs.iter().map(|&v| JsonValue::Number(v)).collect()),
            );
            out.insert(
                "std_errors".to_string(),
                JsonValue::Array(
                    last.std_errors
                        .iter()
                        .map(|&v| JsonValue::Number(v))
                        .collect(),
                ),
            );
        }
        "gee" => {
            let cluster_ids = extracted.cluster_ids.ok_or_else(|| {
                GenmodError::InvalidInput("--cluster <col> is required for GEE mode".to_string())
            })?;
            let cfg = GeeConfig {
                family: parse_family_str(&family_s)?,
                link: parse_link_str(&link_s)?,
                corr: parse_corr_str(&corr_s)?,
                time: extracted.time,
                offset: extracted.offset,
                tol: 1e-10,
                max_iter: 200,
                ..Default::default()
            };
            let warm = fit_gee(&extracted.x, &extracted.y, &cluster_ids, &cfg)?;
            let mut times_ms = Vec::with_capacity(runs);
            let mut last = warm;
            for _ in 0..runs {
                let t0 = Instant::now();
                last = fit_gee(&extracted.x, &extracted.y, &cluster_ids, &cfg)?;
                times_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
            }
            out.insert(
                "n_obs".to_string(),
                JsonValue::Number(extracted.x.rows as f64),
            );
            out.insert(
                "n_clusters".to_string(),
                JsonValue::Number(last.n_clusters as f64),
            );
            out.insert(
                "median_ms".to_string(),
                JsonValue::Number(median(&times_ms)),
            );
            out.insert(
                "times_ms".to_string(),
                JsonValue::Array(times_ms.iter().map(|&v| JsonValue::Number(v)).collect()),
            );
            out.insert(
                "beta".to_string(),
                JsonValue::Array(last.beta.iter().map(|&v| JsonValue::Number(v)).collect()),
            );
            out.insert(
                "se_sandwich".to_string(),
                JsonValue::Array(
                    last.se_sandwich
                        .iter()
                        .map(|&v| JsonValue::Number(v))
                        .collect(),
                ),
            );
            out.insert(
                "se_mancl_derouen".to_string(),
                JsonValue::Array(
                    last.se_mancl_derouen
                        .iter()
                        .map(|&v| JsonValue::Number(v))
                        .collect(),
                ),
            );
            out.insert(
                "se_kauermann_carroll".to_string(),
                JsonValue::Array(
                    last.se_kauermann_carroll
                        .iter()
                        .map(|&v| JsonValue::Number(v))
                        .collect(),
                ),
            );
            out.insert(
                "se_fay_graubard".to_string(),
                JsonValue::Array(
                    last.se_fay_graubard
                        .iter()
                        .map(|&v| JsonValue::Number(v))
                        .collect(),
                ),
            );
            out.insert("qic".to_string(), JsonValue::Number(last.qic));
        }
        "firth" => {
            let (x, y) = stack_data(&extracted.x, &extracted.y, repeat)?;
            let cfg = FirthConfig::default();
            let warm = fit_firth_logistic(&x, &y, &cfg)?;
            let mut times_ms = Vec::with_capacity(runs);
            let mut last = warm;
            for _ in 0..runs {
                let t0 = Instant::now();
                last = fit_firth_logistic(&x, &y, &cfg)?;
                times_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
            }
            out.insert("n_obs".to_string(), JsonValue::Number(x.rows as f64));
            out.insert(
                "median_ms".to_string(),
                JsonValue::Number(median(&times_ms)),
            );
            out.insert(
                "beta".to_string(),
                JsonValue::Array(last.beta.iter().map(|&v| JsonValue::Number(v)).collect()),
            );
            out.insert(
                "std_errors".to_string(),
                JsonValue::Array(
                    last.std_errors
                        .iter()
                        .map(|&v| JsonValue::Number(v))
                        .collect(),
                ),
            );
        }
        other => {
            return Err(GenmodError::InvalidInput(format!(
                "unknown bench mode '{other}'"
            )));
        }
    }

    println!("{}", JsonValue::Object(out).to_json_string(true));
    Ok(())
}

fn main() {
    if let Err(err) = run_bench() {
        eprintln!("error: {err}");
        process::exit(1);
    }
}
