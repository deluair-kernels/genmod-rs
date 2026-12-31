use genmod_core::JsonValue;
use std::process::Command;

fn run_cli_stdin(subcmd: &str, json_in: &str) -> JsonValue {
    let bin = env!("CARGO_BIN_EXE_genmod");
    let mut child = Command::new(bin)
        .args([subcmd, "--input", "-"])
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .expect("spawn genmod");

    use std::io::Write;
    child
        .stdin
        .as_mut()
        .expect("stdin")
        .write_all(json_in.as_bytes())
        .expect("write");

    let out = child.wait_with_output().expect("wait");
    assert!(
        out.status.success(),
        "cli failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let txt = String::from_utf8(out.stdout).expect("utf8");
    JsonValue::parse(&txt).expect("valid json output")
}

#[test]
fn test_cli_subcommands_roundtrip() {
    let glm_res = run_cli_stdin(
        "glm",
        r#"{
            "family": "poisson",
            "link": "log",
            "x": [[1, 0], [1, 1], [1, 2], [1, 3], [1, 4], [1, 5]],
            "y": [1, 2, 4, 6, 10, 15],
            "profile_ci": true
        }"#,
    );
    assert_eq!(
        glm_res.get("converged").and_then(|v| v.as_bool()),
        Some(true)
    );
    assert!(glm_res.get("profile_cis").is_some());

    let delong_res = run_cli_stdin(
        "delong",
        r#"{
            "y": [1, 0, 1, 0, 1, 0, 1, 0],
            "predictors": [
                [0.9, 0.1, 0.8, 0.2, 0.7, 0.3, 0.6, 0.4],
                [0.8, 0.2, 0.7, 0.3, 0.6, 0.4, 0.5, 0.5]
            ]
        }"#,
    );
    let aucs = delong_res
        .get("aucs")
        .expect("aucs")
        .as_f64_vec()
        .expect("vec");
    assert!((aucs[0] - 1.0).abs() < 1e-12);
    assert!(delong_res.get("contrast").is_some());

    let zip_null_res = run_cli_stdin(
        "zero-inflated",
        r#"{
            "kind": "zip",
            "x_count": [[1, 0], [1, 0], [1, 1], [1, 1], [1, 2], [1, 2], [1, 3], [1, 3]],
            "z_zero": null,
            "y": [0, 2, 0, 3, 1, 5, 0, 8]
        }"#,
    );
    assert_eq!(
        zip_null_res.get("converged").and_then(|v| v.as_bool()),
        Some(true)
    );

    let bin = env!("CARGO_BIN_EXE_genmod");
    let bad = Command::new(bin)
        .args(["unknown-cmd"])
        .output()
        .expect("exec");
    assert!(!bad.status.success());
}

#[test]
fn test_cli_csv_real_empirical_data_and_vcov() {
    let manifest_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let root = manifest_dir
        .parent()
        .and_then(|p| p.parent())
        .expect("repo root");
    let fed_csv = root.join("data").join("fed_chgdel_quarterly.csv");
    let sipp_csv = root.join("data").join("sipp1991_401k.csv");

    let bin = env!("CARGO_BIN_EXE_genmod");
    let out_fed = Command::new(bin)
        .args([
            "glm",
            "--csv",
            fed_csv.to_str().expect("path"),
            "--y",
            "chg_total",
            "--x",
            "del_total,del_cre,del_ci",
            "--family",
            "gaussian",
            "--vcov",
            "hac",
        ])
        .output()
        .expect("run genmod csv fed");
    assert!(
        out_fed.status.success(),
        "genmod csv fed failed: {}",
        String::from_utf8_lossy(&out_fed.stderr)
    );
    let fed_json =
        JsonValue::parse(&String::from_utf8(out_fed.stdout).expect("utf8")).expect("json");
    assert_eq!(
        fed_json.get("converged").and_then(|v| v.as_bool()),
        Some(true)
    );
    assert!(fed_json.get("vcov_std_errors").is_some());

    let out_sipp = Command::new(bin)
        .args([
            "glm",
            "--csv",
            sipp_csv.to_str().expect("path"),
            "--y",
            "p401",
            "--x",
            "age,educ,fsize,marr,twoearn,db,hown",
            "--family",
            "binomial",
            "--link",
            "logit",
            "--vcov",
            "hc3",
            "--diagnostics",
        ])
        .output()
        .expect("run genmod csv sipp");
    assert!(
        out_sipp.status.success(),
        "genmod csv sipp failed: {}",
        String::from_utf8_lossy(&out_sipp.stderr)
    );
    let sipp_json =
        JsonValue::parse(&String::from_utf8(out_sipp.stdout).expect("utf8")).expect("json");
    assert_eq!(
        sipp_json.get("converged").and_then(|v| v.as_bool()),
        Some(true)
    );
    assert!(sipp_json.get("hosmer_lemeshow").is_some());
    assert!(sipp_json.get("binary_metrics").is_some());
}
