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
