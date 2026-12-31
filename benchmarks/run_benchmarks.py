#!/usr/bin/env python3
"""True 5-engine same-host parity and scale benchmark suite for genmod-rs.

Evaluates genmod-rs against:
  1. Actual StataNow 19.5 SE (compute-only `timer on 1` + wall-clock)
  2. Actual R 4.6.2 (`stats::glm`, `MASS::glm.nb`, `MASS::polr`, `nnet::multinom`, `sandwich`)
  3. Python 3.12 (`statsmodels`, `scipy`, `numpy`)
  4. Symmetric pure C99 compiled with `clang -O3 -mcpu=native`

All workloads use real public empirical datasets committed in `data/`:
  - SIPP 1991 401(k) (`data/sipp1991_401k.csv`, N = 9,915; 20x empirical stress stack N = 198,300)
  - FDIC Q3 2026 Insured Banks (`data/fdic_insured_banks.csv`, N = 4,180 lending banks, 55 states)
  - CMS FY2024 Acute Care Hospitals (`data/cms_hcris_fy2024_sth.csv`, N = 2,977, 55 jurisdictions)
  - Thall & Vail (1990) Clinical Epilepsy Trial (`data/epil_thall_vail.csv`, N = 236, 59 subjects)
  - Federal Reserve Charge-Off & Delinquency Series (`data/fed_chgdel_quarterly.csv`, N = 167)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import statistics
import struct
import subprocess
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.discrete.count_model import ZeroInflatedPoisson
from statsmodels.genmod.cov_struct import Exchangeable
from statsmodels.genmod.families import Binomial, Poisson
from statsmodels.genmod.generalized_estimating_equations import GEE

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
RUST_CLI = REPO_ROOT / "target" / "release" / "genmod"
RUST_BENCH = REPO_ROOT / "target" / "release" / "genmod-bench"
RESULTS_PATH = REPO_ROOT / "benchmarks" / "results.json"
STATA_BIN = Path("/Applications/StataNow/StataSE.app/Contents/MacOS/stata-se")
R_BIN = Path("/opt/homebrew/bin/Rscript") if Path("/opt/homebrew/bin/Rscript").exists() else Path(shutil.which("Rscript") or "Rscript")


def _cmd_version(cmd: list[str]) -> str:
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        out = (proc.stdout or proc.stderr).strip().splitlines()
        return out[0].strip() if out else "unknown"
    except OSError:
        return "unavailable"


def _host_info() -> dict[str, object]:
    info: dict[str, object] = {
        "os": platform.platform(),
        "arch": platform.machine(),
    }
    if sys.platform == "darwin":
        info["cpu"] = _cmd_version(["sysctl", "-n", "machdep.cpu.brand_string"])
        ncpu = _cmd_version(["sysctl", "-n", "hw.ncpu"])
        mem = _cmd_version(["sysctl", "-n", "hw.memsize"])
        info["logical_cores"] = int(ncpu) if ncpu.isdigit() else os.cpu_count()
        info["ram_gib"] = round(int(mem) / (1024**3), 1) if mem.isdigit() else None
    else:
        info["cpu"] = platform.processor()
        info["logical_cores"] = os.cpu_count()
    return info


def _data_checksums() -> dict[str, dict[str, object]]:
    out: dict[str, dict[str, object]] = {}
    for p in sorted(DATA_DIR.glob("*.csv")):
        raw = p.read_bytes()
        df = pd.read_csv(p)
        out[p.name] = {
            "rows": len(df),
            "cols": len(df.columns),
            "bytes": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest(),
        }
    return out


def _run_rust_json(subcmd: str, payload: dict, tmp: Path, tag: str) -> dict:
    in_path = tmp / f"{tag}_in.json"
    in_path.write_text(json.dumps(payload), encoding="utf-8")
    proc = subprocess.run(
        [str(RUST_CLI), subcmd, "--input", str(in_path)],
        capture_output=True,
        check=True,
        text=True,
    )
    return json.loads(proc.stdout)


def _measure_wall_and_rss(cmd: list[str], runs: int = 3) -> tuple[float, float]:
    use_time_l = sys.platform == "darwin" and Path("/usr/bin/time").exists()
    times_ms: list[float] = []
    rss_mibs: list[float] = []
    for _ in range(runs):
        full_cmd = ["/usr/bin/time", "-l", *cmd] if use_time_l else cmd
        t0 = time.perf_counter()
        proc = subprocess.run(full_cmd, capture_output=True, check=True)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
        if use_time_l:
            stderr_txt = proc.stderr.decode("utf-8", errors="replace")
            m = re.search(r"(\d+)\s+maximum resident set size", stderr_txt)
            if m:
                rss_mibs.append(int(m.group(1)) / (1024.0 * 1024.0))
    return float(statistics.median(times_ms)), float(statistics.median(rss_mibs)) if rss_mibs else 0.0


def _delong_python_ref(y: np.ndarray, predictors: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pos = np.where(y > 0.5)[0]
    neg = np.where(y < 0.5)[0]
    n1, n0 = len(pos), len(neg)
    m = len(predictors)
    aucs = np.zeros(m)
    v10 = np.zeros((m, n1))
    v01 = np.zeros((m, n0))
    for r, sc in enumerate(predictors):
        r_all = stats.rankdata(sc, method="average")
        r_pos = stats.rankdata(sc[pos], method="average")
        r_neg = stats.rankdata(sc[neg], method="average")
        v10[r] = (r_all[pos] - r_pos) / n0
        v01[r] = (n1 - (r_all[neg] - r_neg)) / n1
        aucs[r] = np.mean(v10[r])
    s10 = np.cov(v10, ddof=1) / n1
    s01 = np.cov(v01, ddof=1) / n0
    cov = s10 + s01
    se = np.sqrt(np.diag(cov))
    return aucs, se, cov


def _parse_kv_file(path: Path) -> dict[str, list[float]]:
    parsed: dict[str, list[float]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            vals = [float(x.strip()) for x in v.split(",") if x.strip()]
            parsed[k.strip()] = vals
    return parsed


def _write_c_binary(path: Path, x: np.ndarray, y: np.ndarray) -> None:
    n, p = x.shape
    x64 = np.ascontiguousarray(x, dtype=np.float64)
    y64 = np.ascontiguousarray(y, dtype=np.float64)
    with open(path, "wb") as fh:
        fh.write(struct.pack("<ii", n, p))
        fh.write(x64.tobytes())
        fh.write(y64.tobytes())


def _prepare_real_datasets(tmp: Path) -> dict[str, object]:
    # 1. SIPP 1991 401(k)
    sipp = pd.read_csv(DATA_DIR / "sipp1991_401k.csv")
    sipp_prep = sipp[["p401", "age", "inc", "educ", "fsize", "marr", "twoearn", "db", "hown"]].copy()
    sipp_prep["inc_10k"] = sipp_prep["inc"] / 10000.0
    sipp_cols = ["p401", "age", "inc_10k", "educ", "fsize", "marr", "twoearn", "db", "hown"]
    sipp_prep = sipp_prep[sipp_cols]
    sipp_csv = tmp / "sipp_prepped.csv"
    sipp_prep.to_csv(sipp_csv, index=False)

    # 20x empirical stack (N = 198,300, p = 9) for large-scale kernel throughput benchmark
    sipp_big = pd.concat([sipp_prep] * 20, ignore_index=True)
    sipp_big_csv = tmp / "sipp_scale_20x.csv"
    sipp_big.to_csv(sipp_big_csv, index=False)

    # 2. CMS FY2024 Acute Care Hospitals
    cms = pd.read_csv(DATA_DIR / "cms_hcris_fy2024_sth.csv")
    cms_prep = pd.DataFrame({
        "state": cms["state"],
        "total_costs_m": cms["total_costs"] / 1e6,
        "log_beds": np.log(np.maximum(cms["beds"], 1.0)),
        "teaching": cms["teaching"].astype(float),
        "rural": cms["rural"].astype(float),
        "ownership": cms["ownership"].astype(float),
        "log_wage": np.log(np.maximum(cms["wage_fte"], 1.0)),
        "discharges": cms["discharges"].astype(float),
    })
    cms_csv = tmp / "cms_prepped.csv"
    cms_prep.to_csv(cms_csv, index=False)

    # 3. FDIC Q3 2026 Insured Commercial Banks (4,180 lending banks across 55 US states/territories)
    fdic = pd.read_csv(DATA_DIR / "fdic_insured_banks.csv")
    mask = (fdic["asset_m"] > 0) & (fdic["lnlsgr_m"] > 0) & (fdic["eqtot_m"] > 0)
    fd = fdic.loc[mask].copy().reset_index(drop=True)
    npl_ratio = np.maximum(fd["nclnls_m"] / fd["lnlsgr_m"], 0.0)
    state_codes, _ = pd.factorize(fd["state"], sort=True)
    charter_map = {"NM": 0, "SM": 1, "N": 2}
    fdic_prep = pd.DataFrame({
        "state_id": state_codes.astype(int),
        "log_asset": np.log(fd["asset_m"]),
        "eq_ratio": np.clip(100.0 * fd["eqtot_m"] / fd["asset_m"], 0.0, 100.0),
        "cre_share": np.clip(fd["ead_cre_m"] / fd["lnlsgr_m"], 0.0, 1.0),
        "ci_share": np.clip(fd["ead_ci_m"] / fd["lnlsgr_m"], 0.0, 1.0),
        "res_share": np.clip(fd["ead_res_m"] / fd["lnlsgr_m"], 0.0, 1.0),
        "y_stress": (npl_ratio > 0.02).astype(int),
        "y_severe": (npl_ratio > 0.05).astype(int),
        "npl_pct": npl_ratio * 100.0,
        "npl_tier": np.where(
            fd["nclnls_m"] <= 0.0,
            0,
            np.where(npl_ratio <= 0.01, 1, np.where(npl_ratio <= 0.02, 2, 3)),
        ),
        "charter": fd["bkclass"].map(lambda c: charter_map.get(c, 3)).astype(int),
    })
    fdic_csv = tmp / "fdic_prepped.csv"
    fdic_prep.to_csv(fdic_csv, index=False)

    # 4. Thall & Vail (1990) Clinical Trial
    epil = pd.read_csv(DATA_DIR / "epil_thall_vail.csv")
    epil_prep = pd.DataFrame({
        "subject": epil["subject"].astype(int),
        "period": epil["period"].astype(int),
        "y": epil["y"].astype(float),
        "trt_num": (epil["trt"] == "progabide").astype(float),
        "lbase": epil["lbase"].astype(float),
        "lage": epil["lage"].astype(float),
        "v4": epil["V4"].astype(float),
    })
    epil_csv = tmp / "epil_prepped.csv"
    epil_prep.to_csv(epil_csv, index=False)

    # 5. Small-sample binary clinical table (12 placebo + 12 progabide baseline patients from epil)
    # Used for exact conditional logistic regression parity vs Stata `exlogistic`
    ep_p1 = epil_prep[epil_prep["period"] == 1]
    ep_sub = pd.concat([ep_p1[ep_p1["trt_num"] == 0].head(12), ep_p1[ep_p1["trt_num"] == 1].head(12)], ignore_index=True)
    exact_df = pd.DataFrame({
        "y": (ep_sub["y"] >= 6).astype(int),
        "x1": ep_sub["trt_num"].astype(int),
        "x2": (ep_sub["lbase"] > 0).astype(int),
    })
    exact_df.to_csv(tmp / "exact_table.csv", index=False)

    return {
        "sipp": sipp_prep,
        "sipp_big": sipp_big,
        "cms": cms_prep,
        "fdic": fdic_prep,
        "epil": epil_prep,
        "exact": exact_df,
        "sipp_csv": sipp_csv,
        "sipp_big_csv": sipp_big_csv,
        "cms_csv": cms_csv,
        "fdic_csv": fdic_csv,
        "epil_csv": epil_csv,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 5-engine real-data SOTA v2 benchmarks for genmod-rs")
    parser.add_argument("--check", action="store_true", help="Verify parity & timings without overwriting results.json")
    parser.add_argument("--runs", type=int, default=7, help="Number of timed in-process benchmark runs (>= 7)")
    parser.add_argument("--out", type=Path, default=None, help="Optional output JSON path")
    args = parser.parse_args()

    if not RUST_CLI.exists() or not RUST_BENCH.exists():
        subprocess.run(["cargo", "build", "--release", "--bins"], cwd=REPO_ROOT, check=True)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        ds = _prepare_real_datasets(tmp)
        sipp: pd.DataFrame = ds["sipp"]  # type: ignore[assignment]
        sipp_big: pd.DataFrame = ds["sipp_big"]  # type: ignore[assignment]
        cms: pd.DataFrame = ds["cms"]  # type: ignore[assignment]
        fdic: pd.DataFrame = ds["fdic"]  # type: ignore[assignment]
        epil: pd.DataFrame = ds["epil"]  # type: ignore[assignment]
        exact_df: pd.DataFrame = ds["exact"]  # type: ignore[assignment]

        # Compile symmetric C99 reference (-O3 -mcpu=native)
        c_bin = tmp / "bench_c"
        subprocess.run(
            ["clang", "-O3", "-mcpu=native", str(REPO_ROOT / "benchmarks" / "bench_c.c"), "-lm", "-o", str(c_bin)],
            check=True,
        )

        # ------------------------------------------------------------------
        # A. Run Rust on all real empirical parity workloads
        # ------------------------------------------------------------------
        x_sipp = np.column_stack([
            np.ones(len(sipp)),
            sipp[["age", "inc_10k", "educ", "fsize", "marr", "twoearn", "db", "hown"]].to_numpy(),
        ])
        y_sipp = sipp["p401"].to_numpy(dtype=float)

        r_sipp = _run_rust_json(
            "glm",
            {"family": "binomial", "link": "logit", "x": x_sipp.tolist(), "y": y_sipp.tolist(), "tol": 1e-13, "vcov": "hc3", "diagnostics": True},
            tmp,
            "sipp_logit",
        )
        r_sipp_hc0 = _run_rust_json(
            "glm",
            {"family": "binomial", "link": "logit", "x": x_sipp.tolist(), "y": y_sipp.tolist(), "tol": 1e-13, "vcov": "hc0"},
            tmp,
            "sipp_hc0",
        )
        r_sipp_hc1 = _run_rust_json(
            "glm",
            {"family": "binomial", "link": "logit", "x": x_sipp.tolist(), "y": y_sipp.tolist(), "tol": 1e-13, "vcov": "hc1"},
            tmp,
            "sipp_hc1",
        )
        r_sipp_hc2 = _run_rust_json(
            "glm",
            {"family": "binomial", "link": "logit", "x": x_sipp.tolist(), "y": y_sipp.tolist(), "tol": 1e-13, "vcov": "hc2"},
            tmp,
            "sipp_hc2",
        )

        # CMS FY2024 Gamma(log) + CRV1 + NB2 MLE
        x_cms_g = np.column_stack([
            np.ones(len(cms)),
            cms[["log_beds", "teaching", "rural", "ownership", "log_wage"]].to_numpy(),
        ])
        y_cms_g = cms["total_costs_m"].to_numpy(dtype=float)
        cms_state_ids, _ = pd.factorize(cms["state"], sort=True)
        r_cms_g = _run_rust_json(
            "glm",
            {
                "family": "gamma",
                "link": "log",
                "dispersion": "pearson",
                "x": x_cms_g.tolist(),
                "y": y_cms_g.tolist(),
                "tol": 1e-14,
                "vcov": "crv1",
                "cluster_ids": cms_state_ids.astype(int).tolist(),
            },
            tmp,
            "cms_gamma",
        )
        x_cms_nb = np.column_stack([
            np.ones(len(cms)),
            cms[["teaching", "rural", "ownership"]].to_numpy(),
        ])
        r_cms_nb = _run_rust_json(
            "glm",
            {
                "family": "negative_binomial",
                "link": "log",
                "x": x_cms_nb.tolist(),
                "y": cms["discharges"].to_numpy(dtype=float).tolist(),
                "offset": cms["log_beds"].to_numpy(dtype=float).tolist(),
                "tol": 1e-12,
            },
            tmp,
            "cms_nb",
        )

        # Thall & Vail (1990) Clinical Trial Longitudinal GEE (EXCH & AR1)
        x_epil = np.column_stack([
            np.ones(len(epil)),
            epil[["trt_num", "lbase", "lage", "v4"]].to_numpy(),
        ])
        y_epil = epil["y"].to_numpy(dtype=float)
        r_epil_gee = _run_rust_json(
            "gee",
            {
                "family": "poisson",
                "link": "log",
                "corr": "exchangeable",
                "x": x_epil.tolist(),
                "y": y_epil.tolist(),
                "cluster_ids": epil["subject"].astype(int).tolist(),
                "time": epil["period"].astype(int).tolist(),
                "tol": 1e-11,
            },
            tmp,
            "epil_gee",
        )
        r_epil_ar1 = _run_rust_json(
            "gee",
            {
                "family": "poisson",
                "link": "log",
                "corr": "ar1",
                "x": x_epil.tolist(),
                "y": y_epil.tolist(),
                "cluster_ids": epil["subject"].astype(int).tolist(),
                "time": epil["period"].astype(int).tolist(),
                "tol": 1e-11,
            },
            tmp,
            "epil_ar1",
        )

        # FDIC Q3 2026: Logit (base & full), DeLong, Firth, Tweedie, Ordinal, Multinomial, State GEE
        x_fdic_full = np.column_stack([
            np.ones(len(fdic)),
            fdic[["log_asset", "eq_ratio", "cre_share", "ci_share", "res_share"]].to_numpy(),
        ])
        x_fdic_base = np.column_stack([
            np.ones(len(fdic)),
            fdic[["log_asset", "eq_ratio"]].to_numpy(),
        ])
        y_fdic_stress = fdic["y_stress"].to_numpy(dtype=float)
        r_fdic_base = _run_rust_json(
            "glm",
            {"family": "binomial", "link": "logit", "x": x_fdic_base.tolist(), "y": y_fdic_stress.tolist(), "tol": 1e-13},
            tmp,
            "fdic_base",
        )
        r_fdic_full = _run_rust_json(
            "glm",
            {"family": "binomial", "link": "logit", "x": x_fdic_full.tolist(), "y": y_fdic_stress.tolist(), "tol": 1e-13, "diagnostics": True},
            tmp,
            "fdic_full",
        )
        r_fdic_delong = _run_rust_json(
            "delong",
            {"y": y_fdic_stress.tolist(), "predictors": [r_fdic_base["mu"], r_fdic_full["mu"]]},
            tmp,
            "fdic_delong",
        )
        r_fdic_firth = _run_rust_json(
            "firth",
            {"x": x_fdic_full.tolist(), "y": fdic["y_severe"].to_numpy(dtype=float).tolist()},
            tmp,
            "fdic_firth",
        )
        r_fdic_tweedie = _run_rust_json(
            "glm",
            {"family": "tweedie", "tweedie_power": 1.5, "link": "log", "dispersion": "pearson", "x": x_fdic_full.tolist(), "y": fdic["npl_pct"].to_numpy(dtype=float).tolist()},
            tmp,
            "fdic_tweedie",
        )
        r_fdic_ord = _run_rust_json(
            "ordinal",
            {"x": fdic[["log_asset", "eq_ratio", "cre_share", "ci_share", "res_share"]].to_numpy().tolist(), "y": fdic["npl_tier"].astype(int).tolist()},
            tmp,
            "fdic_ord",
        )
        r_fdic_mn = _run_rust_json(
            "multinomial",
            {"x": x_fdic_full.tolist(), "y": fdic["charter"].astype(int).tolist()},
            tmp,
            "fdic_mn",
        )

        # Exact Conditional Logistic Regression (24 baseline epilepsy rows)
        x_exact = np.column_stack([np.ones(len(exact_df)), exact_df[["x1", "x2"]].to_numpy(dtype=float)])
        r_exact = _run_rust_json(
            "exact-logistic",
            {"x": x_exact.tolist(), "y": exact_df["y"].to_numpy(dtype=float).tolist(), "test_cols": [1, 2]},
            tmp,
            "exact_epil",
        )

        # Zero-Inflated Poisson on real SIPP 1991 household additional-members count (fsize - 1, 2,250 exact zeros)
        y_zip = (sipp["fsize"] - 1).to_numpy(dtype=float)
        x_zip = np.column_stack([np.ones(len(sipp)), sipp["age"] / 10.0, sipp["educ"] / 10.0, sipp["hown"]])
        z_zip = np.column_stack([np.ones(len(sipp)), sipp["age"] / 10.0, sipp["hown"]])
        r_zip = _run_rust_json(
            "zero-inflated",
            {"kind": "zip", "x_count": x_zip.tolist(), "z_zero": z_zip.tolist(), "y": y_zip.tolist()},
            tmp,
            "sipp_zip",
        )

        # ------------------------------------------------------------------
        # B. Run R 4.6.2, StataNow 19.5 SE, and Python reference parity + scale
        # ------------------------------------------------------------------
        r_ref: dict[str, list[float]] = {}
        r_wall_ms = 0.0
        r_rss_mib = 0.0
        if R_BIN.exists():
            subprocess.run([str(R_BIN), str(REPO_ROOT / "benchmarks" / "bench_r.R"), str(tmp), str(args.runs)], check=True, capture_output=True)
            r_ref = _parse_kv_file(tmp / "r_out.txt")
            # Also measure wall-clock & peak RSS on standalone scale R script
            r_wall_script = tmp / "r_wall.R"
            r_wall_script.write_text(
                f"""
suppressMessages(library(data.table))
d <- fread({str(ds['sipp_big_csv'])!r})
X <- cbind(1.0, d$age, d$inc_10k, d$educ, d$fsize, d$marr, d$twoearn, d$db, d$hown)
f <- glm.fit(X, as.numeric(d$p401), family = binomial(), control = glm.control(epsilon = 1e-12, maxit = 200))
cat(sprintf("%.12f\\n", f$deviance))
""",
                encoding="utf-8",
            )
            r_wall_ms, r_rss_mib = _measure_wall_and_rss([str(R_BIN), str(r_wall_script)], runs=3)

        stata_ref: dict[str, list[float]] = {}
        stata_wall_ms = 0.0
        stata_rss_mib = 0.0
        stata_version = "unavailable"
        if STATA_BIN.exists():
            stata_version = "StataNow/SE 19.5 (Apple Silicon)"
            subprocess.run(
                [str(STATA_BIN), "-b", "do", str(REPO_ROOT / "benchmarks" / "bench_stata.do"), str(tmp), str(args.runs)],
                cwd=tmp,
                check=True,
                capture_output=True,
            )
            stata_ref = _parse_kv_file(tmp / "stata_out.txt")
            # Standalone wall-clock + RSS for single Stata scale fit
            st_wall_do = tmp / "stata_wall.do"
            st_wall_do.write_text(
                f"""
version 19.5
clear all
set more off
set type double
import delimited "{ds['sipp_big_csv']}", clear
quietly glm p401 age inc_10k educ fsize marr twoearn db hown, family(binomial) link(logit) ltol(1e-12)
exit, clear
""",
                encoding="utf-8",
            )
            stata_wall_ms, stata_rss_mib = _measure_wall_and_rss([str(STATA_BIN), "-b", "do", str(st_wall_do)], runs=3)

        # Python statsmodels parity & in-process scale benchmark
        sm_sipp = sm.GLM(y_sipp, x_sipp, family=sm.families.Binomial()).fit(tol=1e-13, maxiter=200)
        sm_epil_gee = GEE(
            y_epil,
            x_epil,
            groups=epil["subject"].to_numpy(dtype=int),
            family=Poisson(),
            cov_struct=Exchangeable(),
        ).fit(ctol=1e-12, maxiter=200)
        sm_zip = ZeroInflatedPoisson(y_zip, x_zip, exog_infl=z_zip).fit(method="newton", tol=1e-12, maxiter=500, disp=False)
        dl_aucs_py, dl_se_py, dl_cov_py = _delong_python_ref(
            y_fdic_stress, [np.array(r_fdic_base["mu"]), np.array(r_fdic_full["mu"])]
        )

        # ------------------------------------------------------------------
        # C. Strict numerical parity verification across all engines
        # ------------------------------------------------------------------
        exact_diffs: list[tuple[str, float, float]] = []
        iter_diffs: list[tuple[str, float, float]] = []

        # Rust vs Python statsmodels SIPP Binomial Logit
        for j, (a, b) in enumerate(zip(r_sipp["beta"], sm_sipp.params)):
            exact_diffs.append((f"sipp_logit_py_beta[{j}]", abs(a - b), float(b)))
        for j, (a, b) in enumerate(zip(r_sipp["std_errors"], sm_sipp.bse)):
            exact_diffs.append((f"sipp_logit_py_se[{j}]", abs(a - b), float(b)))
        exact_diffs.append(("sipp_logit_py_dev", abs(r_sipp["deviance"] - sm_sipp.deviance), float(sm_sipp.deviance)))

        # Rust vs Python DeLong ROC-AUC on real FDIC banks
        for j, (a, b) in enumerate(zip(r_fdic_delong["aucs"], dl_aucs_py)):
            exact_diffs.append((f"fdic_delong_py_auc[{j}]", abs(a - b), float(b)))
        for j, (a, b) in enumerate(zip(r_fdic_delong["std_errors"], dl_se_py)):
            exact_diffs.append((f"fdic_delong_py_se[{j}]", abs(a - b), float(b)))
        for r_i in range(2):
            for c_i in range(2):
                exact_diffs.append((
                    f"fdic_delong_py_cov[{r_i},{c_i}]",
                    abs(r_fdic_delong["cov"][r_i][c_i] - dl_cov_py[r_i, c_i]),
                    float(dl_cov_py[r_i, c_i]),
                ))

        # Rust vs R 4.6.2 (SIPP GLM + HC0-HC3, CMS Gamma + CRV1 + NB2, FDIC Ordinal + Multinomial)
        if r_ref:
            for j, (a, b) in enumerate(zip(r_sipp["beta"], r_ref["sipp_logit_beta"])):
                exact_diffs.append((f"sipp_logit_r_beta[{j}]", abs(a - b), b))
            for j, (a, b) in enumerate(zip(r_sipp["std_errors"], r_ref["sipp_logit_se"])):
                exact_diffs.append((f"sipp_logit_r_se[{j}]", abs(a - b), b))
            exact_diffs.append(("sipp_logit_r_dev", abs(r_sipp["deviance"] - r_ref["sipp_logit_dev"][0]), r_ref["sipp_logit_dev"][0]))
            for label, rust_v, r_key in [
                ("hc0", r_sipp_hc0["vcov_std_errors"], "sipp_hc0"),
                ("hc1", r_sipp_hc1["vcov_std_errors"], "sipp_hc1"),
                ("hc2", r_sipp_hc2["vcov_std_errors"], "sipp_hc2"),
                ("hc3", r_sipp["vcov_std_errors"], "sipp_hc3"),
            ]:
                for j, (a, b) in enumerate(zip(rust_v, r_ref[r_key])):
                    exact_diffs.append((f"sipp_{label}_r[{j}]", abs(a - b), b))

            for j, (a, b) in enumerate(zip(r_cms_g["beta"], r_ref["cms_gamma_beta"])):
                exact_diffs.append((f"cms_gamma_r_beta[{j}]", abs(a - b), b))
            for j, (a, b) in enumerate(zip(r_cms_g["std_errors"], r_ref["cms_gamma_se"])):
                exact_diffs.append((f"cms_gamma_r_se[{j}]", abs(a - b), b))
            exact_diffs.append(("cms_gamma_r_disp", abs(r_cms_g["dispersion"] - r_ref["cms_gamma_disp"][0]), r_ref["cms_gamma_disp"][0]))
            for j, (a, b) in enumerate(zip(r_cms_g["vcov_std_errors"], r_ref["cms_gamma_crv1"])):
                exact_diffs.append((f"cms_gamma_r_crv1[{j}]", abs(a - b), b))

            for j, (a, b) in enumerate(zip(r_cms_nb["beta"], r_ref["cms_nb_beta"])):
                iter_diffs.append((f"cms_nb_r_beta[{j}]", abs(a - b), b))
            iter_diffs.append(("cms_nb_r_alpha", abs(r_cms_nb["nb_alpha"] - r_ref["cms_nb_alpha"][0]), r_ref["cms_nb_alpha"][0]))
            for j, (a, b) in enumerate(zip(r_fdic_ord["common_beta"], r_ref["fdic_ord_beta"])):
                iter_diffs.append((f"fdic_ord_r_beta[{j}]", abs(a - b), b))
            for j, (a, b) in enumerate(zip(r_fdic_ord["thresholds"], r_ref["fdic_ord_zeta"])):
                iter_diffs.append((f"fdic_ord_r_zeta[{j}]", abs(a - b), b))
            mn_flat = [v for row in r_fdic_mn["beta"] for v in row]
            for j, (a, b) in enumerate(zip(mn_flat, r_ref["fdic_mn_coef"])):
                iter_diffs.append((f"fdic_mn_r_coef[{j}]", abs(a - b), b))
            iter_diffs.append(("fdic_mn_r_ll", abs(r_fdic_mn["log_likelihood"] - r_ref["fdic_mn_ll"][0]), r_ref["fdic_mn_ll"][0]))

        # Rust vs StataNow 19.5 SE (Note: Stata puts _cons LAST!)
        if stata_ref:
            # Reorder Stata [slopes..., _cons] -> [_cons, slopes...]
            st_sipp_b = [stata_ref["sipp_logit_beta"][-1]] + stata_ref["sipp_logit_beta"][:-1]
            st_sipp_se = [stata_ref["sipp_logit_se"][-1]] + stata_ref["sipp_logit_se"][:-1]
            for j, (a, b) in enumerate(zip(r_sipp["beta"], st_sipp_b)):
                exact_diffs.append((f"sipp_logit_stata_beta[{j}]", abs(a - b), b))
            for j, (a, b) in enumerate(zip(r_sipp["std_errors"], st_sipp_se)):
                exact_diffs.append((f"sipp_logit_stata_se[{j}]", abs(a - b), b))
            exact_diffs.append(("sipp_logit_stata_dev", abs(r_sipp["deviance"] - stata_ref["sipp_logit_dev"][0]), stata_ref["sipp_logit_dev"][0]))

            st_cms_b = [stata_ref["cms_gamma_beta"][-1]] + stata_ref["cms_gamma_beta"][:-1]
            st_cms_se = [stata_ref["cms_gamma_se"][-1]] + stata_ref["cms_gamma_se"][:-1]
            for j, (a, b) in enumerate(zip(r_cms_g["beta"], st_cms_b)):
                exact_diffs.append((f"cms_gamma_stata_beta[{j}]", abs(a - b), b))
            for j, (a, b) in enumerate(zip(r_cms_g["std_errors"], st_cms_se)):
                exact_diffs.append((f"cms_gamma_stata_se[{j}]", abs(a - b), b))

            st_nb_b = [stata_ref["cms_nb_beta"][-1]] + stata_ref["cms_nb_beta"][:-1]
            for j, (a, b) in enumerate(zip(r_cms_nb["beta"], st_nb_b)):
                iter_diffs.append((f"cms_nb_stata_beta[{j}]", abs(a - b), b))
            iter_diffs.append(("cms_nb_stata_alpha", abs(r_cms_nb["nb_alpha"] - stata_ref["cms_nb_alpha"][0]), stata_ref["cms_nb_alpha"][0]))

            # DeLong ROC-AUC vs Stata roccomp/roctab
            for j, (a, b) in enumerate(zip(r_fdic_delong["aucs"], stata_ref["fdic_delong_aucs"])):
                exact_diffs.append((f"fdic_delong_stata_auc[{j}]", abs(a - b), b))
            for j, (a, b) in enumerate(zip(r_fdic_delong["std_errors"], stata_ref["fdic_delong_ses"])):
                exact_diffs.append((f"fdic_delong_stata_se[{j}]", abs(a - b), b))
            exact_diffs.append(("fdic_delong_stata_chi2", abs(r_fdic_delong["contrast"]["chi2"] - stata_ref["fdic_roc_chi2"][0]), stata_ref["fdic_roc_chi2"][0]))

            # Thall & Vail GEE Poisson EXCH vs Stata xtgee
            st_gee_b = [stata_ref["epil_gee_exch_beta"][-1]] + stata_ref["epil_gee_exch_beta"][:-1]
            for j, (a, b) in enumerate(zip(r_epil_gee["beta"], st_gee_b)):
                iter_diffs.append((f"epil_gee_stata_beta[{j}]", abs(a - b), b))

            # Exact Conditional Logistic vs Stata exlogistic
            for j, term in enumerate(r_exact["terms"]):
                iter_diffs.append((f"exact_stata_beta[{j}]", abs(term["beta"] - stata_ref["exact_beta"][j]), stata_ref["exact_beta"][j]))
                iter_diffs.append((f"exact_stata_p[{j}]", abs(term["exact_p_value"] - stata_ref["exact_p"][j]), stata_ref["exact_p"][j]))

        # GEE & ZIP vs statsmodels
        for j, (a, b) in enumerate(zip(r_epil_gee["beta"], sm_epil_gee.params)):
            iter_diffs.append((f"epil_gee_py_beta[{j}]", abs(a - b), float(b)))
        for j, (a, b) in enumerate(zip(r_epil_gee["se_sandwich"], sm_epil_gee.bse)):
            iter_diffs.append((f"epil_gee_py_se[{j}]", abs(a - b), float(b)))

        pz = len(r_zip["gamma_zero"])
        for j, (a, b) in enumerate(zip(r_zip["gamma_zero"], sm_zip.params[:pz])):
            iter_diffs.append((f"sipp_zip_py_gamma[{j}]", abs(a - b), float(b)))
        for j, (a, b) in enumerate(zip(r_zip["beta_count"], sm_zip.params[pz:])):
            iter_diffs.append((f"sipp_zip_py_beta[{j}]", abs(a - b), float(b)))

        # ------------------------------------------------------------------
        # D. Large-Scale Empirical Stress Workload (N = 198,300, p = 9 SIPP Binomial Logit)
        # ------------------------------------------------------------------
        x_big = np.column_stack([
            np.ones(len(sipp_big)),
            sipp_big[["age", "inc_10k", "educ", "fsize", "marr", "twoearn", "db", "hown"]].to_numpy(),
        ])
        y_big = sipp_big["p401"].to_numpy(dtype=float)
        c_big_bin = tmp / "sipp_big.bin"
        _write_c_binary(c_big_bin, x_big, y_big)

        # 1. Rust 1-thread in-process
        rust_1t_proc = subprocess.run(
            [
                str(RUST_BENCH), "--mode", "glm", "--csv", str(ds["sipp_csv"]),
                "--y", "p401", "--x", "age,inc_10k,educ,fsize,marr,twoearn,db,hown",
                "--family", "binomial", "--link", "logit", "--repeat", "20",
                "--threads", "1", "--runs", str(args.runs), "--tol", "1e-12",
            ],
            capture_output=True, check=True, text=True,
        )
        rust_1t = json.loads(rust_1t_proc.stdout)
        rust_1t_wall, rust_1t_rss = _measure_wall_and_rss([
            str(RUST_BENCH), "--mode", "glm", "--csv", str(ds["sipp_big_csv"]),
            "--y", "p401", "--x", "age,inc_10k,educ,fsize,marr,twoearn,db,hown",
            "--family", "binomial", "--link", "logit", "--threads", "1", "--runs", "1", "--tol", "1e-12",
        ], runs=3)

        # 2. Rust multi-thread (auto Apple M4 cores) in-process
        rust_mt_proc = subprocess.run(
            [
                str(RUST_BENCH), "--mode", "glm", "--csv", str(ds["sipp_csv"]),
                "--y", "p401", "--x", "age,inc_10k,educ,fsize,marr,twoearn,db,hown",
                "--family", "binomial", "--link", "logit", "--repeat", "20",
                "--threads", "0", "--runs", str(args.runs), "--tol", "1e-12",
            ],
            capture_output=True, check=True, text=True,
        )
        rust_mt = json.loads(rust_mt_proc.stdout)

        # 3. C99 clang -O3 -mcpu=native (1-thread in-process)
        c_proc = subprocess.run([str(c_bin), "glm", str(c_big_bin), str(args.runs)], capture_output=True, check=True, text=True)
        c_res = json.loads(c_proc.stdout)
        c_wall, c_rss = _measure_wall_and_rss([str(c_bin), "glm", str(c_big_bin), "1"], runs=3)

        # Verify Rust 1T, Rust MT, and C99 exact parity on N=198,300
        for j in range(x_big.shape[1]):
            exact_diffs.append((f"scale_rust_vs_c_beta[{j}]", abs(rust_1t["beta"][j] - c_res["beta"][j]), c_res["beta"][j]))
            exact_diffs.append((f"scale_rust1t_vs_mt_beta[{j}]", abs(rust_1t["beta"][j] - rust_mt["beta"][j]), rust_1t["beta"][j]))

        # 4. Python statsmodels in-process compute-only + wall-clock
        _ = sm.GLM(y_big, x_big, family=sm.families.Binomial()).fit(tol=1e-12, maxiter=200)
        py_times: list[float] = []
        for _ in range(args.runs):
            t0 = time.perf_counter()
            sm.GLM(y_big, x_big, family=sm.families.Binomial()).fit(tol=1e-12, maxiter=200)
            py_times.append((time.perf_counter() - t0) * 1000.0)
        py_compute_ms = float(statistics.median(py_times))
        py_wall_script = tmp / "py_wall.py"
        py_wall_script.write_text(
            f"""
import pandas as pd, numpy as np, statsmodels.api as sm
d = pd.read_csv({str(ds['sipp_big_csv'])!r})
X = np.column_stack([np.ones(len(d)), d[['age','inc_10k','educ','fsize','marr','twoearn','db','hown']].to_numpy()])
f = sm.GLM(d['p401'].to_numpy(dtype=float), X, family=sm.families.Binomial()).fit(tol=1e-12, maxiter=200)
print(f.deviance)
""",
            encoding="utf-8",
        )
        py_wall_ms, py_rss_mib = _measure_wall_and_rss([sys.executable, str(py_wall_script)], runs=3)

        # ------------------------------------------------------------------
        # E. Secondary Scale Benchmark 1: DeLong Correlated ROC-AUC (N = 198,300, 2 models)
        # ------------------------------------------------------------------
        dl_df = pd.DataFrame({
            "y": sipp["p401"].to_numpy(dtype=float),
            "s0": sm.GLM(y_sipp, x_sipp[:, :4], family=sm.families.Binomial()).fit().mu,
            "s1": sm_sipp.mu,
        })
        dl_csv = tmp / "sipp_delong.csv"
        dl_df.to_csv(dl_csv, index=False)
        rust_dl_proc = subprocess.run(
            [
                str(RUST_BENCH), "--mode", "delong", "--csv", str(dl_csv),
                "--y", "y", "--x", "s0,s1", "--no-intercept", "--repeat", "20", "--runs", str(args.runs),
            ],
            capture_output=True, check=True, text=True,
        )
        rust_dl = json.loads(rust_dl_proc.stdout)

        dl_big_x = np.tile(dl_df[["s0", "s1"]].to_numpy(dtype=float), (20, 1))
        dl_big_y = np.tile(dl_df["y"].to_numpy(dtype=float), 20)
        c_dl_bin = tmp / "delong_big.bin"
        _write_c_binary(c_dl_bin, dl_big_x, dl_big_y)
        c_dl_proc = subprocess.run([str(c_bin), "delong", str(c_dl_bin), str(args.runs)], capture_output=True, check=True, text=True)
        c_dl = json.loads(c_dl_proc.stdout)

        _ = _delong_python_ref(dl_big_y, [dl_big_x[:, 0], dl_big_x[:, 1]])
        py_dl_times: list[float] = []
        for _ in range(args.runs):
            t0 = time.perf_counter()
            _delong_python_ref(dl_big_y, [dl_big_x[:, 0], dl_big_x[:, 1]])
            py_dl_times.append((time.perf_counter() - t0) * 1000.0)
        py_dl_ms = float(statistics.median(py_dl_times))

        for j in range(2):
            exact_diffs.append((f"scale_delong_rust_vs_c_auc[{j}]", abs(rust_dl["aucs"][j] - c_dl["aucs"][j]), c_dl["aucs"][j]))
            exact_diffs.append((f"scale_delong_rust_vs_c_se[{j}]", abs(rust_dl["std_errors"][j] - c_dl["std_errors"][j]), c_dl["std_errors"][j]))

        # ------------------------------------------------------------------
        # F. Secondary Scale Benchmark 2: FDIC Q3 2026 State-Clustered GEE (N=4,180, 55 states, max cluster=380)
        # ------------------------------------------------------------------
        rust_fdic_gee_proc = subprocess.run(
            [
                str(RUST_BENCH), "--mode", "gee", "--csv", str(ds["fdic_csv"]),
                "--y", "y_stress", "--x", "log_asset,eq_ratio,cre_share,ci_share,res_share",
                "--cluster", "state_id", "--family", "binomial", "--link", "logit",
                "--corr", "exchangeable", "--runs", str(args.runs),
            ],
            capture_output=True, check=True, text=True,
        )
        rust_fdic_gee = json.loads(rust_fdic_gee_proc.stdout)

        py_gee_times: list[float] = []
        _ = GEE(y_fdic_stress, x_fdic_full, groups=fdic["state_id"].to_numpy(dtype=int), family=Binomial(), cov_struct=Exchangeable()).fit()
        for _ in range(5):
            t0 = time.perf_counter()
            py_fdic_gee = GEE(y_fdic_stress, x_fdic_full, groups=fdic["state_id"].to_numpy(dtype=int), family=Binomial(), cov_struct=Exchangeable()).fit()
            py_gee_times.append((time.perf_counter() - t0) * 1000.0)
        py_fdic_gee_ms = float(statistics.median(py_gee_times))
        for j, (a, b) in enumerate(zip(rust_fdic_gee["beta"], py_fdic_gee.params)):
            iter_diffs.append((f"fdic_gee_py_beta[{j}]", abs(a - b), float(b)))

        # Evaluate strict parity gates
        worst_exact = max(exact_diffs, key=lambda t: t[1])
        max_abs_exact = float(worst_exact[1])
        max_rel_exact = float(max(d / max(abs(ref), 1e-15) for _, d, ref in exact_diffs))
        worst_iter = max(iter_diffs, key=lambda t: t[1])
        max_abs_iter = float(worst_iter[1])

        if max_abs_exact > 1e-10:
            raise RuntimeError(f"Exact parity gate failed at {worst_exact[0]}: diff={max_abs_exact:.3e} > 1e-10")
        if max_abs_iter > 1e-6:
            raise RuntimeError(f"Iterative parity gate failed at {worst_iter[0]}: diff={max_abs_iter:.3e} > 1e-6")

        # Assemble timing summaries
        r1_ms = float(rust_1t["median_ms"])
        rmt_ms = float(rust_mt["median_ms"])
        c_ms = float(c_res["median_ms"])
        r_compute_ms = float(statistics.median(r_ref["scale_glm_compute_ms"])) if r_ref else 0.0
        stata_compute_ms = float(statistics.median(stata_ref["scale_glm_compute_ms"])) if stata_ref else 0.0
        stata_gee_ms = float(statistics.median(stata_ref["fdic_gee_compute_ms"])) if stata_ref else 0.0

        engines: dict[str, object] = {
            "rust_1t": {
                "compute_median_ms": round(r1_ms, 3),
                "wall_median_ms": round(rust_1t_wall, 3),
                "peak_rss_mib": round(rust_1t_rss, 3),
                "n_obs": int(rust_1t["n_obs"]),
                "p_cols": int(rust_1t["p_cols"]),
                "threads": 1,
                "runs": args.runs,
                "iterations": int(rust_1t["iterations"]),
            },
            "rust_mt": {
                "compute_median_ms": round(rmt_ms, 3),
                "n_obs": int(rust_mt["n_obs"]),
                "p_cols": int(rust_mt["p_cols"]),
                "threads": os.cpu_count(),
                "runs": args.runs,
                "iterations": int(rust_mt["iterations"]),
            },
            "c_clang_o3_native": {
                "compute_median_ms": round(c_ms, 3),
                "wall_median_ms": round(c_wall, 3),
                "peak_rss_mib": round(c_rss, 3),
                "n_obs": int(c_res["n_obs"]),
                "p_cols": int(c_res["p_cols"]),
                "threads": 1,
                "runs": args.runs,
                "iterations": int(c_res["iterations"]),
            },
            "python_statsmodels": {
                "compute_median_ms": round(py_compute_ms, 3),
                "wall_median_ms": round(py_wall_ms, 3),
                "peak_rss_mib": round(py_rss_mib, 3),
                "n_obs": len(sipp_big),
                "p_cols": int(x_big.shape[1]),
                "runs": args.runs,
            },
        }
        if r_ref:
            engines["r_glm"] = {
                "compute_median_ms": round(r_compute_ms, 3),
                "wall_median_ms": round(r_wall_ms, 3),
                "peak_rss_mib": round(r_rss_mib, 3),
                "n_obs": len(sipp_big),
                "p_cols": int(x_big.shape[1]),
                "runs": args.runs,
            }
        if stata_ref:
            engines["stata_19_5_se"] = {
                "compute_median_ms": round(stata_compute_ms, 3),
                "wall_median_ms": round(stata_wall_ms, 3),
                "peak_rss_mib": round(stata_rss_mib, 3),
                "n_obs": len(sipp_big),
                "p_cols": int(x_big.shape[1]),
                "runs": args.runs,
            }

        speedups: dict[str, float] = {
            "rust_1t_vs_c": round(c_ms / r1_ms, 2),
            "rust_mt_vs_c": round(c_ms / rmt_ms, 2),
            "rust_1t_vs_python": round(py_compute_ms / r1_ms, 2),
            "rust_mt_vs_python": round(py_compute_ms / rmt_ms, 2),
        }
        if r_compute_ms > 0:
            speedups["rust_1t_vs_r"] = round(r_compute_ms / r1_ms, 2)
            speedups["rust_mt_vs_r"] = round(r_compute_ms / rmt_ms, 2)
        if stata_compute_ms > 0:
            speedups["rust_1t_vs_stata"] = round(stata_compute_ms / r1_ms, 2)
            speedups["rust_mt_vs_stata"] = round(stata_compute_ms / rmt_ms, 2)

        receipt = {
            "repo": "genmod-rs",
            "version": "0.2.0-sota-v2",
            "measured_at_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "host": _host_info(),
            "toolchains": {
                "rustc": _cmd_version(["rustc", "--version"]),
                "clang": _cmd_version(["clang", "--version"]),
                "stata": stata_version,
                "r": _cmd_version([str(R_BIN), "--version"]),
                "python": f"Python {platform.python_version()} (numpy {np.__version__}, statsmodels {sm.__version__})",
            },
            "datasets": _data_checksums(),
            "scale_workload": {
                "description": "SIPP 1991 401(k) 20x stacked real empirical Binomial Logit GLM (N=198,300, p=9, tol=1e-12)",
                "engines": engines,
                "speedups": speedups,
            },
            "secondary_benchmarks": {
                "delong_roc_198k": {
                    "n_obs": int(rust_dl["n_obs"]),
                    "n_models": 2,
                    "rust_compute_ms": round(float(rust_dl["median_ms"]), 3),
                    "c_clang_o3_compute_ms": round(float(c_dl["median_ms"]), 3),
                    "python_scipy_compute_ms": round(py_dl_ms, 3),
                    "rust_vs_c": round(float(c_dl["median_ms"]) / float(rust_dl["median_ms"]), 2),
                    "rust_vs_python": round(py_dl_ms / float(rust_dl["median_ms"]), 2),
                },
                "fdic_state_gee_4180": {
                    "n_obs": int(rust_fdic_gee["n_obs"]),
                    "n_clusters": int(rust_fdic_gee["n_clusters"]),
                    "max_cluster_size": int(fdic["state_id"].value_counts().max()),
                    "corr": "exchangeable",
                    "rust_compute_ms": round(float(rust_fdic_gee["median_ms"]), 3),
                    "stata_xtgee_compute_ms": round(stata_gee_ms, 3) if stata_gee_ms > 0 else None,
                    "python_statsmodels_compute_ms": round(py_fdic_gee_ms, 3),
                    "rust_vs_stata": round(stata_gee_ms / float(rust_fdic_gee["median_ms"]), 2) if stata_gee_ms > 0 else None,
                    "rust_vs_python": round(py_fdic_gee_ms / float(rust_fdic_gee["median_ms"]), 2),
                },
            },
            "empirical_findings": {
                "sipp1991_401k_logit": {
                    "n_obs": len(sipp),
                    "deviance": round(float(r_sipp["deviance"]), 6),
                    "log_likelihood": round(float(r_sipp["log_likelihood"]), 6),
                    "c_statistic": round(float(r_sipp["binary_metrics"]["c_statistic"]), 6),
                    "brier_score": round(float(r_sipp["binary_metrics"]["brier_score"]), 6),
                    "mcfadden_r2": round(float(r_sipp["binary_metrics"]["mcfadden_r2"]), 6),
                    "beta_inc_10k": round(float(r_sipp["beta"][2]), 6),
                    "se_inc_10k_model": round(float(r_sipp["std_errors"][2]), 6),
                    "se_inc_10k_hc3": round(float(r_sipp["vcov_std_errors"][2]), 6),
                },
                "fdic_2026q3_credit_risk": {
                    "n_banks": len(fdic),
                    "n_states": int(fdic["state_id"].nunique()),
                    "n_stress_gt2pct": int(fdic["y_stress"].sum()),
                    "n_severe_gt5pct": int(fdic["y_severe"].sum()),
                    "delong_auc_baseline": round(float(r_fdic_delong["aucs"][0]), 6),
                    "delong_auc_full": round(float(r_fdic_delong["aucs"][1]), 6),
                    "delong_auc_diff": round(float(r_fdic_delong["pairwise"][0]["auc_diff"]), 6),
                    "delong_z": round(float(r_fdic_delong["pairwise"][0]["z_stat"]), 4),
                    "delong_p": float(r_fdic_delong["pairwise"][0]["p_value"]),
                    "firth_severe_beta_log_asset": round(float(r_fdic_firth["beta"][1]), 6),
                    "firth_severe_beta_eq_ratio": round(float(r_fdic_firth["beta"][2]), 6),
                    "tweedie_p15_dispersion": round(float(r_fdic_tweedie["dispersion"]), 6),
                    "gee_state_se_lz_log_asset": round(float(rust_fdic_gee["se_sandwich"][1]), 6),
                    "gee_state_se_md_log_asset": round(float(rust_fdic_gee["se_mancl_derouen"][1]), 6),
                    "gee_state_se_kc_log_asset": round(float(rust_fdic_gee["se_kauermann_carroll"][1]), 6),
                    "gee_state_se_fg_log_asset": round(float(rust_fdic_gee["se_fay_graubard"][1]), 6),
                },
                "cms_fy2024_hospitals": {
                    "n_hospitals": len(cms),
                    "gamma_beta_log_beds": round(float(r_cms_g["beta"][1]), 6),
                    "gamma_beta_teaching": round(float(r_cms_g["beta"][2]), 6),
                    "gamma_beta_log_wage": round(float(r_cms_g["beta"][5]), 6),
                    "gamma_dispersion": round(float(r_cms_g["dispersion"]), 6),
                    "gamma_se_log_beds_model": round(float(r_cms_g["std_errors"][1]), 6),
                    "gamma_se_log_beds_crv1": round(float(r_cms_g["vcov_std_errors"][1]), 6),
                    "nb2_discharges_alpha": round(float(r_cms_nb["nb_alpha"]), 6),
                },
                "epil_thall_vail_gee": {
                    "n_obs": len(epil),
                    "n_subjects": 59,
                    "exch_beta_trt": round(float(r_epil_gee["beta"][1]), 6),
                    "exch_se_lz_trt": round(float(r_epil_gee["se_sandwich"][1]), 6),
                    "exch_se_md_trt": round(float(r_epil_gee["se_mancl_derouen"][1]), 6),
                    "exch_qic": round(float(r_epil_gee["qic"]), 4),
                    "ar1_qic": round(float(r_epil_ar1["qic"]), 4),
                },
            },
            "parity": {
                "exact_checks_count": len(exact_diffs),
                "max_abs_diff": max_abs_exact,
                "max_rel_diff": max_rel_exact,
                "worst_exact_metric": worst_exact[0],
                "iterative_checks_count": len(iter_diffs),
                "iterative_max_abs_diff": max_abs_iter,
                "worst_iterative_metric": worst_iter[0],
            },
        }

        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        elif not args.check:
            RESULTS_PATH.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
