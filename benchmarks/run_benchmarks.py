#!/usr/bin/env python3
"""Parity and scale benchmark runner for genmod-rs.

Verifies numerical parity against R (`stats::glm`, `MASS::glm.nb`, `MASS::polr`, `nnet::multinom`)
and Python (`numpy`, `scipy`, `statsmodels`), and measures wall-clock runtime and peak RSS.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import statsmodels.api as sm
from generate_data import (
    generate_delong,
    generate_gee_panel,
    generate_glm_binomial,
    generate_glm_gamma,
    generate_glm_negbin,
    generate_glm_poisson,
    generate_multinomial,
    generate_ordinal,
    generate_zip,
)
from scipy import stats
from statsmodels.discrete.count_model import ZeroInflatedPoisson
from statsmodels.genmod.cov_struct import Exchangeable
from statsmodels.genmod.families import Binomial
from statsmodels.genmod.generalized_estimating_equations import GEE

REPO_ROOT = Path(__file__).resolve().parent.parent
RUST_BIN = REPO_ROOT / "target" / "release" / "genmod"
RESULTS_PATH = REPO_ROOT / "benchmarks" / "results.json"


def _run_rust(subcmd: str, payload: dict, tmp: Path, tag: str) -> dict:
    in_path = tmp / f"{tag}_in.json"
    in_path.write_text(json.dumps(payload), encoding="utf-8")
    proc = subprocess.run(
        [str(RUST_BIN), subcmd, "--input", str(in_path)],
        capture_output=True,
        check=True,
        text=True,
    )
    return json.loads(proc.stdout)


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


def _run_r_parity(tmp: Path, pois: dict, binom: dict, gamma: dict, nb: dict, ord_d: dict, mn_d: dict) -> dict:
    """Writes CSV inputs and invokes Rscript using stats, MASS, and nnet."""
    def write_csv(name: str, x: list[list[float]], y: list[float], extra: list[float] | None = None) -> Path:
        p = tmp / f"{name}.csv"
        lines = []
        ncols = len(x[0])
        hdr = ["y"] + (["extra"] if extra is not None else []) + [f"x{j}" for j in range(ncols)]
        lines.append(",".join(hdr))
        for i, row in enumerate(x):
            vals = [repr(y[i])] + ([repr(extra[i])] if extra is not None else []) + [repr(v) for v in row]
            lines.append(",".join(vals))
        p.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return p

    p_pois = write_csv("pois", pois["x"], pois["y"], pois["offset"])
    p_binom = write_csv("binom", binom["x"], binom["y"])
    p_gamma = write_csv("gamma", gamma["x"], gamma["y"])
    p_nb = write_csv("nb", nb["x"], nb["y"])
    p_ord = write_csv("ord", ord_d["x"], ord_d["y"])
    p_mn = write_csv("mn", mn_d["x"], mn_d["y"])

    r_out_path = tmp / "r_parity_out.txt"
    r_script = tmp / "r_parity.R"
    r_script.write_text(
        f"""
suppressMessages(library(MASS))
suppressMessages(library(nnet))

d_p <- read.csv({str(p_pois)!r})
xcols_p <- grep("^x", names(d_p), value=TRUE)
f_p <- glm(as.formula(paste("y ~", paste(xcols_p, collapse="+"), "- 1 + offset(extra)")), data=d_p, family=poisson(), control=glm.control(epsilon=1e-14, maxit=200))
s_p <- summary(f_p)

d_b <- read.csv({str(p_binom)!r})
xcols_b <- grep("^x", names(d_b), value=TRUE)
f_b <- glm(as.formula(paste("y ~", paste(xcols_b, collapse="+"), "- 1")), data=d_b, family=binomial(), control=glm.control(epsilon=1e-14, maxit=200))
s_b <- summary(f_b)

d_g <- read.csv({str(p_gamma)!r})
xcols_g <- grep("^x", names(d_g), value=TRUE)
f_g <- glm(as.formula(paste("y ~", paste(xcols_g, collapse="+"), "- 1")), data=d_g, family=Gamma(link="log"), control=glm.control(epsilon=1e-16, maxit=200))
s_g <- summary(f_g)

d_nb <- read.csv({str(p_nb)!r})
xcols_nb <- grep("^x", names(d_nb), value=TRUE)
f_nb <- glm.nb(as.formula(paste("y ~", paste(xcols_nb, collapse="+"), "- 1")), data=d_nb, control=glm.control(epsilon=1e-12, maxit=200))

d_o <- read.csv({str(p_ord)!r})
d_o$y <- ordered(d_o$y)
f_o <- polr(y ~ x0 + x1, data=d_o, Hess=TRUE, control=list(reltol=1e-14, maxit=500))

d_m <- read.csv({str(p_mn)!r})
d_m$y <- factor(d_m$y)
f_m <- multinom(y ~ x1 + x2, data=d_m, trace=FALSE, reltol=1e-13, maxit=500)

emit <- function(key, vals) {{
  cat(sprintf("%s=%s\\n", key, paste(sprintf("%.17g", vals), collapse=",")))
}}
sink({str(r_out_path)!r})
emit("pois_beta", coef(f_p))
emit("pois_se", s_p$coefficients[, 2])
emit("pois_dev", deviance(f_p))
emit("binom_beta", coef(f_b))
emit("binom_se", s_b$coefficients[, 2])
emit("binom_dev", deviance(f_b))
emit("gamma_beta", coef(f_g))
emit("gamma_se", s_g$coefficients[, 2])
emit("gamma_disp", s_g$dispersion)
emit("nb_beta", coef(f_nb))
emit("nb_alpha", 1.0 / f_nb$theta)
emit("ord_beta", coef(f_o))
emit("ord_zeta", f_o$zeta)
emit("mn_coef", as.vector(t(coef(f_m))))
emit("mn_ll", as.numeric(logLik(f_m)))
sink()
""",
        encoding="utf-8",
    )
    subprocess.run(["Rscript", str(r_script)], check=True, capture_output=True, text=True)
    parsed = {}
    for line in r_out_path.read_text(encoding="utf-8").splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            parsed[k] = [float(x) for x in v.split(",")]
    return parsed


def _measure_cmd(cmd: list[str], runs: int = 5) -> tuple[float, float]:
    use_time_l = sys.platform == "darwin" and Path("/usr/bin/time").exists()
    subprocess.run(cmd, capture_output=True, check=True)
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Run genmod-rs parity & scale benchmarks")
    parser.add_argument("--check", action="store_true", help="Verify parity & timings without overwriting results.json")
    parser.add_argument("--out", type=Path, default=None, help="Optional output JSON path")
    args = parser.parse_args()

    if not RUST_BIN.exists():
        subprocess.run(["cargo", "build", "--release", "-p", "genmod-cli"], cwd=REPO_ROOT, check=True)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)

        # 1. Generate parity datasets
        pois_d = generate_glm_poisson(800, p=4, seed=101)
        binom_d = generate_glm_binomial(800, p=4, seed=102)
        gamma_d = generate_glm_gamma(800, seed=103)
        nb_d = generate_glm_negbin(800, seed=104)
        gee_d = generate_gee_panel(120, cluster_size=5, seed=105)
        zip_d = generate_zip(800, seed=106)
        ord_d = generate_ordinal(600, seed=107)
        mn_d = generate_multinomial(600, seed=108)
        delong_d = generate_delong(1000, seed=109)

        # Run Rust parity models
        r_pois = _run_rust("glm", pois_d, tmp, "pois")
        r_binom = _run_rust("glm", binom_d, tmp, "binom")
        r_gamma = _run_rust("glm", gamma_d, tmp, "gamma")
        r_nb = _run_rust("glm", nb_d, tmp, "nb")
        r_gee = _run_rust("gee", gee_d, tmp, "gee")
        r_zip = _run_rust("zero-inflated", zip_d, tmp, "zip")
        r_ord = _run_rust("ordinal", ord_d, tmp, "ord")
        r_mn = _run_rust("multinomial", mn_d, tmp, "mn")
        r_delong = _run_rust("delong", delong_d, tmp, "delong")

        # Exact closed-form / GLM / DeLong parity checks (threshold <= 1e-10)
        exact_diffs: list[tuple[float, float]] = []

        if shutil.which("Rscript"):
            r_ref = _run_r_parity(tmp, pois_d, binom_d, gamma_d, nb_d, ord_d, mn_d)
            for a, b in zip(r_pois["beta"], r_ref["pois_beta"]):
                exact_diffs.append((abs(a - b), b))
            for a, b in zip(r_pois["std_errors"], r_ref["pois_se"]):
                exact_diffs.append((abs(a - b), b))
            exact_diffs.append((abs(r_pois["deviance"] - r_ref["pois_dev"][0]), r_ref["pois_dev"][0]))

            for a, b in zip(r_binom["beta"], r_ref["binom_beta"]):
                exact_diffs.append((abs(a - b), b))
            for a, b in zip(r_binom["std_errors"], r_ref["binom_se"]):
                exact_diffs.append((abs(a - b), b))
            exact_diffs.append((abs(r_binom["deviance"] - r_ref["binom_dev"][0]), r_ref["binom_dev"][0]))

            for a, b in zip(r_gamma["beta"], r_ref["gamma_beta"]):
                exact_diffs.append((abs(a - b), b))
            for a, b in zip(r_gamma["std_errors"], r_ref["gamma_se"]):
                exact_diffs.append((abs(a - b), b))
            exact_diffs.append((abs(r_gamma["dispersion"] - r_ref["gamma_disp"][0]), r_ref["gamma_disp"][0]))
        else:
            # Fallback to statsmodels GLM if Rscript unavailable
            sm_p = sm.GLM(
                np.array(pois_d["y"]),
                np.array(pois_d["x"]),
                family=sm.families.Poisson(),
                offset=np.array(pois_d["offset"]),
            ).fit()
            for a, b in zip(r_pois["beta"], sm_p.params):
                exact_diffs.append((abs(a - b), b))

        # DeLong exact Python parity
        dl_aucs, dl_se, dl_cov = _delong_python_ref(
            np.array(delong_d["y"]),
            [np.array(p) for p in delong_d["predictors"]],
        )
        for a, b in zip(r_delong["aucs"], dl_aucs):
            exact_diffs.append((abs(a - b), b))
        for a, b in zip(r_delong["std_errors"], dl_se):
            exact_diffs.append((abs(a - b), b))
        for row_a, row_b in zip(r_delong["cov"], dl_cov):
            for a, b in zip(row_a, row_b):
                exact_diffs.append((abs(a - b), b))

        max_abs_exact = float(max(d for d, _ in exact_diffs))
        max_rel_exact = float(max(d / max(abs(ref), 1e-15) for d, ref in exact_diffs))
        if max_abs_exact > 1e-10:
            raise RuntimeError(f"GLM/DeLong exact parity failed: max_abs_diff={max_abs_exact} > 1e-10")

        # Iterative GEE / NB2 / ZIP / Ordinal / Multinomial parity checks (threshold <= 1e-6)
        iter_diffs: list[tuple[float, float]] = []

        # GEE vs statsmodels GEE
        sm_gee = GEE(
            np.array(gee_d["y"]),
            np.array(gee_d["x"]),
            groups=np.array(gee_d["cluster_ids"]),
            family=Binomial(),
            cov_struct=Exchangeable(),
        ).fit(ctol=1e-12, maxiter=200)
        for a, b in zip(r_gee["beta"], sm_gee.params):
            iter_diffs.append((abs(a - b), b))
        for a, b in zip(r_gee["se_sandwich"], sm_gee.bse):
            iter_diffs.append((abs(a - b), b))

        # ZIP vs statsmodels ZeroInflatedPoisson
        sm_zip = ZeroInflatedPoisson(
            np.array(zip_d["y"]),
            np.array(zip_d["x_count"]),
            exog_infl=np.array(zip_d["z_zero"]),
        ).fit(method="newton", tol=1e-12, maxiter=500, disp=False)
        pz = len(r_zip["gamma_zero"])
        for a, b in zip(r_zip["gamma_zero"], sm_zip.params[:pz]):
            iter_diffs.append((abs(a - b), b))
        for a, b in zip(r_zip["beta_count"], sm_zip.params[pz:]):
            iter_diffs.append((abs(a - b), b))

        if shutil.which("Rscript"):
            for a, b in zip(r_nb["beta"], r_ref["nb_beta"]):
                iter_diffs.append((abs(a - b), b))
            iter_diffs.append((abs(r_nb["nb_alpha"] - r_ref["nb_alpha"][0]), r_ref["nb_alpha"][0]))
            for a, b in zip(r_ord["common_beta"], r_ref["ord_beta"]):
                iter_diffs.append((abs(a - b), b))
            for a, b in zip(r_ord["thresholds"], r_ref["ord_zeta"]):
                iter_diffs.append((abs(a - b), b))
            mn_flat = [v for row in r_mn["beta"] for v in row]
            for a, b in zip(mn_flat, r_ref["mn_coef"]):
                iter_diffs.append((abs(a - b), b))
            iter_diffs.append((abs(r_mn["log_likelihood"] - r_ref["mn_ll"][0]), r_ref["mn_ll"][0]))

        max_abs_iter = float(max(d for d, _ in iter_diffs))
        if max_abs_iter > 1e-6:
            raise RuntimeError(f"Iterative GEE/NB/ZIP/Ordinal parity failed: max_abs_diff={max_abs_iter} > 1e-6")

        # 2. Scale workload: N = 50,000 Binomial Logit GLM (p = 8) across Rust, Python statsmodels, and R stats::glm
        scale_n = 50000
        scale_payload = generate_glm_binomial(scale_n, p=8, seed=20261299)
        scale_json = tmp / "scale_binom.json"
        scale_json.write_text(json.dumps(scale_payload), encoding="utf-8")

        rust_ms, rust_rss = _measure_cmd([str(RUST_BIN), "glm", "--input", str(scale_json)], runs=5)

        py_scale = tmp / "py_scale.py"
        py_scale.write_text(
            """
import json, sys, numpy as np, statsmodels.api as sm
with open(sys.argv[1], "r", encoding="utf-8") as fh:
    d = json.load(fh)
x = np.asarray(d["x"], dtype=np.float64)
y = np.asarray(d["y"], dtype=np.float64)
res = sm.GLM(y, x, family=sm.families.Binomial()).fit()
print(json.dumps({"beta": res.params.tolist()}))
""",
            encoding="utf-8",
        )
        py_ms, py_rss = _measure_cmd([sys.executable, str(py_scale), str(scale_json)], runs=5)

        engines = {
            "rust_m5": {
                "median_ms": round(rust_ms, 3),
                "scale_ms_median": round(rust_ms, 3),
                "peak_rss_mib": round(rust_rss, 3),
                "n_obs": scale_n,
                "threads": 1,
            },
            "python_m5": {
                "median_ms": round(py_ms, 3),
                "scale_ms_median": round(py_ms, 3),
                "peak_rss_mib": round(py_rss, 3),
                "n_obs": scale_n,
            },
        }
        speedups = {
            "rust_vs_python": round(py_ms / rust_ms, 2) if rust_ms > 0 else 0.0,
        }

        if shutil.which("Rscript"):
            r_scale_csv = tmp / "scale_binom.csv"
            x_arr = scale_payload["x"]
            y_arr = scale_payload["y"]
            cols = len(x_arr[0])
            lines = [",".join(["y"] + [f"x{j}" for j in range(cols)])]
            for i in range(scale_n):
                lines.append(",".join([repr(y_arr[i])] + [repr(v) for v in x_arr[i]]))
            r_scale_csv.write_text("\n".join(lines) + "\n", encoding="utf-8")
            r_scale_script = tmp / "r_scale.R"
            r_scale_script.write_text(
                f"""
d <- read.csv({str(r_scale_csv)!r})
xcols <- grep("^x", names(d), value=TRUE)
f <- glm(as.formula(paste("y ~", paste(xcols, collapse="+"), "- 1")), data=d, family=binomial())
cat(sprintf("%.12f\\n", deviance(f)))
""",
                encoding="utf-8",
            )
            r_ms, r_rss = _measure_cmd(["Rscript", str(r_scale_script)], runs=5)
            engines["r_m5"] = {
                "median_ms": round(r_ms, 3),
                "scale_ms_median": round(r_ms, 3),
                "peak_rss_mib": round(r_rss, 3),
                "n_obs": scale_n,
            }
            speedups["rust_vs_r"] = round(r_ms / rust_ms, 2) if rust_ms > 0 else 0.0

        receipt = {
            "repo": "genmod-rs",
            "crate": "genmod",
            "domain": "health",
            "measured_at_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "primary_host": "m5",
            "engines": engines,
            "speedups": speedups,
            "parity": {
                "max_abs_diff": max_abs_exact,
                "max_rel_diff": max_rel_exact,
                "iterative_max_abs_diff": max_abs_iter,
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
