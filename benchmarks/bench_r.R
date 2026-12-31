#!/usr/bin/env Rscript
# Real-data parity & in-process scale benchmark for genmod-rs using ACTUAL R 4.6.2

suppressMessages(library(data.table))
suppressMessages(library(MASS))
suppressMessages(library(nnet))
suppressMessages(library(sandwich))

args <- commandArgs(trailingOnly = TRUE)
workdir <- args[1]
runs <- if (length(args) >= 2) as.integer(args[2]) else 7L

out_path <- file.path(workdir, "r_out.txt")
emit <- function(key, vals) {
  cat(sprintf("%s=%s\n", key, paste(sprintf("%.17g", vals), collapse = ",")))
}

# 1. SIPP 1991 Binomial Logit + HC0/HC1/HC2/HC3
sipp <- fread(file.path(workdir, "sipp_prepped.csv"))
f_sipp <- glm(
  p401 ~ age + inc_10k + educ + fsize + marr + twoearn + db + hown,
  data = sipp,
  family = binomial(),
  control = glm.control(epsilon = 1e-14, maxit = 200)
)
s_sipp <- summary(f_sipp)
se_hc0 <- sqrt(diag(vcovHC(f_sipp, type = "HC0")))
se_hc1 <- sqrt(diag(vcovHC(f_sipp, type = "HC1")))
se_hc2 <- sqrt(diag(vcovHC(f_sipp, type = "HC2")))
se_hc3 <- sqrt(diag(vcovHC(f_sipp, type = "HC3")))

# 2. CMS FY2024 Gamma(log) + NB2 MLE + CRV1
cms <- fread(file.path(workdir, "cms_prepped.csv"))
f_cms_g <- glm(
  total_costs_m ~ log_beds + teaching + rural + ownership + log_wage,
  data = cms,
  family = Gamma(link = "log"),
  control = glm.control(epsilon = 1e-16, maxit = 200)
)
s_cms_g <- summary(f_cms_g)
se_cms_crv1 <- sqrt(diag(vcovCL(f_cms_g, cluster = ~state, type = "HC1", cadjust = TRUE)))

f_cms_nb <- glm.nb(
  discharges ~ teaching + rural + ownership + offset(log_beds),
  data = cms,
  control = glm.control(epsilon = 1e-12, maxit = 200)
)

# 3. FDIC Q3 2026 Ordinal Logit & Multinomial Logit
fdic <- fread(file.path(workdir, "fdic_prepped.csv"))
fdic$npl_tier_ord <- ordered(fdic$npl_tier)
f_ord <- polr(
  npl_tier_ord ~ log_asset + eq_ratio + cre_share + ci_share + res_share,
  data = fdic,
  Hess = TRUE,
  control = list(reltol = 1e-14, maxit = 500)
)
fdic$charter_fac <- factor(fdic$charter)
f_mn <- multinom(
  charter_fac ~ log_asset + eq_ratio + cre_share + ci_share + res_share,
  data = fdic,
  trace = FALSE,
  reltol = 1e-13,
  maxit = 500
)

# 4. Scale workload: N = 198,300 stacked SIPP 1991 Binomial Logit (in-process compute-only!)
sipp_big <- fread(file.path(workdir, "sipp_scale_20x.csv"))
X_big <- cbind(
  1.0,
  sipp_big$age, sipp_big$inc_10k, sipp_big$educ, sipp_big$fsize,
  sipp_big$marr, sipp_big$twoearn, sipp_big$db, sipp_big$hown
)
y_big <- as.numeric(sipp_big$p401)
# Warmup
f_big <- glm.fit(X_big, y_big, family = binomial(), control = glm.control(epsilon = 1e-12, maxit = 200))
times_ms <- numeric(runs)
for (r in seq_len(runs)) {
  t0 <- proc.time()[["elapsed"]]
  f_big <- glm.fit(X_big, y_big, family = binomial(), control = glm.control(epsilon = 1e-12, maxit = 200))
  times_ms[r] <- (proc.time()[["elapsed"]] - t0) * 1000.0
}

sink(out_path)
emit("sipp_logit_beta", coef(f_sipp))
emit("sipp_logit_se", s_sipp$coefficients[, 2])
emit("sipp_logit_dev", deviance(f_sipp))
emit("sipp_hc0", se_hc0)
emit("sipp_hc1", se_hc1)
emit("sipp_hc2", se_hc2)
emit("sipp_hc3", se_hc3)
emit("cms_gamma_beta", coef(f_cms_g))
emit("cms_gamma_se", s_cms_g$coefficients[, 2])
emit("cms_gamma_disp", s_cms_g$dispersion)
emit("cms_gamma_crv1", se_cms_crv1)
emit("cms_nb_beta", coef(f_cms_nb))
emit("cms_nb_alpha", 1.0 / f_cms_nb$theta)
emit("fdic_ord_beta", coef(f_ord))
emit("fdic_ord_zeta", f_ord$zeta)
emit("fdic_mn_coef", as.vector(t(coef(f_mn))))
emit("fdic_mn_ll", as.numeric(logLik(f_mn)))
emit("scale_glm_compute_ms", times_ms)
emit("scale_glm_dev", f_big$deviance)
sink()
