* Real-data parity & scale benchmark for genmod-rs using ACTUAL StataNow 19.5 SE
* Usage: stata-se -b do benchmarks/bench_stata.do <work_dir> <runs>

version 19.5
clear all
set more off
set type double
set matsize 800

args workdir runs
if "`runs'" == "" local runs = 7

file open fh using "`workdir'/stata_out.txt", write replace

program define emit_vec
    args fh_name key matname
    local cols = colsof(`matname')
    local line "`key'="
    forvalues j = 1/`cols' {
        local v = `matname'[1, `j']
        if `j' > 1 local line "`line',"
        local line "`line'`: display %21.15g `v''"
    }
    file write `fh_name' "`line'" _n
end

* -------------------------------------------------------------------
* 1. SIPP 1991 401(k) Binomial Logit GLM (N = 9,915, p = 9)
* -------------------------------------------------------------------
import delimited "`workdir'/sipp_prepped.csv", clear
glm p401 age inc_10k educ fsize marr twoearn db hown, family(binomial) link(logit) vce(eim) ltol(1e-14)
matrix b = e(b)
matrix V = e(V)
matrix se = J(1, colsof(b), 0)
forvalues j = 1/`=colsof(b)' {
    matrix se[1, `j'] = sqrt(V[`j', `j'])
}
emit_vec fh "sipp_logit_beta" b
emit_vec fh "sipp_logit_se" se
file write fh "sipp_logit_dev=" "`: display %21.15g e(deviance)'" _n
file write fh "sipp_logit_ll=" "`: display %21.15g e(ll)'" _n

* -------------------------------------------------------------------
* 2. CMS FY2024 Hospitals Gamma(log) GLM & NB2 MLE (N = 2,977)
* -------------------------------------------------------------------
import delimited "`workdir'/cms_prepped.csv", clear
glm total_costs_m log_beds teaching rural ownership log_wage, family(gamma) link(log) vce(eim) scale(x2) ltol(1e-14)
matrix b = e(b)
matrix V = e(V)
matrix se = J(1, colsof(b), 0)
forvalues j = 1/`=colsof(b)' {
    matrix se[1, `j'] = sqrt(V[`j', `j'])
}
emit_vec fh "cms_gamma_beta" b
emit_vec fh "cms_gamma_se" se
file write fh "cms_gamma_disp=" "`: display %21.15g e(dispers_p)'" _n

nbreg discharges teaching rural ownership, offset(log_beds)
matrix b = e(b)
local alpha = exp(b[1, colsof(b)])
matrix b_mean = b[1, 1..`=colsof(b)-1']
emit_vec fh "cms_nb_beta" b_mean
file write fh "cms_nb_alpha=" "`: display %21.15g `alpha''" _n

* -------------------------------------------------------------------
* 3. Thall & Vail (1990) Clinical Trial Longitudinal GEE (N = 236, 59 subjects)
* -------------------------------------------------------------------
import delimited "`workdir'/epil_prepped.csv", clear
xtset subject period
xtgee y trt_num lbase lage v4, family(poisson) link(log) corr(exchangeable) scale(x2) nmp vce(robust) tol(1e-12)
matrix b = e(b)
matrix V = e(V)
matrix se = J(1, colsof(b), 0)
forvalues j = 1/`=colsof(b)' {
    matrix se[1, `j'] = sqrt(V[`j', `j'])
}
emit_vec fh "epil_gee_exch_beta" b
emit_vec fh "epil_gee_exch_se" se

* -------------------------------------------------------------------
* 4. FDIC Q3 2026 Commercial Banks: Ordinal, Multinomial, DeLong ROC, State GEE
* -------------------------------------------------------------------
import delimited "`workdir'/fdic_prepped.csv", clear
ologit npl_tier log_asset eq_ratio cre_share ci_share res_share
matrix b = e(b)
emit_vec fh "fdic_ologit_b" b
file write fh "fdic_ologit_ll=" "`: display %21.15g e(ll)'" _n

mlogit charter log_asset eq_ratio cre_share ci_share res_share, baseoutcome(0)
matrix b = e(b)
emit_vec fh "fdic_mlogit_b" b
file write fh "fdic_mlogit_ll=" "`: display %21.15g e(ll)'" _n

* Correlated DeLong ROC-AUC comparison (built-in Stata roccomp)
quietly logit y_stress log_asset eq_ratio
predict double p_base, pr
quietly logit y_stress log_asset eq_ratio cre_share ci_share res_share
predict double p_full, pr
roccomp y_stress p_base p_full
file write fh "fdic_roc_chi2=" "`: display %21.15g r(chi2)'" _n
file write fh "fdic_roc_p=" "`: display %21.15g r(p)'" _n
quietly roctab y_stress p_base
local a_base = r(area)
local s_base = r(se)
quietly roctab y_stress p_full
local a_full = r(area)
local s_full = r(se)
file write fh "fdic_delong_aucs=" "`: display %21.15g `a_base''" "," "`: display %21.15g `a_full''" _n
file write fh "fdic_delong_ses=" "`: display %21.15g `s_base''" "," "`: display %21.15g `s_full''" _n

* State-clustered GEE on FDIC Q3 2026 (55 US states/territories, N=4,180)
xtset state_id
timer clear 2
quietly xtgee y_stress log_asset eq_ratio cre_share ci_share res_share, family(binomial) link(logit) corr(exchangeable) vce(robust)
local gee_times ""
forvalues r = 1/5 {
    timer clear 2
    timer on 2
    quietly xtgee y_stress log_asset eq_ratio cre_share ci_share res_share, family(binomial) link(logit) corr(exchangeable) vce(robust)
    timer off 2
    quietly timer list 2
    local ms = r(t2) * 1000.0
    if `r' > 1 local gee_times "`gee_times',"
    local gee_times "`gee_times'`: display %15.6f `ms''"
}
file write fh "fdic_gee_compute_ms=`gee_times'" _n
matrix b = e(b)
emit_vec fh "fdic_gee_beta" b

* -------------------------------------------------------------------
* 5. Exact Conditional Logistic Regression (exlogistic)
* -------------------------------------------------------------------
import delimited "`workdir'/exact_table.csv", clear
exlogistic y x1 x2
matrix b = e(b)
matrix pv = e(p_probtest)
emit_vec fh "exact_beta" b
emit_vec fh "exact_p" pv

* -------------------------------------------------------------------
* 6. Scale Workload: N = 198,300 Stacked SIPP 1991 Binomial Logit GLM
* -------------------------------------------------------------------
import delimited "`workdir'/sipp_scale_20x.csv", clear
* Warmup
quietly glm p401 age inc_10k educ fsize marr twoearn db hown, family(binomial) link(logit) vce(eim) ltol(1e-14)
local scale_times ""
forvalues r = 1/`runs' {
    timer clear 1
    timer on 1
    quietly glm p401 age inc_10k educ fsize marr twoearn db hown, family(binomial) link(logit) vce(eim) ltol(1e-14)
    timer off 1
    quietly timer list 1
    local ms = r(t1) * 1000.0
    if `r' > 1 local scale_times "`scale_times',"
    local scale_times "`scale_times'`: display %15.6f `ms''"
}
file write fh "scale_glm_compute_ms=`scale_times'" _n
file write fh "scale_glm_dev=" "`: display %21.15g e(deviance)'" _n

file close fh
exit, clear
