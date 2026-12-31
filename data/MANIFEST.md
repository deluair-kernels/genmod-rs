# Real Empirical Dataset Manifest

All datasets committed in `data/` are public-domain or canonical empirical datasets used for cross-engine numerical parity, empirical modeling validation, and same-host speed benchmarking. Total committed size: **1.57 MB** (limit <= 3 MB).

| File | Source & Vintage | Domain | Rows | Cols | Missing Cells | Size (bytes) | SHA-256 |
|---|---|---|---:|---:|---:|---:|---|
| `fdic_insured_banks.csv` | FDIC Call Reports / Institution Directory (Q3 2026, `repdte = 20260930`), US FDIC-insured commercial & savings banks | Enterprise Banking & Credit Risk | 4,214 | 19 | 0 | 564,689 | `6401eb50751d1d5673a06f046adf185ca3d4096a10206e04e7ab5a837958332f` |
| `cms_hcris_fy2024_sth.csv` | CMS Healthcare Cost Report Information System (HCRIS FY2024, Short-Term Acute Care Hospitals) | Healthcare & Hospital Operations | 2,977 | 18 | 0 | 461,270 | `610e1b61c4cbe36a2cca7e1cf853f60874140638bb40924c62bf0945a63dcdf3` |
| `sipp1991_401k.csv` | US Census Bureau SIPP 1991 401(k) Participation Dataset (Abadie 2003; Chernozhukov & Hansen 2004) | Household Finance & Binary Choice | 9,915 | 14 | 0 | 510,098 | `d4d4a8a4a06f7ebf89b9b9b96139ef0c2ca31178be728770d6c747f8dc8f51c4` |
| `fed_chgdel_quarterly.csv` | Federal Reserve Board Charge-Off and Delinquency Rates on Loans and Leases at Commercial Banks (1985Q1–2026Q3) | Macro Credit Risk Time Series (with real missingness) | 167 | 17 | 168 | 19,083 | `c9965de26ea6bf0a48ea9be838138b9149f5d4ab9f34c62e40a8206e8c1ace4e` |
| `epil_thall_vail.csv` | Thall & Vail (1990) Progabide Clinical Trial of Epileptic Seizures (exported via R `MASS::epil`, 59 patients x 4 clinical visits) | Clinical Longitudinal Trial (GEE) | 236 | 9 | 0 | 14,894 | `369ed906fe95234bcddc239e6d6b992034728f3f1d6fb75e09844f21f3fb36c8` |

## Empirical Workloads Mapped to `genmod-rs`

1. **FDIC Q3 2026 Commercial Banks (`fdic_insured_banks.csv`, 4,214 banks across 55 US states/territories)**:
   - **Tweedie (`p = 1.5`) & Gamma GLMs**: Noncurrent loan severity (`nclnls_m`, 512 exact zeros + 3,702 positive balances) on log assets, CET1 capital ratio, C&I/CRE/residential loan shares.
   - **Binomial Logit, Firth Penalized Logistic & DeLong ROC-AUC**: Elevated credit-stress indicator (`nclnls_m / lnlsgr_m > 0.02`, 530 events) and severe-stress rare-event indicator (`> 0.05`, 99 events), comparing nested credit-risk scorecards via correlated DeLong ROC-AUC tests.
   - **Ordinal Logit (Cumulative & Partial PO)**: Credit-risk tier (`NPL = 0`, `(0, 1%]`, `(1%, 2%]`, `> 2%`).
   - **Multinomial Logit**: Bank charter class (`NM`, `SM`, `N`, `SI/SB/SL/OI`).
   - **State-Clustered GEE (`EXCH`, 55 clusters, max cluster size 380)**: Marginal bank risk with Liang-Zeger, Mancl-DeRouen, Kauermann-Carroll, and Fay-Graubard small-sample SEs.
2. **CMS FY2024 Acute Care Hospitals (`cms_hcris_fy2024_sth.csv`, 2,977 hospitals across 55 jurisdictions)**:
   - **Gamma (Log link) & Inverse-Gaussian GLMs**: Hospital `total_costs` and `alos` on `log(beds)`, `teaching`, `rural`, `ownership`, `log(wage_fte)`.
   - **Poisson & Negative Binomial (NB2 MLE) GLMs**: Hospital `discharges` with `offset(log(beds))`.
   - **State-Clustered GEE & CRV1–CRV3**: State-level clustering of hospital cost structure and teaching status.
3. **SIPP 1991 401(k) Households (`sipp1991_401k.csv`, 9,915 households)**:
   - **Binomial Logit / Probit / CLogLog GLMs & HC0–HC3**: 401(k) participation (`p401`) and IRA ownership (`pira`) on `age`, `inc`, `educ`, `fsize`, `marr`, `twoearn`, `db`, `hown`, plus exact cross-engine parity against StataNow 19.5 SE, R 4.6.2, Python `statsmodels`, and C (`clang -O3 -mcpu=native`).
   - **Large-Scale Empirical Stress Workload**: Deterministic 20x stacked empirical panel (`N = 198,300` rows, `p = 9` real SIPP covariates) used solely to measure pure in-process kernel throughput and memory footprint across all 5 engines at scale without fabricating synthetic distributions.
4. **Thall & Vail (1990) Clinical Trial (`epil_thall_vail.csv`, 59 patients x 4 periods = 236 visits)**:
   - **Longitudinal GEE (`IND`, `EXCH`, `AR(1)`, `MDEP(2)`, `UN`)**: Poisson count GEE of seizure counts `y` on `trt`, `lbase`, `lage`, `V4`, with `QIC`/`QICu` selection and exact cross-engine parity against Stata `xtgee` and Python `statsmodels.GEE`.
5. **Federal Reserve Charge-Off & Delinquency Series (`fed_chgdel_quarterly.csv`, 167 quarters, 168 missing cells)**:
   - **Real-World Missing-Data CSV Ingestion & HAC (Newey-West) Inference**: Validates RFC-4180 CSV loading, listwise deletion of historical missing series (`chg_cre`, `chg_res`), and Newey-West autocorrelation-consistent standard errors.
