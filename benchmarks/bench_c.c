/*
 * Symmetric pure C99 reference benchmark for genmod-rs
 * Compiled with: clang -O3 -mcpu=native -lm benchmarks/bench_c.c -o <bin>
 *
 * Implements the exact same in-process Binomial Logit IRLS GLM kernel (with
 * fused X^T W X + X^T W z, Cholesky solve, deviance step-halving, model & HC0
 * sandwich covariance, and hat diagonals) and Sun & Xu (2014) O(N log N) DeLong
 * correlated ROC-AUC kernel on identical real empirical data.
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da > db) - (da < db);
}

static double median_val(double *arr, int n) {
    double *tmp = (double *)malloc((size_t)n * sizeof(double));
    memcpy(tmp, arr, (size_t)n * sizeof(double));
    qsort(tmp, (size_t)n, sizeof(double), cmp_double);
    double m = (n % 2 == 1) ? tmp[n / 2] : 0.5 * (tmp[n / 2 - 1] + tmp[n / 2]);
    free(tmp);
    return m;
}

static inline double expit_clamped(double eta) {
    if (eta > 35.0) eta = 35.0;
    if (eta < -35.0) eta = -35.0;
    double p = (eta >= 0.0) ? (1.0 / (1.0 + exp(-eta))) : (exp(eta) / (1.0 + exp(eta)));
    if (p < 1e-15) p = 1e-15;
    if (p > 1.0 - 1e-15) p = 1.0 - 1e-15;
    return p;
}

static int cholesky_decomp(const double *a, double *l, int p) {
    memset(l, 0, (size_t)(p * p) * sizeof(double));
    for (int i = 0; i < p; i++) {
        for (int j = 0; j <= i; j++) {
            double s = 0.0;
            for (int k = 0; k < j; k++) {
                s += l[i * p + k] * l[j * p + k];
            }
            if (i == j) {
                double d = a[i * p + i] - s;
                if (!(d > 1e-12 * fmax(fabs(a[i * p + i]), 1.0))) return -1;
                l[i * p + j] = sqrt(d);
            } else {
                l[i * p + j] = (a[i * p + j] - s) / l[j * p + j];
            }
        }
    }
    return 0;
}

static void cholesky_solve(const double *l, const double *b, double *x, double *tmp, int p) {
    for (int i = 0; i < p; i++) {
        double s = b[i];
        for (int k = 0; k < i; k++) s -= l[i * p + k] * tmp[k];
        tmp[i] = s / l[i * p + i];
    }
    for (int i = p - 1; i >= 0; i--) {
        double s = tmp[i];
        for (int k = i + 1; k < p; k++) s -= l[k * p + i] * x[k];
        x[i] = s / l[i * p + i];
    }
}

static int spd_inv(const double *a, double *inv, int p) {
    double *l = (double *)malloc((size_t)(p * p) * sizeof(double));
    double *rhs = (double *)calloc((size_t)p, sizeof(double));
    double *col = (double *)malloc((size_t)p * sizeof(double));
    double *tmp = (double *)malloc((size_t)p * sizeof(double));
    if (cholesky_decomp(a, l, p) != 0) {
        free(l); free(rhs); free(col); free(tmp);
        return -1;
    }
    for (int c = 0; c < p; c++) {
        memset(rhs, 0, (size_t)p * sizeof(double));
        rhs[c] = 1.0;
        cholesky_solve(l, rhs, col, tmp, p);
        for (int r = 0; r < p; r++) inv[r * p + c] = col[r];
    }
    free(l); free(rhs); free(col); free(tmp);
    return 0;
}

typedef struct {
    int iterations;
    int converged;
    double deviance;
    double *beta;
    double *se;
    double *se_rob;
} GlmCResult;

static int fit_glm_binomial_logit(
    const double *x, const double *y, int n, int p, double tol, int max_iter, GlmCResult *out
) {
    double *eta = (double *)malloc((size_t)n * sizeof(double));
    double *mu = (double *)malloc((size_t)n * sizeof(double));
    double *next_eta = (double *)malloc((size_t)n * sizeof(double));
    double *next_mu = (double *)malloc((size_t)n * sizeof(double));
    double *w_work = (double *)malloc((size_t)n * sizeof(double));
    double *xtwx = (double *)malloc((size_t)(p * p) * sizeof(double));
    double *lmat = (double *)malloc((size_t)(p * p) * sizeof(double));
    double *xtwz = (double *)malloc((size_t)p * sizeof(double));
    double *beta = (double *)calloc((size_t)p, sizeof(double));
    double *beta_prop = (double *)malloc((size_t)p * sizeof(double));
    double *delta = (double *)malloc((size_t)p * sizeof(double));
    double *next_beta = (double *)malloc((size_t)p * sizeof(double));
    double *tmp_p = (double *)malloc((size_t)p * sizeof(double));

    double deviance = 0.0;
    for (int i = 0; i < n; i++) {
        double m0 = (y[i] + 0.5) / 2.0;
        mu[i] = m0;
        eta[i] = log(m0 / (1.0 - m0));
        double t1 = (y[i] > 0.0) ? y[i] * log(y[i] / m0) : 0.0;
        double t2 = (y[i] < 1.0) ? (1.0 - y[i]) * log((1.0 - y[i]) / (1.0 - m0)) : 0.0;
        deviance += 2.0 * fmax(t1 + t2, 0.0);
    }

    int iters = 0;
    int converged = 0;

    for (int iter = 0; iter < max_iter; iter++) {
        iters = iter + 1;
        memset(xtwx, 0, (size_t)(p * p) * sizeof(double));
        memset(xtwz, 0, (size_t)p * sizeof(double));

        for (int i = 0; i < n; i++) {
            double m = mu[i];
            double wi = m * (1.0 - m);
            if (wi < 1e-18) wi = 1e-18;
            w_work[i] = wi;
            double wz = wi * eta[i] + (y[i] - m);
            const double *row = &x[(size_t)i * (size_t)p];
            for (int j = 0; j < p; j++) {
                double xj = row[j];
                xtwz[j] += wz * xj;
                double w_xj = wi * xj;
                double *xtwx_row = &xtwx[j * p];
                for (int k = j; k < p; k++) {
                    xtwx_row[k] += w_xj * row[k];
                }
            }
        }
        for (int j = 0; j < p; j++) {
            for (int k = j + 1; k < p; k++) {
                xtwx[k * p + j] = xtwx[j * p + k];
            }
        }

        if (cholesky_decomp(xtwx, lmat, p) != 0) break;
        cholesky_solve(lmat, xtwz, beta_prop, tmp_p, p);
        for (int j = 0; j < p; j++) delta[j] = beta_prop[j] - beta[j];

        double step = 1.0;
        double next_dev = deviance;
        for (int halve = 0; halve < 30; halve++) {
            for (int j = 0; j < p; j++) next_beta[j] = beta[j] + step * delta[j];
            double dev_sum = 0.0;
            for (int i = 0; i < n; i++) {
                const double *row = &x[(size_t)i * (size_t)p];
                double e = 0.0;
                for (int j = 0; j < p; j++) e += row[j] * next_beta[j];
                double m = expit_clamped(e);
                next_eta[i] = e;
                next_mu[i] = m;
                double yi = y[i];
                double t1 = (yi > 0.0) ? yi * log(yi / m) : 0.0;
                double t2 = (yi < 1.0) ? (1.0 - yi) * log((1.0 - yi) / (1.0 - m)) : 0.0;
                dev_sum += 2.0 * fmax(t1 + t2, 0.0);
            }
            if (iter == 0 || dev_sum <= deviance + 1e-10 * (1.0 + deviance) || halve == 29) {
                next_dev = dev_sum;
                break;
            }
            step *= 0.5;
        }

        double max_db = 0.0;
        for (int j = 0; j < p; j++) {
            double d = fabs(next_beta[j] - beta[j]);
            if (d > max_db) max_db = d;
        }
        double rel_dev = fabs(deviance - next_dev) / (0.1 + next_dev);
        memcpy(beta, next_beta, (size_t)p * sizeof(double));
        double *sw_e = eta; eta = next_eta; next_eta = sw_e;
        double *sw_m = mu; mu = next_mu; next_mu = sw_m;
        deviance = next_dev;

        if (iter > 0 && max_db <= tol && rel_dev <= tol) {
            converged = 1;
            break;
        }
    }

    // Post-fit Fisher information, inverse, hat diagonals, HC0 robust covariance
    memset(xtwx, 0, (size_t)(p * p) * sizeof(double));
    double *meat = (double *)calloc((size_t)(p * p), sizeof(double));
    for (int i = 0; i < n; i++) {
        double m = mu[i];
        double wi = fmax(m * (1.0 - m), 1e-18);
        w_work[i] = wi;
        double r = y[i] - m;
        double r2 = r * r;
        const double *row = &x[(size_t)i * (size_t)p];
        for (int j = 0; j < p; j++) {
            double xj = row[j];
            double w_xj = wi * xj;
            double r2_xj = r2 * xj;
            for (int k = j; k < p; k++) {
                xtwx[j * p + k] += w_xj * row[k];
                meat[j * p + k] += r2_xj * row[k];
            }
        }
    }
    for (int j = 0; j < p; j++) {
        for (int k = j + 1; k < p; k++) {
            xtwx[k * p + j] = xtwx[j * p + k];
            meat[k * p + j] = meat[j * p + k];
        }
    }
    double *inv = (double *)malloc((size_t)(p * p) * sizeof(double));
    spd_inv(xtwx, inv, p);

    double *tmp_m = (double *)calloc((size_t)(p * p), sizeof(double));
    double *cov_r = (double *)calloc((size_t)(p * p), sizeof(double));
    for (int i = 0; i < p; i++)
        for (int k = 0; k < p; k++)
            for (int j = 0; j < p; j++)
                tmp_m[i * p + j] += inv[i * p + k] * meat[k * p + j];
    for (int i = 0; i < p; i++)
        for (int k = 0; k < p; k++)
            for (int j = 0; j < p; j++)
                cov_r[i * p + j] += tmp_m[i * p + k] * inv[k * p + j];

    // Touch hat_diag so C does symmetric work to Rust
    double hat_sum = 0.0;
    for (int i = 0; i < n; i++) {
        const double *row = &x[(size_t)i * (size_t)p];
        double qf = 0.0;
        for (int a = 0; a < p; a++) {
            double off = 0.0;
            for (int b = a + 1; b < p; b++) off += inv[a * p + b] * row[b];
            qf += row[a] * (inv[a * p + a] * row[a] + 2.0 * off);
        }
        hat_sum += w_work[i] * qf;
    }
    (void)hat_sum;

    out->iterations = iters;
    out->converged = converged;
    out->deviance = deviance;
    memcpy(out->beta, beta, (size_t)p * sizeof(double));
    for (int j = 0; j < p; j++) {
        out->se[j] = sqrt(fmax(inv[j * p + j], 0.0));
        out->se_rob[j] = sqrt(fmax(cov_r[j * p + j], 0.0));
    }

    free(eta); free(mu); free(next_eta); free(next_mu); free(w_work);
    free(xtwx); free(lmat); free(xtwz); free(beta); free(beta_prop);
    free(delta); free(next_beta); free(tmp_p); free(meat); free(inv);
    free(tmp_m); free(cov_r);
    return 0;
}

typedef struct {
    double val;
    int idx;
} ScorePair;

static int cmp_score_pair(const void *a, const void *b) {
    double va = ((const ScorePair *)a)->val;
    double vb = ((const ScorePair *)b)->val;
    return (va > vb) - (va < vb);
}

static void mid_ranks_c(const double *vals, int n, double *ranks) {
    ScorePair *pairs = (ScorePair *)malloc((size_t)n * sizeof(ScorePair));
    for (int i = 0; i < n; i++) {
        pairs[i].val = vals[i];
        pairs[i].idx = i;
    }
    qsort(pairs, (size_t)n, sizeof(ScorePair), cmp_score_pair);
    int i = 0;
    while (i < n) {
        int j = i + 1;
        while (j < n && pairs[j].val == pairs[i].val) j++;
        double avg = 0.5 * (double)(i + 1 + j);
        for (int k = i; k < j; k++) ranks[pairs[k].idx] = avg;
        i = j;
    }
    free(pairs);
}

static void delong_two_c(
    const double *y, const double *s0, const double *s1, int n, double aucs[2], double ses[2]
) {
    int n1 = 0, n0 = 0;
    for (int i = 0; i < n; i++) {
        if (y[i] > 0.5) n1++; else n0++;
    }
    int *pos = (int *)malloc((size_t)n1 * sizeof(int));
    int *neg = (int *)malloc((size_t)n0 * sizeof(int));
    int p1 = 0, p0 = 0;
    for (int i = 0; i < n; i++) {
        if (y[i] > 0.5) pos[p1++] = i; else neg[p0++] = i;
    }
    const double *preds[2] = { s0, s1 };
    double *r_all = (double *)malloc((size_t)n * sizeof(double));
    double *ps = (double *)malloc((size_t)n1 * sizeof(double));
    double *ns = (double *)malloc((size_t)n0 * sizeof(double));
    double *r_pos = (double *)malloc((size_t)n1 * sizeof(double));
    double *r_neg = (double *)malloc((size_t)n0 * sizeof(double));
    double *v10[2];
    double *v01[2];
    for (int m = 0; m < 2; m++) {
        v10[m] = (double *)malloc((size_t)n1 * sizeof(double));
        v01[m] = (double *)malloc((size_t)n0 * sizeof(double));
        mid_ranks_c(preds[m], n, r_all);
        for (int k = 0; k < n1; k++) ps[k] = preds[m][pos[k]];
        for (int k = 0; k < n0; k++) ns[k] = preds[m][neg[k]];
        mid_ranks_c(ps, n1, r_pos);
        mid_ranks_c(ns, n0, r_neg);
        double sum_a = 0.0;
        for (int k = 0; k < n1; k++) {
            v10[m][k] = (r_all[pos[k]] - r_pos[k]) / (double)n0;
            sum_a += v10[m][k];
        }
        for (int k = 0; k < n0; k++) {
            v01[m][k] = ((double)n1 - (r_all[neg[k]] - r_neg[k])) / (double)n1;
        }
        aucs[m] = sum_a / (double)n1;
    }
    double d1 = (double)n1 * (double)(n1 - 1);
    double d0 = (double)n0 * (double)(n0 - 1);
    for (int m = 0; m < 2; m++) {
        double s10 = 0.0, s01 = 0.0;
        for (int k = 0; k < n1; k++) { double d = v10[m][k] - aucs[m]; s10 += d * d; }
        for (int k = 0; k < n0; k++) { double d = v01[m][k] - aucs[m]; s01 += d * d; }
        ses[m] = sqrt(fmax(s10 / d1 + s01 / d0, 0.0));
    }
    free(pos); free(neg); free(r_all); free(ps); free(ns); free(r_pos); free(r_neg);
    free(v10[0]); free(v10[1]); free(v01[0]); free(v01[1]);
}

/*
 * Binary input format:
 *   int32 n, int32 p, followed by n*p float64 X (row-major), followed by n float64 y
 * Usage:
 *   bench_c glm <bin_file> <runs>
 *   bench_c delong <bin_file> <runs>
 */
int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: %s <glm|delong> <bin_file> <runs>\n", argv[0]);
        return 1;
    }
    const char *mode = argv[1];
    const char *path = argv[2];
    int runs = atoi(argv[3]);
    if (runs < 1) runs = 7;

    FILE *fp = fopen(path, "rb");
    if (!fp) {
        fprintf(stderr, "failed to open %s\n", path);
        return 1;
    }
    int32_t dims[2];
    if (fread(dims, sizeof(int32_t), 2, fp) != 2) {
        fclose(fp);
        return 1;
    }
    int n = dims[0];
    int p = dims[1];
    double *x = (double *)malloc((size_t)n * (size_t)p * sizeof(double));
    double *y = (double *)malloc((size_t)n * sizeof(double));
    if (fread(x, sizeof(double), (size_t)n * (size_t)p, fp) != (size_t)n * (size_t)p ||
        fread(y, sizeof(double), (size_t)n, fp) != (size_t)n) {
        fclose(fp);
        return 1;
    }
    fclose(fp);

    double *times = (double *)malloc((size_t)runs * sizeof(double));

    if (strcmp(mode, "glm") == 0) {
        GlmCResult res;
        res.beta = (double *)malloc((size_t)p * sizeof(double));
        res.se = (double *)malloc((size_t)p * sizeof(double));
        res.se_rob = (double *)malloc((size_t)p * sizeof(double));
        // Warmup
        fit_glm_binomial_logit(x, y, n, p, 1e-12, 200, &res);
        for (int r = 0; r < runs; r++) {
            double t0 = now_ms();
            fit_glm_binomial_logit(x, y, n, p, 1e-12, 200, &res);
            times[r] = now_ms() - t0;
        }
        double med = median_val(times, runs);
        printf("{\n  \"mode\": \"glm\",\n  \"n_obs\": %d,\n  \"p_cols\": %d,\n  \"runs\": %d,\n", n, p, runs);
        printf("  \"median_ms\": %.6f,\n  \"iterations\": %d,\n  \"converged\": %s,\n  \"deviance\": %.15g,\n",
               med, res.iterations, res.converged ? "true" : "false", res.deviance);
        printf("  \"beta\": [");
        for (int j = 0; j < p; j++) printf("%s%.17g", j ? ", " : "", res.beta[j]);
        printf("],\n  \"std_errors\": [");
        for (int j = 0; j < p; j++) printf("%s%.17g", j ? ", " : "", res.se[j]);
        printf("]\n}\n");
        free(res.beta); free(res.se); free(res.se_rob);
    } else if (strcmp(mode, "delong") == 0) {
        double *s0 = (double *)malloc((size_t)n * sizeof(double));
        double *s1 = (double *)malloc((size_t)n * sizeof(double));
        for (int i = 0; i < n; i++) {
            s0[i] = x[(size_t)i * (size_t)p + 0];
            s1[i] = x[(size_t)i * (size_t)p + 1];
        }
        double aucs[2], ses[2];
        delong_two_c(y, s0, s1, n, aucs, ses);
        for (int r = 0; r < runs; r++) {
            double t0 = now_ms();
            delong_two_c(y, s0, s1, n, aucs, ses);
            times[r] = now_ms() - t0;
        }
        double med = median_val(times, runs);
        printf("{\n  \"mode\": \"delong\",\n  \"n_obs\": %d,\n  \"runs\": %d,\n  \"median_ms\": %.6f,\n",
               n, runs, med);
        printf("  \"aucs\": [%.17g, %.17g],\n  \"std_errors\": [%.17g, %.17g]\n}\n",
               aucs[0], aucs[1], ses[0], ses[1]);
        free(s0); free(s1);
    }

    free(times); free(x); free(y);
    return 0;
}
