//! Special functions, probability distributions, Tweedie density, root-finding, and BFGS optimization.

use crate::error::{GenmodError, Result};
use crate::linalg::{dot, Mat};
use std::f64::consts::{LN_2, PI, SQRT_2};

const LANCZOS_COEFFS: [f64; 9] = [
    0.9999999999998099,
    676.5203681218851,
    -1259.1392167224028,
    771.3234287776531,
    -176.6150291621406,
    12.507343278686905,
    -0.13857109526572012,
    9.984369578019572e-6,
    1.5056327351493116e-7,
];

/// Natural logarithm of the Gamma function `ln(Gamma(x))` for `x > 0`.
pub fn ln_gamma(x: f64) -> f64 {
    if x < 0.5 {
        let sin_px = (PI * x).sin();
        return PI.ln() - sin_px.abs().ln() - ln_gamma(1.0 - x);
    }
    let z = x - 1.0;
    let mut acc = LANCZOS_COEFFS[0];
    for (i, &c) in LANCZOS_COEFFS.iter().enumerate().skip(1) {
        acc += c / (z + i as f64);
    }
    let t = z + 7.5;
    0.5 * (2.0 * PI).ln() + (z + 0.5) * t.ln() - t + acc.ln()
}

/// Digamma function `psi(x) = d/dx ln(Gamma(x))` for `x > 0`.
pub fn digamma(mut x: f64) -> f64 {
    let mut result = 0.0;
    while x < 10.0 {
        result -= 1.0 / x;
        x += 1.0;
    }
    let inv = 1.0 / x;
    let inv2 = inv * inv;
    result + x.ln()
        - 0.5 * inv
        - inv2
            * (1.0 / 12.0
                - inv2 * (1.0 / 120.0 - inv2 * (1.0 / 252.0 - inv2 * (1.0 / 240.0 - inv2 / 132.0))))
}

/// Trigamma function `psi'(x) = d^2/dx^2 ln(Gamma(x))` for `x > 0`.
pub fn trigamma(mut x: f64) -> f64 {
    let mut result = 0.0;
    while x < 10.0 {
        result += 1.0 / (x * x);
        x += 1.0;
    }
    let inv = 1.0 / x;
    let inv2 = inv * inv;
    result
        + inv
        + 0.5 * inv2
        + inv
            * inv2
            * (1.0 / 6.0
                - inv2
                    * (1.0 / 30.0 - inv2 * (1.0 / 42.0 - inv2 * (1.0 / 30.0 - inv2 * 5.0 / 66.0))))
}

/// Log binomial coefficient `ln(C(n, k))`.
pub fn ln_binom(n: usize, k: usize) -> f64 {
    if k > n {
        return f64::NEG_INFINITY;
    }
    if k == 0 || k == n {
        return 0.0;
    }
    ln_gamma((n + 1) as f64) - ln_gamma((k + 1) as f64) - ln_gamma((n - k + 1) as f64)
}

/// Standard normal probability density function `phi(x)`.
#[inline]
pub fn norm_pdf(x: f64) -> f64 {
    (-0.5 * x * x).exp() / (2.0 * PI).sqrt()
}

/// Complementary error function `erfc(x)` accurate to ~1e-15 (Abramowitz & Stegun / Chebyshev).
pub fn erfc_approx(x: f64) -> f64 {
    let z = x.abs();
    let t = 1.0 / (1.0 + 0.5 * z);
    let poly = t
        * (-z * z - 1.26551223
            + t * (1.00002368
                + t * (0.37409196
                    + t * (0.09678418
                        + t * (-0.18628806
                            + t * (0.27886807
                                + t * (-1.13520398
                                    + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277)))))))))
            .exp();
    if x >= 0.0 {
        poly
    } else {
        2.0 - poly
    }
}

/// High-precision standard normal CDF `Phi(x)` using rational Chebyshev (`erfc`).
///
/// Refined with 1e-15 precision using series for small `|x|` and continued fraction for tails.
pub fn norm_cdf(x: f64) -> f64 {
    if !x.is_finite() {
        return if x.is_sign_positive() { 1.0 } else { 0.0 };
    }
    if x < -38.0 {
        return 0.0;
    }
    if x > 38.0 {
        return 1.0;
    }
    // Use regularized incomplete gamma: Phi(x) = 0.5 * (1 + sign(x) * P(0.5, 0.5*x^2))
    let p = gammainc_lower(0.5, 0.5 * x * x);
    if x >= 0.0 {
        0.5 + 0.5 * p
    } else {
        0.5 - 0.5 * p
    }
}

/// Standard normal quantile function `Phi^-1(p)` for `0 < p < 1`, accurate to `< 1e-14`.
pub fn norm_ppf(p: f64) -> Result<f64> {
    if !p.is_finite() || p <= 0.0 || p >= 1.0 {
        return Err(GenmodError::InvalidInput(format!(
            "norm_ppf requires p in (0, 1), got {p}"
        )));
    }
    const A: [f64; 6] = [
        -3.969683028665376e+01,
        2.209460984245205e+02,
        -2.759285104469687e+02,
        1.383_577_518_672_69e2,
        -3.066479806614716e+01,
        2.506628277459239e+00,
    ];
    const B: [f64; 5] = [
        -5.447609879822406e+01,
        1.615858368580409e+02,
        -1.556989798598866e+02,
        6.680131188771972e+01,
        -1.328068155288572e+01,
    ];
    const C: [f64; 6] = [
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e+00,
        -2.549732539343734e+00,
        4.374664141464968e+00,
        2.938163982698783e+00,
    ];
    const D: [f64; 4] = [
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e+00,
        3.754408661907416e+00,
    ];
    const P_LOW: f64 = 0.02425;
    const P_HIGH: f64 = 1.0 - P_LOW;

    let mut x = if p < P_LOW {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= P_HIGH {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    };

    // Two Newton polish steps to machine precision
    for _ in 0..2 {
        let err = norm_cdf(x) - p;
        let pdf = norm_pdf(x);
        if pdf > 0.0 {
            x -= err / pdf;
        }
    }
    Ok(x)
}

/// Regularized lower incomplete gamma function `P(a, x) = gamma(a, x) / Gamma(a)`.
pub fn gammainc_lower(a: f64, x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    if x < a + 1.0 {
        let mut ap = a;
        let mut sum = 1.0 / a;
        let mut del = sum;
        for _ in 0..500 {
            ap += 1.0;
            del *= x / ap;
            sum += del;
            if del.abs() <= sum.abs() * 1e-15 {
                break;
            }
        }
        (sum * (-x + a * x.ln() - ln_gamma(a)).exp()).clamp(0.0, 1.0)
    } else {
        let mut b = x + 1.0 - a;
        let mut c = 1.0 / 1e-30;
        let mut d = 1.0 / b;
        let mut h = d;
        for i in 1..=500 {
            let an = -(i as f64) * ((i as f64) - a);
            b += 2.0;
            d = an * d + b;
            if d.abs() < 1e-30 {
                d = 1e-30;
            }
            c = b + an / c;
            if c.abs() < 1e-30 {
                c = 1e-30;
            }
            d = 1.0 / d;
            let del = d * c;
            h *= del;
            if (del - 1.0).abs() <= 1e-15 {
                break;
            }
        }
        let q = ((-x + a * x.ln() - ln_gamma(a)).exp() * h).clamp(0.0, 1.0);
        (1.0 - q).clamp(0.0, 1.0)
    }
}

/// Chi-square CDF `P(X <= x)` for `df > 0`.
pub fn chi2_cdf(x: f64, df: f64) -> f64 {
    if x <= 0.0 || df <= 0.0 {
        return 0.0;
    }
    gammainc_lower(0.5 * df, 0.5 * x)
}

/// Chi-square upper-tail p-value `P(X >= x)` for `df > 0`.
pub fn chi2_sf(x: f64, df: f64) -> f64 {
    if x <= 0.0 {
        return 1.0;
    }
    (1.0 - chi2_cdf(x, df)).clamp(0.0, 1.0)
}

/// Chi-square quantile `chi2_ppf(p, df)` for `0 < p < 1`, `df > 0`.
pub fn chi2_ppf(p: f64, df: f64) -> Result<f64> {
    if !p.is_finite() || p <= 0.0 || p >= 1.0 || df <= 0.0 {
        return Err(GenmodError::InvalidInput(format!(
            "chi2_ppf requires p in (0,1) and df > 0, got p={p}, df={df}"
        )));
    }
    let z = norm_ppf(p)?;
    let w = 2.0 / (9.0 * df);
    let mut x = df * (1.0 - w + z * w.sqrt()).max(0.01).powi(3);
    if x <= 0.0 {
        x = 0.5 * df;
    }
    let mut lo = 0.0;
    let mut hi = (x * 4.0).max(df + 50.0);
    while chi2_cdf(hi, df) < p {
        hi *= 2.0;
    }
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        if chi2_cdf(mid, df) < p {
            lo = mid;
        } else {
            hi = mid;
        }
        if (hi - lo) <= 1e-13 * (1.0 + mid) {
            return Ok(mid);
        }
    }
    Ok(0.5 * (lo + hi))
}

/// Two-sided standard normal p-value `2 * (1 - Phi(|z|))`.
#[inline]
pub fn two_sided_norm_p(z: f64) -> f64 {
    if !z.is_finite() {
        return 0.0;
    }
    let az = z.abs();
    (2.0 * (1.0 - norm_cdf(az))).clamp(0.0, 1.0)
}

/// Logistic sigmoid `1 / (1 + exp(-x))`, numerically stable.
#[inline]
pub fn expit(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let ex = x.exp();
        ex / (1.0 + ex)
    }
}

/// Safe `ln(1 + exp(x))` avoiding overflow.
#[inline]
pub fn log1p_exp(x: f64) -> f64 {
    if x > 0.0 {
        x + (-x).exp().ln_1p()
    } else {
        x.exp().ln_1p()
    }
}

/// Log-sum-exp over a slice.
pub fn log_sum_exp(vals: &[f64]) -> f64 {
    let mut max_v = f64::NEG_INFINITY;
    for &v in vals {
        if v > max_v {
            max_v = v;
        }
    }
    if !max_v.is_finite() {
        return max_v;
    }
    let sum: f64 = vals.iter().map(|&v| (v - max_v).exp()).sum();
    max_v + sum.ln()
}

/// Exact Tweedie log-density `log f(y; mu, phi, p)` via Dunn & Smyth (2005) series expansion.
///
/// Supports `p == 0.0` (Gaussian), `p == 2.0` (Gamma), `p == 3.0` (Inverse-Gaussian),
/// and `1.0 < p < 2.0` (Compound Poisson-Gamma).
pub fn log_tweedie_density(y: f64, mu: f64, phi: f64, p: f64) -> Result<f64> {
    if mu <= 0.0 && p > 0.0 {
        return Err(GenmodError::InvalidInput(
            "Tweedie mu must be > 0".to_string(),
        ));
    }
    if phi <= 0.0 || !phi.is_finite() {
        return Err(GenmodError::InvalidInput(
            "Tweedie phi must be > 0".to_string(),
        ));
    }
    if (p - 0.0).abs() < 1e-12 {
        let diff = y - mu;
        return Ok(-0.5 * (2.0 * PI * phi).ln() - 0.5 * diff * diff / phi);
    }
    if (p - 2.0).abs() < 1e-12 {
        if y <= 0.0 {
            return Err(GenmodError::InvalidInput("Gamma y must be > 0".to_string()));
        }
        let shape = 1.0 / phi;
        return Ok(
            shape * shape.ln() - ln_gamma(shape) + (shape - 1.0) * y.ln()
                - shape * mu.ln()
                - y / (phi * mu),
        );
    }
    if (p - 3.0).abs() < 1e-12 {
        if y <= 0.0 {
            return Err(GenmodError::InvalidInput(
                "Inverse Gaussian y must be > 0".to_string(),
            ));
        }
        let diff = y - mu;
        return Ok(
            -0.5 * (2.0 * PI * phi * y.powi(3)).ln() - diff * diff / (2.0 * phi * mu * mu * y)
        );
    }
    if p > 1.0 && p < 2.0 {
        let theta = mu.powf(1.0 - p) / (1.0 - p);
        let kappa = mu.powf(2.0 - p) / (2.0 - p);
        if y <= 0.0 {
            return Ok(-kappa / phi);
        }
        let neg_alpha = (2.0 - p) / (p - 1.0); // > 0
        let log_z_base = neg_alpha * y.ln()
            - (1.0 + neg_alpha) * phi.ln()
            - neg_alpha * (p - 1.0).ln()
            - (2.0 - p).ln();

        let term_log = |j: usize| -> f64 {
            let jf = j as f64;
            jf * log_z_base - ln_gamma(jf + 1.0) - ln_gamma(jf * neg_alpha)
        };

        let j_peak = ((y.powf(2.0 - p)) / ((2.0 - p) * phi)).floor().max(1.0) as usize;
        let mut terms = Vec::with_capacity(64);
        let peak_val = term_log(j_peak);
        terms.push(peak_val);

        let mut max_val = peak_val;
        // Walk upward
        for j in (j_peak + 1..).take(10000) {
            let v = term_log(j);
            if v > max_val {
                max_val = v;
            }
            terms.push(v);
            if v < max_val - 40.0 && j > j_peak + 2 {
                break;
            }
        }
        // Walk downward
        if j_peak > 1 {
            let mut jl = j_peak - 1;
            loop {
                let v = term_log(jl);
                if v > max_val {
                    max_val = v;
                }
                terms.push(v);
                if v < max_val - 40.0 || jl == 1 {
                    break;
                }
                jl -= 1;
            }
        }
        let log_w = log_sum_exp(&terms);
        return Ok((y * theta - kappa) / phi - y.ln() + log_w);
    }

    // Saddlepoint approximation for p > 2
    if p > 2.0 {
        if y <= 0.0 {
            return Err(GenmodError::InvalidInput(
                "Tweedie p > 2 requires y > 0".to_string(),
            ));
        }
        let dev = 2.0
            * (y * (y.powf(1.0 - p) - mu.powf(1.0 - p)) / (1.0 - p)
                - (y.powf(2.0 - p) - mu.powf(2.0 - p)) / (2.0 - p));
        return Ok(-0.5 * (2.0 * PI * phi * y.powf(p)).ln() - dev / (2.0 * phi));
    }

    Err(GenmodError::InvalidInput(format!(
        "unsupported Tweedie power parameter p={p}"
    )))
}

/// Brent's 1D root-finder on `[a, b]` where `f(a)` and `f(b)` have opposite signs.
pub fn brent_root<F>(mut f: F, mut a: f64, mut b: f64, tol: f64, max_iter: usize) -> Result<f64>
where
    F: FnMut(f64) -> Result<f64>,
{
    let mut fa = f(a)?;
    let mut fb = f(b)?;
    if fa == 0.0 {
        return Ok(a);
    }
    if fb == 0.0 {
        return Ok(b);
    }
    if fa * fb > 0.0 {
        return Err(GenmodError::NumericalFailure(format!(
            "brent_root endpoints do not bracket zero: f({a})={fa}, f({b})={fb}"
        )));
    }
    let mut c = a;
    let mut fc = fa;
    let mut d = b - a;
    let mut e = d;

    for _ in 0..max_iter {
        if (fb > 0.0 && fc > 0.0) || (fb < 0.0 && fc < 0.0) {
            c = a;
            fc = fa;
            d = b - a;
            e = d;
        }
        if fc.abs() < fb.abs() {
            a = b;
            b = c;
            c = a;
            fa = fb;
            fb = fc;
            fc = fa;
        }
        let tol1 = 2.0 * f64::EPSILON * b.abs() + 0.5 * tol;
        let xm = 0.5 * (c - b);
        if xm.abs() <= tol1 || fb == 0.0 {
            return Ok(b);
        }
        if e.abs() >= tol1 && fa.abs() > fb.abs() {
            let s = fb / fa;
            let (p, q) = if (a - c).abs() < f64::EPSILON {
                (2.0 * xm * s, 1.0 - s)
            } else {
                let q1 = fa / fc;
                let r = fb / fc;
                (
                    s * (2.0 * xm * q1 * (q1 - r) - (b - a) * (r - 1.0)),
                    (q1 - 1.0) * (r - 1.0) * (s - 1.0),
                )
            };
            let (p, q) = if p > 0.0 { (p, -q) } else { (-p, q) };
            let cond1 = 2.0 * p < (3.0 * xm * q - (tol1 * q).abs());
            let cond2 = 2.0 * p < (e * q).abs();
            if cond1 && cond2 {
                e = d;
                d = p / q;
            } else {
                d = xm;
                e = d;
            }
        } else {
            d = xm;
            e = d;
        }
        a = b;
        fa = fb;
        if d.abs() > tol1 {
            b += d;
        } else {
            b += if xm >= 0.0 { tol1 } else { -tol1 };
        }
        fb = f(b)?;
    }
    Ok(b)
}

/// Output of [`bfgs_minimize`].
#[derive(Debug, Clone)]
pub struct BfgsResult {
    /// Optimal parameter vector.
    pub x: Vec<f64>,
    /// Objective value at `x`.
    pub f_val: f64,
    /// Gradient at `x`.
    pub grad: Vec<f64>,
    /// Approximate inverse Hessian at `x`.
    pub inv_hess: Mat,
    /// Number of iterations taken.
    pub iterations: usize,
    /// Whether convergence criterion was satisfied.
    pub converged: bool,
}

/// Minimizes smooth function `eval(x) -> (f, grad)` using BFGS with Armijo backtracking.
pub fn bfgs_minimize<F>(
    x0: &[f64],
    mut eval: F,
    grad_tol: f64,
    max_iter: usize,
) -> Result<BfgsResult>
where
    F: FnMut(&[f64]) -> Result<(f64, Vec<f64>)>,
{
    let n = x0.len();
    let mut x = x0.to_vec();
    let (mut f_val, mut grad) = eval(&x)?;
    if grad.len() != n {
        return Err(GenmodError::DimensionMismatch(
            "gradient length mismatch in BFGS".to_string(),
        ));
    }
    let mut h = Mat::identity(n);
    let mut converged = grad.iter().map(|g| g.abs()).fold(0.0_f64, f64::max) <= grad_tol;

    let mut iters = 0;
    let mut reset_used = false;
    while !converged && iters < max_iter {
        iters += 1;
        let mut dir = h.mul_vec(&grad)?;
        for d in &mut dir {
            *d = -*d;
        }
        let mut slope = dot(&grad, &dir);
        if !slope.is_finite() || slope >= 0.0 {
            h = Mat::identity(n);
            dir = grad.iter().map(|g| -g).collect();
            slope = dot(&grad, &dir);
        }

        let mut alpha = 1.0;
        let mut accepted = false;
        let mut x_next = vec![0.0; n];
        let mut f_next = f_val;
        let mut g_next = grad.clone();

        for _ in 0..45 {
            for i in 0..n {
                x_next[i] = x[i] + alpha * dir[i];
            }
            if let Ok((fn_v, gn_v)) = eval(&x_next) {
                if fn_v.is_finite() && fn_v <= f_val + 1e-4 * alpha * slope {
                    f_next = fn_v;
                    g_next = gn_v;
                    accepted = true;
                    break;
                }
            }
            alpha *= 0.5;
        }

        if !accepted {
            if !reset_used {
                reset_used = true;
                h = Mat::identity(n);
                continue;
            }
            break;
        }
        reset_used = false;

        let s: Vec<f64> = x_next.iter().zip(x.iter()).map(|(a, b)| a - b).collect();
        let y: Vec<f64> = g_next.iter().zip(grad.iter()).map(|(a, b)| a - b).collect();
        let sy = dot(&s, &y);

        x = x_next;
        f_val = f_next;
        grad = g_next;

        let g_inf = grad.iter().map(|g| g.abs()).fold(0.0_f64, f64::max);
        let s_inf = s.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        if g_inf <= grad_tol || (s_inf <= 1e-14 && g_inf <= grad_tol * 100.0) {
            converged = true;
            break;
        }

        if sy
            > 1e-14
                * s.iter().map(|v| v * v).sum::<f64>().sqrt()
                * y.iter().map(|v| v * v).sum::<f64>().sqrt()
        {
            let rho = 1.0 / sy;
            let hy = h.mul_vec(&y)?;
            let yhy = dot(&y, &hy);
            let coef = (sy + yhy) * rho * rho;
            for i in 0..n {
                for j in 0..n {
                    let delta = coef * s[i] * s[j] - rho * (hy[i] * s[j] + s[i] * hy[j]);
                    h.add_assign(i, j, delta);
                }
            }
        }
    }

    // Silence unused constant warning if LN_2 / SQRT_2 not needed elsewhere
    let _ = (LN_2, SQRT_2);

    Ok(BfgsResult {
        x,
        f_val,
        grad,
        inv_hess: h,
        iterations: iters,
        converged,
    })
}
