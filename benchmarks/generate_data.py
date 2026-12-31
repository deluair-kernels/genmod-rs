#!/usr/bin/env python3
"""Deterministic synthetic workload generator for genmod-rs parity & scale benchmarks."""

from __future__ import annotations

import numpy as np


def generate_glm_poisson(n: int, p: int = 8, seed: int = 20261230) -> dict:
    rng = np.random.default_rng(seed)
    x_cov = rng.normal(0.0, 1.0, size=(n, p - 1))
    x = np.column_stack([np.ones(n), x_cov])
    beta_true = np.array([0.4] + [0.25 / (k + 1) * ((-1) ** k) for k in range(p - 1)])
    offset = rng.normal(0.0, 0.15, size=n)
    mu = np.exp(np.clip(x @ beta_true + offset, -5.0, 5.0))
    y = rng.poisson(mu).astype(float)
    return {
        "family": "poisson",
        "link": "log",
        "x": x.tolist(),
        "y": y.tolist(),
        "offset": offset.tolist(),
    }


def generate_glm_binomial(n: int, p: int = 8, seed: int = 20261231) -> dict:
    rng = np.random.default_rng(seed)
    x_cov = rng.normal(0.0, 1.0, size=(n, p - 1))
    x = np.column_stack([np.ones(n), x_cov])
    beta_true = np.array([-0.2] + [0.4 / (k + 1) * ((-1) ** k) for k in range(p - 1)])
    eta = x @ beta_true
    prob = 1.0 / (1.0 + np.exp(-eta))
    y = rng.binomial(1, prob).astype(float)
    return {
        "family": "binomial",
        "link": "logit",
        "x": x.tolist(),
        "y": y.tolist(),
    }


def generate_glm_gamma(n: int, seed: int = 20261232) -> dict:
    rng = np.random.default_rng(seed)
    x1 = rng.normal(0.0, 1.0, size=n)
    x2 = rng.normal(0.0, 1.0, size=n)
    x = np.column_stack([np.ones(n), x1, x2])
    mu = np.exp(0.8 + 0.35 * x1 - 0.25 * x2)
    shape = 4.0
    y = rng.gamma(shape=shape, scale=mu / shape)
    return {
        "family": "gamma",
        "link": "log",
        "dispersion": "pearson",
        "x": x.tolist(),
        "y": y.tolist(),
    }


def generate_glm_negbin(n: int, seed: int = 20261233) -> dict:
    rng = np.random.default_rng(seed)
    x1 = rng.normal(0.0, 1.0, size=n)
    x2 = rng.normal(0.0, 1.0, size=n)
    x = np.column_stack([np.ones(n), x1, x2])
    mu = np.exp(0.9 + 0.5 * x1 - 0.3 * x2)
    theta = 2.0  # alpha = 0.5
    lam = rng.gamma(shape=theta, scale=mu / theta)
    y = rng.poisson(lam).astype(float)
    return {
        "family": "negative_binomial",
        "link": "log",
        "x": x.tolist(),
        "y": y.tolist(),
    }


def generate_gee_panel(n_clusters: int, cluster_size: int = 5, seed: int = 20261234) -> dict:
    rng = np.random.default_rng(seed)
    n = n_clusters * cluster_size
    x = np.zeros((n, 3), dtype=float)
    y = np.zeros(n, dtype=float)
    cluster_ids = np.zeros(n, dtype=int)
    times = np.zeros(n, dtype=int)
    idx = 0
    for c in range(n_clusters):
        b_c = rng.normal(0.0, 0.7)
        trt = 1.0 if (c % 2 == 0) else 0.0
        for t in range(cluster_size):
            x_cov = rng.normal(0.0, 1.0)
            x[idx, :] = [1.0, trt, x_cov]
            prob = 1.0 / (1.0 + np.exp(-(-0.4 + 0.6 * trt + 0.5 * x_cov + b_c)))
            y[idx] = float(rng.binomial(1, prob))
            cluster_ids[idx] = c
            times[idx] = t
            idx += 1
    return {
        "family": "binomial",
        "link": "logit",
        "corr": "exchangeable",
        "x": x.tolist(),
        "y": y.tolist(),
        "cluster_ids": cluster_ids.tolist(),
        "time": times.tolist(),
    }


def generate_zip(n: int, seed: int = 20261235) -> dict:
    rng = np.random.default_rng(seed)
    x1 = rng.normal(0.0, 1.0, size=n)
    x = np.column_stack([np.ones(n), x1])
    pi = 1.0 / (1.0 + np.exp(-(-0.7 + 0.9 * x1)))
    mu = np.exp(1.0 + 0.45 * x1)
    is_zero = rng.uniform(0.0, 1.0, size=n) < pi
    y = np.where(is_zero, 0.0, rng.poisson(mu).astype(float))
    return {
        "kind": "zip",
        "zero_link": "logit",
        "x_count": x.tolist(),
        "z_zero": x.tolist(),
        "y": y.tolist(),
    }


def generate_ordinal(n: int, seed: int = 20261236) -> dict:
    rng = np.random.default_rng(seed)
    x1 = rng.normal(0.0, 1.0, size=n)
    x2 = rng.normal(0.0, 1.0, size=n)
    x = np.column_stack([x1, x2])
    eta = 0.8 * x1 - 0.5 * x2
    u = rng.uniform(1e-6, 1.0 - 1e-6, size=n)
    lat = eta + np.log(u / (1.0 - u))
    y = np.digitize(lat, bins=[-1.0, 0.4, 1.6]).astype(int)
    return {
        "n_categories": 4,
        "subtract_eta": True,
        "x": x.tolist(),
        "y": y.tolist(),
    }


def generate_multinomial(n: int, seed: int = 20261237) -> dict:
    rng = np.random.default_rng(seed)
    x1 = rng.normal(0.0, 1.0, size=n)
    x2 = rng.normal(0.0, 1.0, size=n)
    x = np.column_stack([np.ones(n), x1, x2])
    e0 = np.ones(n)
    e1 = np.exp(0.2 + 0.7 * x1 - 0.4 * x2)
    e2 = np.exp(-0.3 - 0.5 * x1 + 0.8 * x2)
    probs = np.column_stack([e0, e1, e2])
    probs /= probs.sum(axis=1, keepdims=True)
    y = [int(rng.choice(3, p=probs[i])) for i in range(n)]
    return {
        "n_categories": 3,
        "ref_category": 0,
        "x": x.tolist(),
        "y": y,
    }


def generate_delong(n: int, seed: int = 20261238) -> dict:
    rng = np.random.default_rng(seed)
    z = rng.normal(0.0, 1.0, size=n)
    y = (rng.uniform(0.0, 1.0, size=n) < (1.0 / (1.0 + np.exp(-1.1 * z)))).astype(float)
    p1 = np.round(z + 0.6 * rng.normal(0.0, 1.0, size=n), 2)
    p2 = np.round(0.7 * z + 0.9 * rng.normal(0.0, 1.0, size=n), 2)
    return {
        "y": y.tolist(),
        "predictors": [p1.tolist(), p2.tolist()],
    }
