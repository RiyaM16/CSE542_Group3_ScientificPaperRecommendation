from __future__ import annotations

import numpy as np
from scipy import stats as sps


def paired_bootstrap(a: np.ndarray, b: np.ndarray, n_boot=10000, seed=0, alpha=0.05) -> dict:
    """Paired bootstrap over queries for mean(a - b)."""
    rng = np.random.default_rng(seed)
    d = np.asarray(a) - np.asarray(b)
    n = len(d)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = d[idx].mean(1)
    lo, hi = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {"mean_diff": float(d.mean()), "ci_lo": float(lo), "ci_hi": float(hi),
            "p_boot": float(2 * min((means <= 0).mean(), (means >= 0).mean()))}


def wilcoxon(a, b) -> float:
    d = np.asarray(a) - np.asarray(b)
    if np.allclose(d, 0):
        return 1.0
    return float(sps.wilcoxon(d, zero_method="wilcox").pvalue)


def mean_ci(x: np.ndarray, n_boot=2000, seed=0) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    m = x[idx].mean(1)
    return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))
