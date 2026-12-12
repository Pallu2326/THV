"""Statistical reporting (Section 4.3): bootstrap CIs, paired bootstrap tests with
Bonferroni correction, and agreement statistics (Cohen's kappa, Gwet's AC1, ICC(2,1))."""
from __future__ import annotations

from collections import Counter

import numpy as np
from scipy.stats import rankdata


def spearman(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 2 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return float("nan")
    ra, rb = rankdata(a), rankdata(b)
    return float(np.corrcoef(ra, rb)[0, 1])


def bootstrap_ci(x, n_boot: int = 10000, seed: int = 42, level: float = 0.95):
    x = np.asarray([v for v in x if v is not None and not np.isnan(v)], float)
    if len(x) == 0:
        return (float("nan"), float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), (n_boot, len(x)))].mean(axis=1)
    a = (1 - level) / 2
    return float(x.mean()), float(np.quantile(means, a)), float(np.quantile(means, 1 - a))


def paired_bootstrap(a, b, n_boot: int = 10000, seed: int = 42) -> dict:
    """Two-sided paired bootstrap on mean(a - b) over the same contracts."""
    pairs = [(x, y) for x, y in zip(a, b)
             if x is not None and y is not None and not np.isnan(x) and not np.isnan(y)]
    if len(pairs) < 2:
        return {"diff": float("nan"), "p": float("nan"), "n": len(pairs)}
    d = np.array([x - y for x, y in pairs])
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, len(d), (n_boot, len(d)))].mean(axis=1)
    obs = d.mean()
    p = (np.sum(np.abs(means - obs) >= abs(obs)) + 1) / (n_boot + 1)
    return {"diff": float(obs), "p": float(min(1.0, p)), "n": len(d)}


def bonferroni(p: float, m: int) -> float:
    return min(1.0, p * m)


def cohen_kappa(a: list, b: list) -> float:
    n = len(a)
    if n == 0:
        return float("nan")
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(a) | set(b)) / (n * n)
    return float("nan") if pe == 1 else (po - pe) / (1 - pe)


def gwet_ac1(a: list, b: list) -> float:
    n = len(a)
    cats = sorted(set(a) | set(b))
    q = len(cats)
    if n == 0 or q < 2:
        return float("nan")
    po = sum(x == y for x, y in zip(a, b)) / n
    pi = {k: (a.count(k) + b.count(k)) / (2 * n) for k in cats}
    pe = sum(p * (1 - p) for p in pi.values()) / (q - 1)
    return (po - pe) / (1 - pe)


def icc_2_1(M) -> float:
    """ICC(2,1): two-way random effects, absolute agreement, single rater.
    M: (n subjects, k raters), no missing values."""
    M = np.asarray(M, float)
    n, k = M.shape
    if n < 2 or k < 2:
        return float("nan")
    gm = M.mean()
    msr = k * ((M.mean(axis=1) - gm) ** 2).sum() / (n - 1)
    msc = n * ((M.mean(axis=0) - gm) ** 2).sum() / (k - 1)
    sse = ((M - M.mean(axis=1, keepdims=True) - M.mean(axis=0, keepdims=True) + gm) ** 2).sum()
    mse = sse / ((n - 1) * (k - 1))
    return float((msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n))


def wilson_ci(successes: int, n: int, z: float = 1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = successes / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (float(c - h), float(c + h))
