"""Expert-calibrated trustworthiness evaluation Phi_trust (Section 3.6, Eq. 23-26)."""
from __future__ import annotations

import itertools

import numpy as np

from .stats import spearman


def trust_score(ccs: float, ear: float, lvs: float,
                weights=(0.45, 0.35, 0.20)) -> float:
    """Eq. 23. ccs, ear in percent; lvs in [0, 1] (scaled to percent here)."""
    wc, we, wl = weights
    return wc * ccs + we * ear + wl * 100.0 * lvs


def trust_level(ts: float, theta_high: float = 90.0, theta_med: float = 80.0) -> str:
    """Eq. 26."""
    if ts >= theta_high:
        return "High"
    if ts >= theta_med:
        return "Medium"
    return "Low"


def simplex_grid(step: float = 0.01):
    n = int(round(1 / step))
    for i in range(n + 1):
        for j in range(n + 1 - i):
            yield np.array([i, j, n - i - j]) / n


def calibrate_weights(X: np.ndarray, q: np.ndarray, step: float = 0.01):
    """Eq. 25: argmax over the 2-simplex of Spearman rho(w^T x, q).
    X: (n, 3) columns CCS%, EAR% (0/100 per contract), LVS% ; q: expert quality 0-100."""
    best_w, best_r = None, -np.inf
    for w in simplex_grid(step):
        r = spearman(X @ w, q)
        if r > best_r + 1e-12:
            best_w, best_r = w, r
    return best_w, float(best_r)


def cv_calibrate(X: np.ndarray, q: np.ndarray, k: int = 5, seed: int = 42,
                 step: float = 0.01, n_boot: int = 2000) -> dict:
    """5-fold CV as in Section 3.6: per-fold weights, in-fold rho, pooled out-of-fold
    rho with a bootstrap CI, and leave-one-out weights."""
    rng = np.random.default_rng(seed)
    n = len(q)
    folds = np.array_split(rng.permutation(n), k)
    oof = np.zeros(n)
    fold_w, fold_r = [], []
    for f in folds:
        tr = np.setdiff1d(np.arange(n), f)
        w, r = calibrate_weights(X[tr], q[tr], step)
        fold_w.append(w); fold_r.append(r)
        oof[f] = X[f] @ w
    w_all, r_all = calibrate_weights(X, q, step)
    cv_rho = spearman(oof, q)
    boots = []
    for _ in range(n_boot):
        b = rng.integers(0, n, n)
        if np.ptp(q[b]) > 0 and np.ptp(oof[b]) > 0:
            boots.append(spearman(oof[b], q[b]))
    lo, hi = (np.percentile(boots, [2.5, 97.5]) if boots else (np.nan, np.nan))
    fw = np.array(fold_w)
    return {"weights": w_all.tolist(), "in_sample_rho": r_all,
            "fold_weights": fw.tolist(), "fold_rho": fold_r,
            "max_fold_deviation": float(np.abs(fw - w_all).max()),
            "cv_rho": float(cv_rho), "cv_rho_ci95": [float(lo), float(hi)], "n": n}


def perturbations(w, delta: float = 0.05) -> list[np.ndarray]:
    """Single and pairwise +/-delta perturbations, renormalised, distinct (Sec. 5.5)."""
    w = np.asarray(w, float)
    out = []
    for i in range(3):
        for s in (+1, -1):
            v = w.copy(); v[i] += s * delta; out.append(v)
    for i, j in itertools.combinations(range(3), 2):
        for si, sj in itertools.product((+1, -1), repeat=2):
            v = w.copy(); v[i] += si * delta; v[j] += sj * delta; out.append(v)
    uniq = {}
    for v in out:
        v = np.clip(v, 0, None)
        if v.sum() > 0:
            v = v / v.sum()
            uniq[tuple(np.round(v, 6))] = v
    return list(uniq.values())


def sensitivity(X: np.ndarray, weights, theta_high=90.0, theta_med=80.0, delta=0.05) -> dict:
    """Range of the batch TS and share of contracts whose trust level changes."""
    base = X @ np.asarray(weights)
    base_lvl = [trust_level(t, theta_high, theta_med) for t in base]
    ts, changed = [], []
    for v in perturbations(weights, delta):
        s = X @ v
        ts.append(float(s.mean()))
        changed.append(float(np.mean([trust_level(t, theta_high, theta_med) != b
                                      for t, b in zip(s, base_lvl)])))
    return {"n_vectors": len(ts), "ts_min": min(ts), "ts_max": max(ts),
            "max_share_level_changed": max(changed)}
