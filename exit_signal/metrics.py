from __future__ import annotations

import numpy as np


def auc(y: np.ndarray, s: np.ndarray) -> float:
    """Area under the ROC curve via average ranks (ties handled). 0.5 = coin flip."""
    y, s = np.asarray(y), np.asarray(s, dtype=float)
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s))
    ranks[order] = np.arange(1, len(s) + 1)
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, weights=ranks)
    ranks = (sums / cnt)[inv]
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def brier(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean((np.asarray(p) - np.asarray(y)) ** 2))


def top_share(y: np.ndarray, s: np.ndarray, frac: float = 0.10) -> float:
    """Exit rate among the top-scored `frac` of companies. Ties at the cut-off are shared
    pro rata (the expected value under random tie-breaking), so row order can't move it."""
    y, s = np.asarray(y, dtype=float), np.asarray(s, dtype=float)
    k = max(1, int(round(frac * len(y))))
    taken, hits = 0, 0.0
    for v in np.unique(s)[::-1]:
        grp = y[s == v]
        use = min(len(grp), k - taken)
        hits += grp.mean() * use
        taken += use
        if taken == k:
            break
    return float(hits / k)


def bootstrap(fn, y, *scores, n: int = 2000, seed: int = 7, level: float = 0.95):
    """Percentile interval for fn(y, *scores) resampling companies with replacement."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(i):
            vals.append(fn(y[i], *[np.asarray(s)[i] for s in scores]))
    a = (1 - level) / 2
    vals = np.array(vals)
    return [float(np.percentile(vals, 100 * a)), float(np.percentile(vals, 100 * (1 - a)))], vals
