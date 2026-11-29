"""L2-penalized logistic regression fit by Newton's method. Numpy only, so every number is
traceable to about forty lines of code."""
from __future__ import annotations

import numpy as np


class Logistic:
    def __init__(self, penalty: float = 10.0, iters: int = 50):
        self.penalty, self.iters = penalty, iters

    def _z(self, X: np.ndarray) -> np.ndarray:
        return np.column_stack([X[:, 0], (X[:, 1:] - self.mu) / self.sd])

    def fit(self, X: np.ndarray, y: np.ndarray) -> "Logistic":
        self.mu, self.sd = X[:, 1:].mean(0), X[:, 1:].std(0) + 1e-9  # column 0 is the intercept
        Z = self._z(X)
        P = self.penalty * np.eye(Z.shape[1])
        P[0, 0] = 0.0  # don't shrink the intercept
        b = np.zeros(Z.shape[1])
        for _ in range(self.iters):
            p = 1 / (1 + np.exp(-Z @ b))
            step = np.linalg.solve((Z * (p * (1 - p))[:, None]).T @ Z + P, Z.T @ (p - y) + P @ b)
            b -= step
            if np.abs(step).max() < 1e-10:
                break
        self.coef = b
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return 1 / (1 + np.exp(-self._z(X) @ self.coef))


class GroupRate:
    """Baseline: exit rate of the company's industry in training data, shrunk toward the
    overall rate with k pseudo-companies. What a person would guess with a spreadsheet."""

    def __init__(self, key: str = "industry", k: float = 20.0):
        self.key, self.k = key, k

    def fit(self, rows: list[dict], y: np.ndarray) -> "GroupRate":
        self.base = float(y.mean())
        self.stats: dict[str, list[float]] = {}
        for r, t in zip(rows, y):
            s = self.stats.setdefault(r[self.key], [0.0, 0.0])
            s[0] += t
            s[1] += 1
        return self

    def predict(self, rows: list[dict]) -> np.ndarray:
        return np.array([(self.stats.get(r[self.key], [0, 0])[0] + self.k * self.base)
                         / (self.stats.get(r[self.key], [0, 0])[1] + self.k) for r in rows])
