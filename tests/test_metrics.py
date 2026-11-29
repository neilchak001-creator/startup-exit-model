import itertools
import unittest

import numpy as np

from exit_signal.metrics import auc, bootstrap, brier, top_share


def brute_auc(y, s):
    pos = [v for v, t in zip(s, y) if t == 1]
    neg = [v for v, t in zip(s, y) if t == 0]
    pairs = list(itertools.product(pos, neg))
    return sum(1.0 if p > n else 0.5 if p == n else 0.0 for p, n in pairs) / len(pairs)


class TestMetrics(unittest.TestCase):
    def test_auc_matches_brute_force_with_ties(self):
        rng = np.random.default_rng(1)
        for _ in range(50):
            y = rng.integers(0, 2, 40)
            if y.sum() in (0, 40):
                continue
            s = rng.integers(0, 6, 40).astype(float)  # many ties on purpose
            self.assertAlmostEqual(auc(y, s), brute_auc(y, s), places=12)

    def test_auc_extremes(self):
        y = np.array([0, 0, 1, 1])
        self.assertEqual(auc(y, np.array([0.1, 0.2, 0.8, 0.9])), 1.0)
        self.assertEqual(auc(y, np.array([0.9, 0.8, 0.2, 0.1])), 0.0)
        self.assertEqual(auc(y, np.ones(4)), 0.5)

    def test_brier(self):
        self.assertAlmostEqual(brier(np.array([1, 0]), np.array([0.5, 0.5])), 0.25)

    def test_top_share_ignores_row_order_on_ties(self):
        y = np.array([1, 0, 0, 0, 1, 0, 0, 0, 0, 0] * 10)
        s = np.zeros(100)
        self.assertAlmostEqual(top_share(y, s), y.mean())
        rng = np.random.default_rng(0)
        s2 = rng.integers(0, 3, 100).astype(float)
        perm = rng.permutation(100)
        self.assertAlmostEqual(top_share(y, s2), top_share(y[perm], s2[perm]))

    def test_bootstrap_interval_contains_estimate(self):
        rng = np.random.default_rng(2)
        y = rng.integers(0, 2, 300)
        s = y + rng.normal(0, 1, 300)
        (lo, hi), _ = bootstrap(auc, y, s, n=300)
        self.assertLess(lo, auc(y, s))
        self.assertGreater(hi, auc(y, s))


if __name__ == "__main__":
    unittest.main()
