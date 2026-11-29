import unittest

import numpy as np

from exit_signal.metrics import auc
from exit_signal.model import GroupRate, Logistic


class TestModel(unittest.TestCase):
    def test_logistic_recovers_signal(self):
        rng = np.random.default_rng(3)
        n = 4000
        x = rng.normal(size=(n, 2))
        p = 1 / (1 + np.exp(-(-0.5 + 1.5 * x[:, 0])))  # second column is pure noise
        y = (rng.random(n) < p).astype(float)
        X = np.column_stack([np.ones(n), x])
        m = Logistic(penalty=1.0).fit(X, y)
        self.assertGreater(m.coef[1], 1.2)        # standardized, x is already ~unit sd
        self.assertLess(abs(m.coef[2]), 0.1)
        self.assertGreater(auc(y, m.predict(X)), 0.8)

    def test_penalty_shrinks(self):
        rng = np.random.default_rng(4)
        X = np.column_stack([np.ones(200), rng.normal(size=(200, 3))])
        y = (rng.random(200) < 0.4).astype(float)
        small = np.abs(Logistic(1).fit(X, y).coef[1:]).sum()
        big = np.abs(Logistic(1000).fit(X, y).coef[1:]).sum()
        self.assertLess(big, small)

    def test_group_rate_shrinks_toward_base(self):
        rows = [{"industry": "A"}] * 10 + [{"industry": "B"}] * 90
        y = np.array([1.0] * 10 + [0.0] * 90)
        g = GroupRate(k=20).fit(rows, y)
        pa = g.predict([{"industry": "A"}])[0]
        self.assertTrue(0.1 < pa < 1.0)  # pulled toward the 10% base rate
        self.assertAlmostEqual(g.predict([{"industry": "Unseen"}])[0], 0.1)


if __name__ == "__main__":
    unittest.main()
