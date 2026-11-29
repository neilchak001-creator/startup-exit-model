"""The pre-registered scoring plan for the locked batch predictions, and the scoring code.
Synthetic outcomes only: no real outcome of the locked batch exists yet."""
import copy
import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from exit_signal import data, reveal
from exit_signal.metrics import brier

ROOT = Path(__file__).resolve().parent.parent
PLAN = ROOT / "predictions" / "2026-11-19_fall-2026.plan.json"
LOCK = ROOT / "predictions" / "2026-11-19_fall-2026.lock.json"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


class PlanIsFixed(unittest.TestCase):
    def setUp(self):
        self.plan = json.loads(PLAN.read_text())

    def test_scoring_code_unchanged_since_plan(self):
        # If this fails, exit_signal/reveal.py changed after the plan was written. Do not
        # update the hash to make it pass: write a new, dated plan and say why.
        self.assertEqual(sha(ROOT / self.plan["scoring_code"]["file"]), self.plan["scoring_code"]["sha256"])

    def test_plan_points_at_the_unchanged_lock(self):
        lock = json.loads(LOCK.read_text())
        self.assertEqual(sha(LOCK), self.plan["lock"]["file_sha256"])
        self.assertEqual(lock["csv_sha256"], self.plan["lock"]["csv_sha256"])
        self.assertEqual(lock["companies_scored"], self.plan["lock"]["companies"])

    def test_plan_has_every_preregistered_field(self):
        for k in ("resolution_date", "outcome_definition", "censoring", "baseline", "scores", "primary",
                  "bootstrap", "win_rule", "calibration_groups", "time_stamp", "join_rule", "outcome_source"):
            self.assertIn(k, self.plan)
        self.assertEqual(self.plan["scores"], list(reveal.SCORE_ORDER))
        self.assertEqual(self.plan["scores"][0], "brier")
        self.assertEqual(self.plan["primary"], "brier")
        self.assertGreater(self.plan["resolution_date"], self.plan["written_on"])
        self.assertGreater(self.plan["resolution_date"], self.plan["interim_look"]["date"])

    @unittest.skipUnless(data.RAW.exists() and data.sha256(data.RAW) == data.PINNED_SHA256,
                         "pinned snapshot not downloaded; run `make data`")
    def test_baseline_table_recomputes(self):
        got = reveal.industry_table(self.plan["baseline"]["k"])
        for k in ("k", "training_rows", "training_exit_rate", "rates", "unseen_industry_rate"):
            self.assertEqual(got[k], self.plan["baseline"][k], k)

    def test_private_csv_scores_if_present(self):
        private = ROOT / "predictions" / "private" / "2026-11-19_fall-2026.csv"
        if not private.exists():
            self.skipTest("private CSV not here (gitignored until reveal)")
        rows = reveal.read_predictions(private)
        self.assertEqual(len(rows), self.plan["lock"]["companies"])
        self.assertTrue(all(r["industry"] in self.plan["baseline"]["rates"] for r in rows))


class Scoring(unittest.TestCase):
    """A fake batch: 200 companies with known forecasts and drawn outcomes."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        rng = np.random.default_rng(3)
        n = 200
        self.inds = ["B2B", "Consumer", "Healthcare", "Fintech"]
        p = np.clip(rng.beta(0.6, 1.2, n), 0.01, 0.99).round(4)
        self.p = p
        self.y = (rng.random(n) < p).astype(int)
        order = np.argsort(-p, kind="stable")
        self.csv = self.tmp / "pred.csv"
        with open(self.csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["rank", "company", "batch", "industry", "score", "percentile"])
            for r, i in enumerate(order, 1):
                w.writerow([r, f"Co{i}", "Fall 2026", self.inds[i % 4], f"{p[i]:.4f}", 0])
        base = json.loads(PLAN.read_text())
        self.plan = copy.deepcopy(base)
        self.plan["lock"]["csv_sha256"] = sha(self.csv)
        self.plan["baseline"]["rates"] = {"B2B": 0.3, "Consumer": 0.25, "Healthcare": 0.2, "Fintech": 0.3}
        self.plan["bootstrap"]["resamples"] = 300
        self.outcomes = {f"Co{i}": ("Acquired" if self.y[i] else "Active") for i in range(n)}

    def test_scores_in_plan_order_and_brier_matches(self):
        out = reveal.score(self.plan, self.csv, self.outcomes)
        self.assertEqual([s["score"] for s in out["scores"]], list(reveal.SCORE_ORDER))
        self.assertAlmostEqual(out["scores"][0]["model"], round(brier(self.y, self.p), 4), places=4)
        for s in out["scores"]:
            lo, hi = s["interval"]
            self.assertLessEqual(lo, hi)
        self.assertEqual(out["primary"], "brier")
        self.assertEqual(out["counts"]["scored"], 200)

    def test_informative_forecast_wins_and_flat_one_does_not(self):
        out = reveal.score(self.plan, self.csv, self.outcomes)
        self.assertTrue(out["verdict"].startswith("model better"), out["verdict"])
        flat = copy.deepcopy(self.plan)
        flat["baseline"]["rates"] = {k: 0.3 for k in self.inds}
        y = {f"Co{i}": ("Public" if i % 3 == 0 else "Inactive") for i in range(200)}   # unrelated to p
        out = reveal.score(flat, self.csv, y)
        self.assertFalse(out["verdict"].startswith("model better"), out["verdict"])

    def test_missing_and_unknown_are_counted_not_guessed(self):
        o = dict(self.outcomes)
        del o["Co1"]
        o["Co2"] = "Renamed"
        out = reveal.score(self.plan, self.csv, o)
        c = out["counts"]
        self.assertEqual((c["scored"], c["missing_outcome"], c["unknown_status"]), (198, 1, 1))
        self.assertEqual(c["missing_names"], ["Co1"])
        self.assertEqual(sum(c["by_status"].values()), 198)

    def test_calibration_by_fifth(self):
        out = reveal.score(self.plan, self.csv, self.outcomes)
        cal = out["calibration"]["model"]
        self.assertEqual(len(cal), 5)
        self.assertEqual(sum(g["n"] for g in cal), 200)
        self.assertGreaterEqual(cal[0]["mean_forecast"], cal[-1]["mean_forecast"])

    def test_csv_must_match_the_lock(self):
        bad = copy.deepcopy(self.plan)
        bad["lock"]["csv_sha256"] = "0" * 64
        with self.assertRaises(ValueError):
            reveal.score(bad, self.csv, self.outcomes)

    def test_verdict_and_log_loss_clip(self):
        self.assertTrue(reveal.verdict([-0.02, -0.001]).startswith("model better"))
        self.assertTrue(reveal.verdict([0.001, 0.02]).startswith("baseline better"))
        self.assertTrue(reveal.verdict([-0.01, 0.01]).startswith("no measurable"))
        self.assertTrue(np.isfinite(reveal.log_loss(np.array([1, 0]), np.array([0.0, 1.0]), 1e-4)))


if __name__ == "__main__":
    unittest.main()
